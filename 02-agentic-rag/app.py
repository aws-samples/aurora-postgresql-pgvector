"""Streamlit chat for the lab 2 agent.

Run from the repository root:

    uv run streamlit run 02-agentic-rag/app.py

The chat streams the answer and lists each tool call with its query and result count. The
sidebar adds the Knowledge Base tool when ``KB_ID`` is set and ingests uploaded PDFs into Aurora.
"""

import asyncio
import os

import psycopg
import streamlit as st

from agent import build_agent, describe_result, parse_result, tool_results, tool_uses
from ingest import ensure_schema, ingest_pdf
from workshop_common.db import connect

CURSOR = "▌"


def sidebar() -> bool:
    """Draw the sidebar and return whether the Knowledge Base tool is switched on."""
    with st.sidebar:
        st.header("Retrievers")
        st.write("`search_documents`: PDF chunks in Aurora PostgreSQL (pgvector)")
        has_kb = bool(os.environ.get("KB_ID"))
        use_kb = st.toggle(
            "Add the Knowledge Base tool",
            value=False,
            disabled=not has_kb,
            help=None if has_kb else "Set KB_ID in the terminal that starts this app.",
        )
        st.header("Add PDFs to Aurora")
        uploads = st.file_uploader("PDF files", type="pdf", accept_multiple_files=True)
        if st.button("Ingest", disabled=not uploads):
            ingest_uploads(uploads)
    return use_kb


def ingest_uploads(uploads: list) -> None:
    """Ingest each uploaded PDF, replacing the rows of a file ingested before."""
    try:
        with connect() as conn, st.spinner("Embedding chunks"):
            ensure_schema(conn)
            for upload in uploads:
                count = ingest_pdf(conn, upload, name=upload.name)
                st.sidebar.success(f"{upload.name}: {count} chunks stored")
    except (RuntimeError, psycopg.OperationalError, ValueError) as error:
        st.sidebar.error(str(error))


def current_agent(use_kb: bool):
    """Return the session's agent, rebuilt with the same history when the toggle changes."""
    previous = st.session_state.get("agent")
    if previous is not None and st.session_state["agent_kb"] == use_kb:
        return previous
    agent = build_agent(with_kb=use_kb)
    if previous is not None:
        agent.messages = previous.messages
    st.session_state["agent"] = agent
    st.session_state["agent_kb"] = use_kb
    return agent


def show_tool_calls(calls: list[dict]) -> None:
    """Show each tool call as an expander: tool, query, result count, then the details."""
    for call in calls:
        query = call["input"].get("query", "")
        with st.expander(f"{call['name']}: {query} ({call['outcome']})"):
            st.json({"input": call["input"], "result": call["result"]})


async def stream_answer(agent, question: str, calls_box, answer_box) -> tuple[str, list[dict]]:
    """Stream the agent's answer into ``answer_box`` and collect the tool calls."""
    pending: dict[str, dict] = {}
    calls: list[dict] = []
    text = ""
    async for event in agent.stream_async(question):
        if "data" in event:
            text += event["data"]
            answer_box.markdown(text + CURSOR)
        message = event.get("message", {})
        for use in tool_uses(message):
            pending[use["toolUseId"]] = use
        for found in tool_results(message):
            use = pending[found["toolUseId"]]
            result = parse_result(found)
            calls.append(
                {
                    "name": use["name"],
                    "input": use["input"],
                    "result": result,
                    "outcome": describe_result(result),
                }
            )
            with calls_box:
                show_tool_calls(calls[-1:])
    answer_box.markdown(text)
    return text, calls


def main() -> None:
    """Draw the page, replay the transcript and answer a new question."""
    st.set_page_config(page_title="Agentic RAG on Aurora PostgreSQL", page_icon=None)
    st.title("Agentic RAG on Aurora PostgreSQL")
    use_kb = sidebar()
    agent = current_agent(use_kb)
    transcript = st.session_state.setdefault("transcript", [])
    for turn in transcript:
        with st.chat_message(turn["role"]):
            show_tool_calls(turn.get("calls", []))
            st.markdown(turn["content"])
    question = st.chat_input("Ask about the documents")
    if not question:
        return
    transcript.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        calls_box, answer_box = st.container(), st.empty()
        text, calls = asyncio.run(stream_answer(agent, question, calls_box, answer_box))
    transcript.append({"role": "assistant", "content": text, "calls": calls})


main()
