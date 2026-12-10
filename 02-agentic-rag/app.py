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
from ingest import UnreadableDocumentError, ensure_schema, ingest_pdf
from workshop_common.db import connect

CURSOR = "▌"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_FILES_PER_BATCH = 5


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
    """Ingest each uploaded PDF, replacing the rows of a file ingested before.

    A batch of more than ``MAX_FILES_PER_BATCH`` files is rejected, as is any file over
    ``MAX_UPLOAD_BYTES``. A file that cannot be read gets its own error and the rest go on.
    """
    if len(uploads) > MAX_FILES_PER_BATCH:
        st.sidebar.error(
            f"You chose {len(uploads)} files. Ingest at most {MAX_FILES_PER_BATCH} at a time."
        )
        return
    try:
        with connect() as conn, st.spinner("Embedding chunks"):
            ensure_schema(conn)
            for upload in uploads:
                ingest_upload(conn, upload)
    except (RuntimeError, psycopg.OperationalError) as error:
        st.sidebar.error(str(error))


def ingest_upload(conn: psycopg.Connection, upload) -> None:
    """Ingest one uploaded PDF and show its outcome in the sidebar."""
    if upload.size > MAX_UPLOAD_BYTES:
        limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        st.sidebar.error(f"{upload.name}: larger than the {limit_mb} MB limit.")
        return
    try:
        count = ingest_pdf(conn, upload, name=upload.name)
    except UnreadableDocumentError as error:
        st.sidebar.error(str(error))
        return
    st.sidebar.success(f"{upload.name}: {count} chunks stored")


def current_agent(use_kb: bool):
    """Return the session's agent, rebuilt with the same history when the toggle changes."""
    previous = st.session_state.get("agent")
    if previous is not None and st.session_state["agent_kb"] == use_kb:
        return previous
    agent = build_agent(with_kb=use_kb)
    if previous is not None:
        agent.messages = previous.messages
        agent.conversation_manager.restore_from_session(previous.conversation_manager.get_state())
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
    if question:
        ask(agent, question, transcript)


def ask(agent, question: str, transcript: list[dict]) -> None:
    """Show the question, stream the agent's answer and record both in the transcript.

    When the answer fails (for example throttling after the retries), show the error, drop the
    unanswered turn from the transcript and restore the agent's history, so the next question
    starts from a consistent conversation.
    """
    history_length = len(agent.messages)
    transcript.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        calls_box, answer_box = st.container(), st.empty()
        try:
            text, calls = asyncio.run(stream_answer(agent, question, calls_box, answer_box))
        except Exception as error:  # any model or tool failure must leave the session usable
            del agent.messages[history_length:]
            transcript.pop()
            answer_box.empty()
            st.error(f"The answer failed: {error}. Ask the question again in a moment.")
            return
    transcript.append({"role": "assistant", "content": text, "calls": calls})


if __name__ == "__main__":
    main()
