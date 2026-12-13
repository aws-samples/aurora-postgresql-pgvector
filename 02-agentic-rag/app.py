"""Streamlit chat for the lab 2 agent.

Run from the repository root:

    uv run streamlit run 02-agentic-rag/app.py

The chat streams the answer and shows each tool call as a numbered step: the retriever, the
query, what came back and how long it took, with the chunks or passages in a table. The sidebar
adds the Knowledge Base tool when ``KB_ID`` holds a Knowledge Base ID and ingests uploaded PDFs
into Aurora.
"""

import psycopg
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

from agent import build_agent
from ingest import UnreadableDocumentError, ensure_schema, ingest_pdf
from workshop_common import streamlit_chat, streamlit_ui
from workshop_common.bedrock import aws_failure
from workshop_common.streamlit_ui import DISTANCE_HELP
from workshop_common.db import connect
from workshop_common.pins import CLAUDE_SONNET, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from workshop_common.redaction import redacted_error
from workshop_common.tools.kb import kb_problem

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_FILES_PER_BATCH = 5
TITLE = "Agentic RAG on Aurora PostgreSQL"
CAPTION = (
    "The agent decides which retriever to call, reads what comes back and cites it. "
    "Each step below is one tool call."
)
MODEL_LINE = (
    f"Model: {CLAUDE_SONNET}. Embeddings: {EMBEDDING_MODEL}, {EMBEDDING_DIMENSIONS} dimensions."
)
PASSAGE_CHARS = 120
INGEST_STOPPED = (
    "Files shown as stored are kept. Ingest stores every file again and replaces its chunks, "
    "so none are stored twice."
)
SCORE_HELP = "Relevance score from the Knowledge Base, higher is closer"


def sidebar() -> bool:
    """Draw the sidebar and return whether the Knowledge Base tool is switched on."""
    with st.sidebar:
        streamlit_ui.sidebar_brand(st)
        streamlit_ui.sidebar_section(st, "Retrievers")
        streamlit_ui.tool_card(
            st,
            "search_documents",
            "PDF chunks in Aurora PostgreSQL, ranked by pgvector cosine distance",
        )
        problem = kb_problem()
        fix = (
            None
            if problem is None
            else f"{streamlit_ui.escape(problem['error'])}. {problem['fix']}"
        )
        with streamlit_ui.tool_card(
            st, "retrieve_from_knowledge_base", "The Amazon Bedrock Knowledge Base that KB_ID names"
        ):
            use_kb = st.toggle(
                "Add the Knowledge Base tool",
                value=False,
                disabled=problem is not None,
                help=fix,
            )
        streamlit_ui.sidebar_section(st, "Add PDFs to Aurora")
        uploads = st.file_uploader("PDF files", type="pdf", accept_multiple_files=True)
        if st.button("Ingest", disabled=not uploads):
            ingest_uploads(uploads)
        streamlit_ui.caption(st, MODEL_LINE)
    return use_kb


def ingest_uploads(uploads: list) -> None:
    """Ingest each uploaded PDF, replacing the rows of a file ingested before.

    A batch of more than ``MAX_FILES_PER_BATCH`` files is rejected, as is any file over
    ``MAX_UPLOAD_BYTES``. A file that cannot be read gets its own error and the rest go on.
    An embedding call that Amazon Bedrock refuses stops the batch with the fix, as
    ``ingest.py`` does.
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
        st.sidebar.error(redacted_error(error))
    except (ClientError, BotoCoreError) as error:
        st.sidebar.error(f"{aws_failure(error, EMBEDDING_MODEL)} {INGEST_STOPPED}")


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
    """Return the session's agent, rebuilt with the same history when the toggle changes.

    With no AWS Region set, it shows the fix and returns None.
    """
    previous = st.session_state.get("agent")
    if previous is not None and st.session_state["agent_kb"] == use_kb:
        return previous
    if streamlit_chat.region_or_error(st) is None:
        return None
    agent = build_agent(with_kb=use_kb)
    if previous is not None:
        agent.messages = previous.messages
        agent.conversation_manager.restore_from_session(previous.conversation_manager.get_state())
    st.session_state["agent"] = agent
    st.session_state["agent_kb"] = use_kb
    return agent


def retrieval_outcome(call: dict) -> str:
    """Return what a retriever found, for its step's badge.

    That is ``5 chunks, nearest 0.182`` for ``search_documents`` and ``5 passages, best score
    0.710`` for the Knowledge Base, or the stored outcome (``0 results``, ``error: ...``) when
    the retriever found nothing.
    """
    result = call["result"]
    hits = result.get("results", [])
    if "error" in result or not hits:
        return call["outcome"]
    if call["name"] == "search_documents":
        nearest = min(hit["distance"] for hit in hits)
        noun = "chunk" if len(hits) == 1 else "chunks"
        return f"{len(hits)} {noun}, nearest {nearest:.3f}"
    scores = [hit["score"] for hit in hits if hit.get("score") is not None]
    best = f", best score {max(scores):.3f}" if scores else ""
    noun = "passage" if len(hits) == 1 else "passages"
    return f"{len(hits)} {noun}{best}"


def step_label(number: int, call: dict) -> str:
    """Return the step's label: number, retriever, query, what it found and the duration."""
    outcome = streamlit_ui.outcome_badge(retrieval_outcome(call))
    return streamlit_ui.step_label(number, call, call["input"].get("query", ""), [outcome])


def show_hits(call: dict) -> None:
    """Show the chunks or passages a retriever returned as a table."""
    hits = call["result"].get("results", [])
    if not hits:
        return
    if call["name"] == "search_documents":
        rows = [
            {"Source": hit["source"], "Chunk": hit["chunk_no"], "Distance": hit["distance"]}
            for hit in hits
        ]
        config = {"Distance": streamlit_ui.fraction_column(st, "Distance", DISTANCE_HELP)}
    else:
        rows = [
            {
                "Source URI": hit.get("source_uri"),
                "Score": hit.get("score"),
                "Passage": streamlit_ui.shorten(hit.get("content", ""), PASSAGE_CHARS),
            }
            for hit in hits
        ]
        config = {"Score": streamlit_ui.fraction_column(st, "Score", SCORE_HELP)}
    st.dataframe(rows, hide_index=True, column_config=config)


def show_details(call: dict) -> None:
    """Show a step's table, or its error and fix, then the raw input and result."""
    if "error" in call["result"]:
        streamlit_ui.show_error(st, call["result"])
    else:
        show_hits(call)
    streamlit_ui.show_raw(st, call)


show_tool_calls = streamlit_ui.tool_steps(lambda: st, step_label, show_details)
RUNNING = {
    "search_documents": ("Searching documents", "query"),
    "retrieve_from_knowledge_base": ("Searching the Knowledge Base", "query"),
}


async def stream_answer(agent, question: str, calls_box, answer_box) -> tuple[str, list[dict]]:
    """Stream the agent's answer into ``answer_box`` and collect the tool calls."""
    view = streamlit_chat.ToolCallView(show_tool_calls, phrases=RUNNING)
    return await streamlit_chat.stream_answer(agent, question, calls_box, answer_box, view)


def main() -> None:
    """Draw the page, replay the transcript and answer a new question."""
    st.set_page_config(page_title=TITLE, layout="centered")
    streamlit_ui.page_header(st, 2, TITLE, CAPTION)
    use_kb = sidebar()
    agent = current_agent(use_kb)
    if agent is None:
        return
    transcript = st.session_state.setdefault("transcript", [])
    streamlit_chat.replay_transcript(st, transcript, show_tool_calls)
    streamlit_chat.take_question(
        st, "Ask about the documents", lambda question: ask(agent, question, transcript)
    )


def ask(agent, question: str, transcript: list[dict]) -> None:
    """Show the question, stream the agent's answer and record both in the transcript."""
    streamlit_chat.ask(st, agent, question, transcript, stream_answer, model_id=CLAUDE_SONNET)


if __name__ == "__main__":
    main()
