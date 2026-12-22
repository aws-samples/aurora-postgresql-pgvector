"""Streamlit chat for the lab 2 agent.

Run from the repository root:

    uv run streamlit run 02-agentic-rag/app.py

The start screen suggests questions. The chat streams each answer under its tool calls, a numbered
step each: the retriever, the query, what came back and how long it took. When the answer ends,
its citations become links. Choosing one shows the passage beside the conversation, with the
closest wording marked, over a map of the search. The switches at the top add the Knowledge Base
tool when ``KB_ID`` holds a Knowledge Base ID and ingest uploaded PDFs into Aurora.
"""

from collections.abc import Sequence
from pathlib import Path

import psycopg
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

import evidence
from agent import build_agent
from ingest import UnreadableDocumentError, ensure_schema, ingest_pdf
from workshop_common import streamlit_chat, streamlit_ui
from workshop_common.bedrock import aws_failure
from workshop_common.streamlit_ui import DISTANCE_HELP
from workshop_common.db import connect
from workshop_common.pins import CLAUDE_SONNET, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL
from workshop_common.redaction import redacted_error
from workshop_common.tools.kb import kb_problem
from workshop_common.tools.rag import document_counts

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_FILES_PER_BATCH = 5
TITLE = "Agentic RAG on Aurora PostgreSQL"
MODEL_LINE = (
    f"Model: {CLAUDE_SONNET}. Embeddings: {EMBEDDING_MODEL}, {EMBEDDING_DIMENSIONS} dimensions."
)
PASSAGE_CHARS = 120
INGEST_STOPPED = (
    "Files shown as stored are kept. Ingest stores every file again and replaces its chunks, "
    "so none are stored twice."
)
STYLE = Path(__file__).with_name("evidence.css")
ASK = "Ask about the documents"
# The lab's own documents answer these: (key, question, where the answer is). The keys light up
# that document on the start screen (evidence.css).
SUGGESTIONS = (
    ("aurora-copies", "How many copies of my data does Aurora keep?", "Aurora FAQ"),
    (
        "aurora-failover",
        "Which replica does Aurora promote when the primary fails?",
        "Aurora FAQ",
    ),
    ("bedrock-tune", "How do I fine-tune a model on Amazon Bedrock?", "Bedrock FAQ"),
    ("kb-vacuum", "Which VACUUM options are new in PostgreSQL 16?", "Needs the Knowledge Base"),
)
STORED = "stored_chunks"
THREAD_HEIGHT = 640
SCORE_HELP = "Relevance score from the Knowledge Base, higher is closer"


def header() -> bool:
    """Draw the title and the switches; return whether the Knowledge Base tool is on."""
    title, switches = st.columns([4, 5], vertical_alignment="center")
    title.title(TITLE)
    problem = kb_problem()
    fix = None if problem is None else f"{streamlit_ui.escape(problem['error'])}. {problem['fix']}"
    with switches.container(
        horizontal=True, horizontal_alignment="right", vertical_alignment="center"
    ):
        use_kb = st.toggle(
            "Add the Knowledge Base tool", value=False, disabled=problem is not None, help=fix
        )
        with st.popover("Add PDFs", icon=":material/upload_file:"):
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
        st.error(f"You chose {len(uploads)} files. Ingest at most {MAX_FILES_PER_BATCH} at a time.")
        return
    try:
        with connect() as conn, st.spinner("Embedding chunks"):
            ensure_schema(conn)
            for upload in uploads:
                ingest_upload(conn, upload)
    except (RuntimeError, psycopg.OperationalError) as error:
        st.error(redacted_error(error))
    except (ClientError, BotoCoreError) as error:
        st.error(f"{aws_failure(error, EMBEDDING_MODEL)} {INGEST_STOPPED}")


def ingest_upload(conn: psycopg.Connection, upload) -> None:
    """Ingest one uploaded PDF and show its outcome under the uploader."""
    if upload.size > MAX_UPLOAD_BYTES:
        limit_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        st.error(f"{upload.name}: larger than the {limit_mb} MB limit.")
        return
    try:
        count = ingest_pdf(conn, upload, name=upload.name)
    except UnreadableDocumentError as error:
        st.error(str(error))
        return
    st.session_state.pop(STORED, None)
    st.success(f"{upload.name}: {count} chunks stored")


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


def show_live_call(calls: list[dict], first: int = 1, live: bool = True) -> None:
    """Draw a call as it finishes, open only when it failed, so its fix shows at once."""
    failed = any("error" in call["result"] for call in calls)
    show_tool_calls(calls, first=first, live=live and failed)


RUNNING = {
    "search_documents": ("Searching documents", "query"),
    "retrieve_from_knowledge_base": ("Searching the Knowledge Base", "query"),
}


async def stream_answer(agent, question: str, calls_box, answer_box) -> tuple[str, list[dict]]:
    """Stream the agent's answer into ``answer_box`` and collect the tool calls."""
    view = streamlit_chat.ToolCallView(show_live_call, phrases=RUNNING)
    return await streamlit_chat.stream_answer(agent, question, calls_box, answer_box, view)


def suggest(suggestions: Sequence[tuple[str, str, str]], place: str) -> None:
    """Draw each suggested question as a button that asks it.

    Args:
        suggestions: Entries of ``SUGGESTIONS``.
        place: ``start`` or ``next``, the part of the page, which ``evidence.css`` styles.
    """
    with st.container(key=place, horizontal=True):
        for key, question, where in suggestions:
            st.button(
                question,
                key=f"{place}-{key}",
                help=where,
                on_click=streamlit_chat.queue_question,
                args=(st.session_state, question),
            )


def start_screen() -> None:
    """Draw the stored documents over the suggested questions, or say how to load them."""
    stored = document_counts()
    if "error" in stored:
        st.warning(f"{stored['error']}\n\n{stored['fix']}")
    else:
        st.html(evidence.field_html(stored["counts"]))
    with st.container(key="welcome"):
        st.markdown("### What do you want to check?")
    suggest(SUGGESTIONS, "start")


def stored_chunks() -> int:
    """Return how many chunks ``rag.documents`` holds, counted again only after an ingest."""
    if STORED not in st.session_state:
        st.session_state[STORED] = sum(document_counts().get("counts", {}).values())
    return st.session_state[STORED]


def show_conversation(transcript: Sequence[dict], answers: Sequence[evidence.Answer]) -> None:
    """Draw every turn: the question, then the answer's steps and its text with its links."""
    answer = iter(answers)
    for turn in transcript:
        with st.chat_message(turn["role"], avatar=streamlit_chat.AVATARS[turn["role"]]):
            if turn["role"] == "user":
                st.markdown(turn["content"])
            else:
                show_live_call(turn.get("calls", []))
                st.markdown(next(answer).text)


def suggest_next(transcript: Sequence[dict]) -> None:
    """Suggest the questions of ``SUGGESTIONS`` that the conversation has not asked."""
    asked = {turn["content"] for turn in transcript}
    left = [entry for entry in SUGGESTIONS if entry[1] not in asked]
    if left:
        suggest(left, "next")


def show_sources(answers: Sequence[evidence.Answer], answering: bool) -> None:
    """Draw the passages the answers cite, or a moving map while a question is answered."""
    with st.container(key="evidence"):
        if answering:
            st.html(evidence.searching_html(stored_chunks()))
        elif answers:
            intro = st.session_state.pop("new_answer", False)
            st.html(evidence.panel_html(answers, stored=stored_chunks(), intro=intro))


def main() -> None:
    """Draw the switches, the conversation with its sources and the input; answer a question.

    While a question is being answered, no suggestion is on the page, since a click on one would
    rerun the script and stop the turn. The citations are links that rerun nothing.
    """
    st.set_page_config(page_title=TITLE, layout="wide")
    st.html(STYLE)
    use_kb = header()
    agent = current_agent(use_kb)
    if agent is None:
        return
    transcript = st.session_state.setdefault("transcript", [])
    answering = streamlit_chat.PENDING_KEY in st.session_state
    # Emptied first while a question is answered, so nothing of the start screen stays to click.
    start = st.empty()
    if not transcript and not answering and streamlit_chat.FAILED_KEY not in st.session_state:
        with start.container():
            start_screen()
    chat, sources = st.columns([7, 5], gap="large")
    # The conversation scrolls on its own, to its end as it grows; evidence.css fits its height to
    # the window. Without a turn it would be an empty box under the start screen.
    thread = (
        chat.container(height=THREAD_HEIGHT, border=False, key="thread", autoscroll=True)
        if transcript or answering
        else chat
    )
    answers = evidence.read_answers(transcript)
    with thread:
        show_conversation(transcript, answers)
        if transcript and not answering:
            suggest_next(transcript)
    with sources:
        show_sources(answers, answering)

    def answer(question: str) -> None:
        with thread:
            ask(agent, question, transcript)

    streamlit_chat.take_question(st, ASK, answer)


def ask(agent, question: str, transcript: list[dict]) -> None:
    """Show the question, stream the agent's answer and record both in the transcript."""
    turns = len(transcript)
    streamlit_chat.ask(st, agent, question, transcript, stream_answer, model_id=CLAUDE_SONNET)
    st.session_state["new_answer"] = len(transcript) > turns


if __name__ == "__main__":
    main()
