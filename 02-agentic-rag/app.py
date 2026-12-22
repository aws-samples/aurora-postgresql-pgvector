"""Streamlit chat for the lab 2 agent.

Run from the repository root:

    uv run streamlit run 02-agentic-rag/app.py

The start screen suggests questions. The chat streams each answer. When it ends, every claim gets
a button for the passage it cites, which opens beside the answer with the closest wording marked,
over a map of the search. The tool calls follow as numbered steps: the retriever, the query, what
came back and how long it took. The switches at the top add the Knowledge Base tool when ``KB_ID``
holds a Knowledge Base ID and ingest uploaded PDFs into Aurora.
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
QUESTION_CHARS = 160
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
CITED_NOTE = "The closest wording is marked. Does it support the claim?"
NOT_CITED_NOTE = "The answer cites no passage. This is the nearest one the search returned."
NOT_RETURNED = "The answer cites this, but no search returned it. Do not trust the claim."
STORED = "stored_chunks"
MAP_CAPTION = "**Everything this search returned** :gray[closer to **?** is a better match]"
SCORE_HELP = "Relevance score from the Knowledge Base, higher is closer"


def header() -> bool:
    """Draw the title and the switches; return whether the Knowledge Base tool is on."""
    title, switches = st.columns([4, 5], vertical_alignment="bottom")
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


def suggest(suggestions: Sequence[tuple[str, str, str]], *, place: str, joined: str) -> None:
    """Draw each suggested question as a button that asks it.

    Args:
        suggestions: Entries of ``SUGGESTIONS``.
        place: ``start`` or ``next``, the part of the page, which ``evidence.css`` styles.
        joined: What separates the question from where its answer is.
    """
    with st.container(key=place):
        for key, question, where in suggestions:
            st.button(
                f"{question}{joined}:small[{where}]",
                key=f"{place}-{key}",
                width="stretch",
                on_click=streamlit_chat.queue_question,
                args=(st.session_state, question),
            )


def start_screen() -> None:
    """Draw the suggested questions beside the stored documents, or say how to load them."""
    st.markdown("### What do you want to check?")
    st.markdown("Pick a question to start, or type your own below.")
    questions, documents = st.columns([5, 6], gap="large")
    with questions:
        suggest(SUGGESTIONS, place="start", joined="  \n")
    stored = document_counts()
    with documents:
        if "error" in stored:
            st.warning(f"{stored['error']}\n\n{stored['fix']}")
        else:
            st.html(evidence.field_html(stored["counts"]))


def stored_chunks() -> int:
    """Return how many chunks ``rag.documents`` holds, counted again only after an ingest."""
    if STORED not in st.session_state:
        st.session_state[STORED] = sum(document_counts().get("counts", {}).values())
    return st.session_state[STORED]


def pick(key: str | None) -> None:
    """Show the passage of the citation button ``key`` from the next run on."""
    st.session_state["picked"] = key


def cited_passages(blocks: Sequence[evidence.Block]) -> dict[str, tuple[evidence.Passage, str]]:
    """Return ``{button key: (passage, claim)}`` for each citation of a passage a tool returned."""
    return {
        f"{number}-{place}": (citation.passage, block.text)
        for number, block in enumerate(blocks)
        for place, citation in enumerate(block.citations)
        if citation.passage is not None
    }


def show_claims(blocks: Sequence[evidence.Block], picked: str | None) -> None:
    """Draw the answer: a claim beside a button per passage it cites, and other text as it is."""
    for number, block in enumerate(blocks):
        if not block.citations:
            st.markdown(block.text)
            continue
        with st.container(key=f"claim-{number}"):
            text, buttons = st.columns([5, 1.45])
            text.markdown(block.text)
            for place, citation in enumerate(block.citations):
                key = f"{number}-{place}"
                buttons.button(
                    citation.label,
                    key=f"cite-{key}",
                    width="stretch",
                    type="primary" if key == picked else "secondary",
                    disabled=citation.passage is None,
                    help=NOT_RETURNED if citation.passage is None else None,
                    on_click=pick,
                    args=(key,),
                )


def show_evidence(
    found: Sequence[evidence.Passage],
    cited: dict[str, tuple[evidence.Passage, str]],
    picked: str | None,
) -> None:
    """Draw the picked passage as a page, then the search that returned it as a map.

    When the answer cites no passage, the page is the nearest one, unmarked.
    """
    passage, claim = cited.get(picked) or (evidence.nearest(found)[0], None)
    note = CITED_NOTE if cited else NOT_CITED_NOTE
    # A passage of an earlier turn is not in ``found``: that search is not on the page.
    returned = [other for other in found if other.call == passage.call and passage in found]
    returned = returned or [passage]
    stored = stored_chunks() if passage.in_aurora else 0
    with st.container(key="evidence"):
        st.html(evidence.sheet_html(passage, claim, note))
        st.markdown(MAP_CAPTION)
        st.html(
            evidence.map_html(
                returned,
                passage,
                [cited_passage.key for cited_passage, _ in cited.values()],
                others=max(0, stored - len(returned)),
                intro=st.session_state.pop("new_answer", False),
            )
        )


def show_answer(question: str, answer: dict, earlier: Sequence[dict]) -> None:
    """Draw the latest answer: its claims and steps on the left, its evidence on the right.

    Args:
        question: The question it answers.
        answer: The answer's transcript turn.
        earlier: The turns before it, whose passages the answer may still cite.
    """
    calls = answer.get("calls", [])
    found = evidence.passages(calls)
    before = [call for turn in reversed(earlier) for call in turn.get("calls", [])]
    blocks = evidence.claims(answer["content"], found + evidence.passages(before))
    cited = cited_passages(blocks)
    picked = st.session_state.get("picked")
    if picked not in cited:
        picked = next(iter(cited), None)
    left, right = st.columns([6, 5], gap="large")
    with left:
        st.markdown(f"### {streamlit_ui.escape(streamlit_ui.shorten(question, QUESTION_CHARS))}")
        show_claims(blocks, picked)
        failed = any("error" in call["result"] for call in calls)
        show_tool_calls(calls, live=failed)
        asked = {turn["content"] for turn in earlier} | {question}
        left_over = [entry for entry in SUGGESTIONS if entry[1] not in asked]
        if left_over:
            st.markdown("**Try next**")
            suggest(left_over, place="next", joined=" ")
    if found or cited:
        with right:
            show_evidence(found, cited, picked)


def show_earlier(transcript: Sequence[dict]) -> None:
    """Draw the turns before the latest one, closed."""
    if not transcript:
        return
    with st.expander(f"Earlier in this conversation: {len(transcript) // 2}"):
        streamlit_chat.replay_transcript(st, list(transcript), show_tool_calls)


def show_page(transcript: Sequence[dict]) -> None:
    """Draw the latest answer with its evidence, or the start screen before the first question."""
    if transcript:
        show_answer(transcript[-2]["content"], transcript[-1], transcript[:-2])
        show_earlier(transcript[:-2])
    elif streamlit_chat.FAILED_KEY not in st.session_state:
        start_screen()


def main() -> None:
    """Draw the switches, the page and the chat input, and answer a new question.

    While a question is being answered, no citation or suggestion button is on the page, since a
    click on one would rerun the script and stop the turn.
    """
    st.set_page_config(page_title=TITLE, layout="wide")
    st.html(STYLE)
    use_kb = header()
    agent = current_agent(use_kb)
    if agent is None:
        return
    transcript = st.session_state.setdefault("transcript", [])
    # Emptied first while a question is answered, so nothing of the last page stays to click.
    page = st.empty()
    if streamlit_chat.PENDING_KEY not in st.session_state:
        with page.container():
            show_page(transcript)
    streamlit_chat.take_question(st, ASK, lambda question: ask(agent, question, transcript))


def ask(agent, question: str, transcript: list[dict]) -> None:
    """Stream the agent's answer beside a moving map and record the turn in the transcript."""
    turns = len(transcript)
    live, search = st.columns([6, 5], gap="large")
    search.html(evidence.searching_html(stored_chunks()))
    with live:
        streamlit_chat.ask(st, agent, question, transcript, stream_answer, model_id=CLAUDE_SONNET)
    st.session_state["new_answer"] = len(transcript) > turns
    st.session_state.pop("picked", None)


if __name__ == "__main__":
    main()
