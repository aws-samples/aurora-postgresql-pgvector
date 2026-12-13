"""Tests for the lab 2 Streamlit app's handlers, with Streamlit replaced by a recording double."""

import asyncio
import io
import json
import sys
import threading
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import psycopg
import pytest
from conftest import (
    LIBPQ_FAILURE,
    LIBPQ_FAILURE_SHOWN,
    ChatAgent,
    ScriptedModel,
    add_message,
    said,
)
from pypdf import PdfReader, PdfWriter
from strands import Agent, tool
from streamlit.runtime.scriptrunner import StopException

from workshop_common import streamlit_chat
from workshop_common.db import connect
from workshop_common.pins import CLAUDE_SONNET, EMBEDDING_MODEL

LAB = "02-agentic-rag"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB
SAMPLE_PDF = LAB_DIR / "data" / "Amazon Bedrock FAQs.pdf"
SCRATCH_DATABASE = "rag_app_test"


class FakeUpload(io.BytesIO):
    """The parts of Streamlit's UploadedFile the handlers use: a name, a size and the bytes."""

    def __init__(self, name: str, data: bytes, size: int | None = None):
        super().__init__(data)
        self.name = name
        self.size = len(data) if size is None else size


def _pdf_bytes(*, password: str | None = None, with_text: bool = True) -> bytes:
    writer = PdfWriter()
    if with_text:
        writer.add_page(PdfReader(SAMPLE_PDF).pages[5])
    else:
        writer.add_blank_page(width=200, height=200)
    if password:
        writer.encrypt(password)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


@pytest.fixture
def app(load_lab_module, monkeypatch):
    """Load the app module with a recording Streamlit double and a dict session state."""
    monkeypatch.syspath_prepend(str(LAB_DIR))
    module = load_lab_module(LAB, "app")
    fake = MagicMock()
    fake.session_state = {}
    monkeypatch.setattr(module, "st", fake)
    return module


@pytest.fixture
def scratch_db(conn, monkeypatch):
    conn.execute(f"DROP DATABASE IF EXISTS {SCRATCH_DATABASE} WITH (FORCE)")
    conn.execute(f"CREATE DATABASE {SCRATCH_DATABASE}")
    monkeypatch.setenv("PGDATABASE", SCRATCH_DATABASE)
    try:
        yield
    finally:
        conn.execute(f"DROP DATABASE IF EXISTS {SCRATCH_DATABASE} WITH (FORCE)")


@pytest.fixture
def stored_sources(app, scratch_db, monkeypatch):
    """Stub the embedding call and return a function listing the sources stored so far."""
    monkeypatch.setitem(
        app.ingest_pdf.__globals__, "embed", lambda text: np.ones(1024, dtype=np.float32)
    )

    def sources() -> list[str]:
        with connect() as db:
            if not db.execute("SELECT to_regclass('rag.documents')").fetchone()[0]:
                return []
            rows = db.execute("SELECT DISTINCT source FROM rag.documents ORDER BY 1").fetchall()
        return [row[0] for row in rows]

    return sources


def _errors(app) -> list[str]:
    return [call.args[0] for call in app.st.sidebar.error.call_args_list]


def test_unreadable_uploads_show_one_message_each_and_the_rest_are_ingested(app, stored_sources):
    uploads = [
        FakeUpload("locked.pdf", _pdf_bytes(password="secret")),
        FakeUpload("notes.pdf", b"plain text, not a PDF"),
        FakeUpload("scan.pdf", _pdf_bytes(with_text=False)),
        FakeUpload("good.pdf", _pdf_bytes()),
    ]

    app.ingest_uploads(uploads)

    errors = _errors(app)
    assert len(errors) == 3
    assert "locked.pdf" in errors[0] and "encrypted" in errors[0]
    assert "notes.pdf" in errors[1] and "not a readable PDF" in errors[1]
    assert "scan.pdf" in errors[2] and "no extractable text" in errors[2]
    assert app.st.sidebar.success.call_count == 1
    assert stored_sources() == ["good.pdf"]


def test_an_upload_without_pghost_says_to_restart_the_app_after_loading_the_settings(
    app, monkeypatch
):
    monkeypatch.delenv("PGHOST", raising=False)

    app.ingest_uploads([FakeUpload("good.pdf", _pdf_bytes())])

    assert _errors(app) == [
        "PGHOST is not set, so the database settings are missing. In the terminal that started "
        "this command or app, stop it, run `source ~/.workshop/pg-env.sh`, then start it again."
    ]
    assert app.st.sidebar.success.call_count == 0


def test_a_file_over_the_size_limit_is_rejected_by_name(app, stored_sources):
    big = FakeUpload("huge.pdf", _pdf_bytes(), size=app.MAX_UPLOAD_BYTES + 1)

    app.ingest_uploads([big, FakeUpload("good.pdf", _pdf_bytes())])

    errors = _errors(app)
    assert len(errors) == 1
    assert "huge.pdf" in errors[0] and "20 MB" in errors[0]
    assert stored_sources() == ["good.pdf"]


def test_a_batch_over_the_file_limit_is_rejected_as_a_whole(app, stored_sources):
    uploads = [FakeUpload(f"f{n}.pdf", _pdf_bytes()) for n in range(app.MAX_FILES_PER_BATCH + 1)]

    app.ingest_uploads(uploads)

    errors = _errors(app)
    assert len(errors) == 1
    assert str(app.MAX_FILES_PER_BATCH) in errors[0]
    assert stored_sources() == []


def test_limits_are_20_mb_and_5_files(app):
    assert app.MAX_UPLOAD_BYTES == 20 * 1024 * 1024
    assert app.MAX_FILES_PER_BATCH == 5


def test_the_uploader_states_the_same_size_limit_the_app_enforces(app):
    config = tomllib.loads((LAB_DIR.parent / ".streamlit" / "config.toml").read_text())

    assert config["server"]["maxUploadSize"] * 1024 * 1024 == app.MAX_UPLOAD_BYTES


def test_a_failed_answer_shows_the_error_and_removes_the_unanswered_turn(app):
    async def boom(*args):
        raise RuntimeError("throttled after retries")

    app.stream_answer = boom
    agent = ChatAgent(said("earlier"))
    transcript = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "ok"}]

    app.ask(agent, "new question", transcript)

    app.st.error.assert_called_once()
    assert "throttled after retries" in app.st.error.call_args.args[0]
    assert [turn["content"] for turn in transcript] == ["earlier", "ok"]
    assert len(agent.messages) == 1


def test_a_failed_answer_also_drops_messages_the_agent_added_before_failing(app):
    agent = ChatAgent()

    async def fail_after_adding(agent_arg, question, calls_box, answer_box):
        await add_message(agent_arg, said(question))
        raise RuntimeError("model unavailable")

    app.stream_answer = fail_after_adding
    transcript: list[dict] = []

    app.ask(agent, "q", transcript)

    assert agent.messages == []
    assert transcript == []


def test_a_successful_answer_is_appended_to_the_transcript(app):
    async def answer(agent_arg, question, calls_box, answer_box):
        return "the answer", [{"name": "search_documents"}]

    app.stream_answer = answer
    transcript: list[dict] = []

    app.ask(ChatAgent(), "q", transcript)

    assert [turn["role"] for turn in transcript] == ["user", "assistant"]
    assert transcript[1]["content"] == "the answer"
    app.st.error.assert_not_called()


def test_switching_the_toggle_keeps_messages_and_the_conversation_manager_state(app):
    first = app.current_agent(False)
    first.messages.append({"role": "user", "content": [{"text": "hello"}]})
    first.conversation_manager.removed_message_count = 7

    second = app.current_agent(True)

    assert second is not first
    assert second.messages == first.messages
    assert second.conversation_manager.removed_message_count == 7
    assert second.tool_names == ["search_documents", "retrieve_from_knowledge_base"]


def test_a_turn_stopped_after_the_toggle_started_a_new_one_drops_only_itself(app, monkeypatch):
    """Toggle the Knowledge Base while a tool runs, ask again, then let the first turn stop.

    This is the order Streamlit's fast reruns allowed: the toggle started a second run at once,
    with an agent rebuilt on the same messages, while the first run still waited on its tool.
    The first run's stop then arrives at its next write. The config now makes the rerun wait;
    either way the stopped turn must take out its own question and messages, not the newest.
    """
    transcript: list[dict] = []
    first_run = threading.get_ident()
    stopped_runs: set[int] = set()

    @tool(name="search_documents")
    def toggle_and_ask_again(query: str) -> str:
        """Stand in for the search while the participant toggles the KB and asks again."""
        stopped_runs.add(first_run)
        second_run = threading.Thread(
            target=app.ask, args=(app.current_agent(True), "second", transcript)
        )
        second_run.start()
        second_run.join()
        return json.dumps({"results": []})

    class StoppedAnswer(streamlit_chat.LiveAnswer):
        def working(self, label):
            if threading.get_ident() in stopped_runs:
                raise StopException()
            super().working(label)

    models = {
        False: ScriptedModel(("tool", "search_documents", {"query": "q"}), ("text", "unused")),
        True: ScriptedModel(("text", "The second answer.")),
    }
    monkeypatch.setattr(
        app,
        "build_agent",
        lambda *, with_kb: Agent(
            model=models[with_kb], tools=[toggle_and_ask_again], callback_handler=None
        ),
    )
    monkeypatch.setattr(streamlit_chat, "LiveAnswer", StoppedAnswer)

    with pytest.raises(StopException):
        app.ask(app.current_agent(False), "first", transcript)

    assert [(turn["role"], turn["content"]) for turn in transcript] == [
        ("user", "second"),
        ("assistant", "The second answer."),
    ]
    messages = app.st.session_state["agent"].messages
    assert [block.get("text") for message in messages for block in message["content"]] == [
        "second",
        "The second answer.",
    ]


# --- the look: header, sidebar and one step per tool call ----------------------------------------


def chunk(distance: float, source: str = "Amazon Aurora FAQs.pdf", number: int = 22) -> dict:
    return {"source": source, "chunk_no": number, "content": "text", "distance": distance}


def search_call(result: dict, **extra) -> dict:
    found = {"name": "search_documents", "input": {"query": "Aurora copies", "k": 5}}
    return {**found, "result": result, "outcome": "unused", **extra}


def test_the_readme_quotes_the_badges_the_retriever_steps_show(app):
    chunks = search_call({"results": [chunk(d) for d in (0.25, 0.182, 0.3, 0.31, 0.4)]})
    passages = {
        "name": "retrieve_from_knowledge_base",
        "input": {"query": "storage"},
        "result": {"results": [{"content": "text", "score": s} for s in (0.71, 0.6, 0.5, 0.4)]},
        "outcome": "unused",
    }
    readme = " ".join((LAB_DIR / "README.md").read_text(encoding="utf-8").split())

    badges = [app.retrieval_outcome(chunks), app.retrieval_outcome(passages)]

    assert badges == ["5 chunks, nearest 0.182", "4 passages, best score 0.710"]
    assert all(f"`{badge}`" in readme for badge in badges)
    assert "number of results" not in readme


def test_a_search_step_shows_the_chunk_count_the_nearest_distance_and_the_duration(
    app, expander_labels
):
    found = search_call({"results": [chunk(0.25, number=23), chunk(0.182)]}, ms=38)

    app.show_tool_calls([found], first=1, live=True)

    assert expander_labels(app.st) == [
        (
            ":gray[1] `search_documents` :gray[Aurora copies] "
            ":orange-badge[2 chunks, nearest 0.182] :gray[38 ms]",
            True,
        )
    ]
    rows = app.st.dataframe.call_args.args[0]
    assert rows == [
        {"Source": "Amazon Aurora FAQs.pdf", "Chunk": 23, "Distance": 0.25},
        {"Source": "Amazon Aurora FAQs.pdf", "Chunk": 22, "Distance": 0.182},
    ]
    assert app.st.dataframe.call_args.kwargs["hide_index"] is True
    app.st.column_config.ProgressColumn.assert_called_once_with(
        "Distance",
        help="Cosine distance from pgvector, lower is closer",
        min_value=0.0,
        max_value=1.0,
        format="%.3f",
    )
    app.st.json.assert_called_once_with(
        {"input": found["input"], "result": found["result"]}, expanded=False
    )


def test_a_knowledge_base_step_shows_passages_by_score(app, expander_labels):
    passage = "word " * 40
    found = {
        "name": "retrieve_from_knowledge_base",
        "input": {"query": "VACUUM options"},
        "result": {
            "results": [
                {"content": passage, "source_uri": "s3://docs/pg16.pdf", "score": 0.71},
                {"content": "short", "source_uri": None, "score": None},
            ]
        },
        "outcome": "2 results",
        "ms": 1400,
    }

    app.show_tool_calls([found], first=2, live=True)

    assert expander_labels(app.st) == [
        (
            ":gray[2] `retrieve_from_knowledge_base` :gray[VACUUM options] "
            ":orange-badge[2 passages, best score 0.710] :gray[1.4 s]",
            False,
        )
    ]
    rows = app.st.dataframe.call_args.args[0]
    assert [row["Source URI"] for row in rows] == ["s3://docs/pg16.pdf", None]
    assert [row["Score"] for row in rows] == [0.71, None]
    assert rows[0]["Passage"] == passage.strip()[:120].rstrip() + "..."
    app.st.column_config.ProgressColumn.assert_called_once_with(
        "Score",
        help="Relevance score from the Knowledge Base, higher is closer",
        min_value=0.0,
        max_value=1.0,
        format="%.3f",
    )


def test_one_chunk_is_singular(app, expander_labels):
    app.show_tool_calls([search_call({"results": [chunk(0.3)]})])

    assert ":orange-badge[1 chunk, nearest 0.300]" in expander_labels(app.st)[0][0]


def test_zero_results_show_a_yellow_badge_and_no_table(app, expander_labels):
    found = search_call({"results": []}, outcome="0 results", ms=12)

    app.show_tool_calls([found])

    assert expander_labels(app.st)[0][0].endswith(":yellow-badge[0 results] :gray[12 ms]")
    app.st.dataframe.assert_not_called()


def test_an_error_shows_a_red_badge_and_the_error_with_its_fix(app, expander_labels):
    result = {"error": "the rag.documents table is empty", "fix": "Run `ingest.py`."}
    found = search_call(result, outcome="error: the rag.documents table is empty", ms=5)

    app.show_tool_calls([found])

    assert ":red-badge[error\\: the rag.documents table is empty]" in expander_labels(app.st)[0][0]
    app.st.error.assert_called_once_with("the rag.documents table is empty\n\nRun `ingest.py`.")
    app.st.dataframe.assert_not_called()


def test_a_replayed_turn_without_durations_is_collapsed_and_shows_no_duration(app, expander_labels):
    app.show_tool_calls([search_call({"results": [chunk(0.182)]})])

    label, expanded = expander_labels(app.st)[0]
    assert label.endswith(":orange-badge[1 chunk, nearest 0.182]")
    assert expanded is False


def test_a_submitted_question_is_answered_with_the_input_disabled(app, monkeypatch):
    asked = []
    monkeypatch.setattr(app, "ask", lambda agent, question, transcript: asked.append(question))
    st = app.st
    st.toggle.return_value = False
    st.button.return_value = False
    st.session_state.update(agent=SimpleNamespace(messages=[]), agent_kb=False)
    st.session_state[streamlit_chat.PENDING_KEY] = "How many copies?"

    app.main()

    assert asked == ["How many copies?"]
    st.chat_input.assert_called_with(
        streamlit_chat.WAIT, key=streamlit_chat.WAIT_KEY, disabled=True
    )
    st.rerun.assert_called_once_with()


def test_the_page_opens_with_the_lab_the_title_and_what_the_agent_does(app, shown_captions):
    app.st.chat_input.return_value = None
    app.st.toggle.return_value = False
    app.st.button.return_value = False
    app.st.session_state.update(agent=SimpleNamespace(messages=[]), agent_kb=False)

    app.main()

    app.st.set_page_config.assert_called_once_with(
        page_title="Agentic RAG on Aurora PostgreSQL", layout="centered"
    )
    app.st.markdown.assert_any_call(":primary[Lab 2]")
    app.st.title.assert_called_once_with("Agentic RAG on Aurora PostgreSQL")
    caption = shown_captions(app.st)[0]
    assert caption == app.CAPTION and len(caption) < 120


def test_the_sidebar_lists_the_retrievers_the_upload_and_the_models_last(app):
    app.st.toggle.return_value = False
    app.st.button.return_value = False

    app.sidebar()

    written = [c for c in app.st.mock_calls if c[0] in ("markdown", "toggle")]
    assert written[0] == ("markdown", (":material/database: **pgvector workshop**",), {})
    assert ("markdown", ("**Retrievers**",), {}) in written
    assert ("markdown", ("`search_documents`",), {}) in written
    assert ("markdown", ("`retrieve_from_knowledge_base`",), {}) in written
    assert ("markdown", ("**Add PDFs to Aurora**",), {}) in written
    assert app.st.toggle.call_args.args[0] == "Add the Knowledge Base tool"
    assert app.st.file_uploader.call_args.args[0] == "PDF files"
    assert app.st.button.call_args.args[0] == "Ingest"
    model_line = written[-1][1][0]
    assert model_line == f":gray[:small[{app.MODEL_LINE}]]"
    assert CLAUDE_SONNET in model_line and EMBEDDING_MODEL in model_line


def test_a_running_search_is_named_with_its_query_while_it_runs(app, tool_agent, live_labels):
    agent = tool_agent(
        ("search_documents", {"query": "Aurora copies of data"}),
        ("retrieve_from_knowledge_base", {"query": "storage"}),
    )
    answer = MagicMock()

    asyncio.run(app.stream_answer(agent, "q", MagicMock(), answer))

    assert live_labels(answer) == [
        "Searching documents\\: Aurora copies of data",
        "Thinking",
        "Searching the Knowledge Base\\: storage",
        "Thinking",
    ]


def test_the_knowledge_base_toggle_is_off_and_shows_the_fix_while_kb_id_is_not_usable(
    app, monkeypatch
):
    problem = {"error": "KB_ID is 'None', which is not set", "fix": "Run `export KB_ID=...`."}
    monkeypatch.setattr(app, "kb_problem", lambda: problem)
    monkeypatch.setenv("KB_ID", "None")
    app.st.button.return_value = False

    app.sidebar()

    toggle = app.st.toggle.call_args.kwargs
    assert toggle["disabled"] is True
    assert toggle["help"] == "KB\\_ID is 'None', which is not set. Run `export KB_ID=...`."


def test_the_knowledge_base_toggle_is_on_offer_once_kb_id_names_a_knowledge_base(app, monkeypatch):
    monkeypatch.setattr(app, "kb_problem", lambda: None)
    monkeypatch.delenv("KB_ID", raising=False)
    app.st.button.return_value = False

    app.sidebar()

    toggle = app.st.toggle.call_args.kwargs
    assert toggle["disabled"] is False and toggle["help"] is None


def test_the_command_line_streams_the_answer_then_lists_the_tool_calls(
    load_lab_module, monkeypatch, capsys, command_line_agent, one_tool_call
):
    monkeypatch.syspath_prepend(str(LAB_DIR))
    lab_agent = load_lab_module(LAB, "agent")
    found = '{"results": [{"source": "Aurora.pdf", "chunk_no": 3}]}'
    agent = command_line_agent(
        one_tool_call("search_documents", {"query": "copies"}, found), "Six copies."
    )
    monkeypatch.setattr(lab_agent, "build_agent", lambda with_kb: agent)
    monkeypatch.setattr(sys, "argv", ["agent.py", "How many copies?"])

    lab_agent.main()

    assert capsys.readouterr().out.splitlines() == [
        "Six copies.",
        "",
        'tool: search_documents({"query": "copies"}) -> 1 result',
    ]


def test_an_upload_that_cannot_connect_hides_the_host_its_address_and_the_user(app, monkeypatch):
    def refuse():
        raise psycopg.OperationalError(LIBPQ_FAILURE)

    monkeypatch.setattr(app, "connect", refuse)

    app.ingest_uploads([FakeUpload("good.pdf", _pdf_bytes())])

    assert _errors(app) == [LIBPQ_FAILURE_SHOWN]
