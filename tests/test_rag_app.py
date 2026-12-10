"""Tests for the lab 2 Streamlit app's handlers, with Streamlit replaced by a recording double."""

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from pypdf import PdfReader, PdfWriter

from workshop_common.db import connect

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


def test_a_failed_answer_shows_the_error_and_removes_the_unanswered_turn(app):
    async def boom(*args):
        raise RuntimeError("throttled after retries")

    app.stream_answer = boom
    agent = SimpleNamespace(messages=[{"role": "user", "content": [{"text": "earlier"}]}])
    transcript = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "ok"}]

    app.ask(agent, "new question", transcript)

    app.st.error.assert_called_once()
    assert "throttled after retries" in app.st.error.call_args.args[0]
    assert [turn["content"] for turn in transcript] == ["earlier", "ok"]
    assert len(agent.messages) == 1


def test_a_failed_answer_also_drops_messages_the_agent_added_before_failing(app):
    agent = SimpleNamespace(messages=[])

    async def fail_after_adding(agent_arg, question, calls_box, answer_box):
        agent_arg.messages.append({"role": "user", "content": [{"text": question}]})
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

    app.ask(SimpleNamespace(messages=[]), "q", transcript)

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
