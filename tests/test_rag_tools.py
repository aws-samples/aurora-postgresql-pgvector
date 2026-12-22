"""Tests for the search_documents tool and the lab 2 ingest functions on a real PostgreSQL."""

import json
import zlib
from pathlib import Path

import numpy as np
import psycopg
import pytest
from botocore.exceptions import ClientError
from conftest import LIBPQ_FAILURE, LIBPQ_FAILURE_SHOWN
from pypdf import PdfReader, PdfWriter

from workshop_common.db import connect
from workshop_common.pins import EMBEDDING_MODEL
from workshop_common.tools import rag
from workshop_common.tools.rag import search_documents

DIMENSIONS = 1024
SCRATCH_DATABASE = "rag_tools_test"
LAB = "02-agentic-rag"
SAMPLE_PDF = Path(__file__).resolve().parent.parent / LAB / "data" / "Amazon Bedrock FAQs.pdf"


def _axis(index: int) -> list[float]:
    vector = np.zeros(DIMENSIONS, dtype=np.float32)
    vector[index] = 1.0
    return vector.tolist()


def _hashed_embedding(text: str) -> list[float]:
    vector = np.random.default_rng(zlib.crc32(text.encode())).standard_normal(DIMENSIONS)
    return (vector / np.linalg.norm(vector)).astype(np.float32).tolist()


@pytest.fixture
def ingest(load_lab_module):
    return load_lab_module(LAB, "ingest")


@pytest.fixture
def rag_db(conn, monkeypatch):
    """Create an empty scratch database and point the PG* settings at it."""
    conn.execute(f"DROP DATABASE IF EXISTS {SCRATCH_DATABASE} WITH (FORCE)")
    conn.execute(f"CREATE DATABASE {SCRATCH_DATABASE}")
    monkeypatch.setenv("PGDATABASE", SCRATCH_DATABASE)
    try:
        yield
    finally:
        conn.execute(f"DROP DATABASE IF EXISTS {SCRATCH_DATABASE} WITH (FORCE)")


@pytest.fixture
def documents(rag_db, ingest, monkeypatch):
    """Ingest three one-chunk documents whose embeddings are axes 0, 1 and 2."""
    vectors = {"alpha text": _axis(0), "beta text": _axis(1), "gamma text": _axis(2)}
    monkeypatch.setattr(ingest, "embed", vectors.__getitem__)
    monkeypatch.setattr(rag, "embed", lambda query: _axis(0))
    with connect() as db:
        ingest.ensure_schema(db)
        for name, text in (("a.pdf", "alpha text"), ("b.pdf", "beta text")):
            ingest.ingest_document(db, name, text)
        ingest.ingest_document(db, "c.pdf", "gamma text")


def _count(sql: str = "SELECT count(*) FROM rag.documents", *params) -> int:
    with connect() as db:
        return db.execute(sql, params).fetchone()[0]


def test_nearer_chunk_comes_first_with_its_distance(documents, monkeypatch):
    monkeypatch.setattr(rag, "embed", lambda query: _axis(1))
    result = search_documents("anything", k=3)

    assert [row["source"] for row in result["results"]][0] == "b.pdf"
    assert result["results"][0]["distance"] == pytest.approx(0.0, abs=1e-6)
    assert [row["distance"] for row in result["results"]] == sorted(
        row["distance"] for row in result["results"]
    )


def test_results_carry_the_documented_fields_and_serialize_to_json(documents):
    result = search_documents("anything", k=1)

    assert set(result) == {"results"}
    assert set(result["results"][0]) == {"source", "chunk_no", "content", "distance"}
    assert result["results"][0]["content"] == "alpha text"
    json.dumps(result)


@pytest.mark.parametrize(("requested", "expected"), [(50, 10), (0, 1), (-3, 1), (2, 2)])
def test_k_is_clamped_between_1_and_10(rag_db, ingest, monkeypatch, requested, expected):
    monkeypatch.setattr(ingest, "embed", _hashed_embedding)
    monkeypatch.setattr(rag, "embed", _hashed_embedding)
    with connect() as db:
        ingest.ensure_schema(db)
        for number in range(15):
            ingest.ingest_document(db, f"doc-{number}.pdf", f"text {number}")

    assert len(search_documents("text 3", k=requested)["results"]) == expected


def test_document_counts_lists_the_chunks_of_each_document(documents):
    counts = rag.document_counts()["counts"]

    assert sum(counts.values()) == 3 and set(counts.values()) == {1}


def test_document_counts_of_an_empty_database_says_how_to_load_the_documents(rag_db):
    assert rag.document_counts() == {"error": rag.NO_DOCUMENTS_TABLE, "fix": rag.DOCUMENTS_FIX}


def test_missing_table_returns_the_error_dict(rag_db, monkeypatch):
    monkeypatch.setattr(rag, "embed", lambda query: _axis(0))
    with psycopg.connect(autocommit=True) as db:
        db.execute("CREATE EXTENSION vector")
    result = search_documents("anything")

    assert "rag.documents" in result["error"]
    assert "Lab 2, task 1" in result["fix"]
    assert "ingest.py" in result["fix"]


def test_an_empty_table_returns_the_error_dict_naming_ingest(rag_db, ingest, monkeypatch):
    monkeypatch.setattr(rag, "embed", lambda query: _axis(0))
    with connect() as db:
        ingest.ensure_schema(db)

    assert search_documents("anything") == {
        "error": "the rag.documents table is empty",
        "fix": "Load the documents in Lab 2, task 1: run `uv run python 02-agentic-rag/ingest.py` "
        "from the repository root.",
    }


def test_missing_pghost_returns_the_error_dict_without_calling_bedrock(monkeypatch):
    monkeypatch.delenv("PGHOST", raising=False)

    def fail(text):
        raise AssertionError("embed must not run when the database settings are missing")

    monkeypatch.setattr(rag, "embed", fail)
    result = search_documents("anything")

    assert "PGHOST" in result["error"]
    assert "pg-env.sh" in result["fix"]


def test_unreachable_database_returns_the_error_dict(monkeypatch):
    monkeypatch.setenv("PGHOST", "127.0.0.1")
    monkeypatch.setenv("PGPORT", "1")
    monkeypatch.setattr(rag, "embed", lambda query: _axis(0))
    result = search_documents("anything")

    assert "database" in result["error"]
    assert "PGHOST" in result["fix"]


def test_blank_query_returns_the_error_dict(documents):
    result = search_documents("   ")

    assert "blank" in result["error"]


def test_reingesting_a_source_replaces_its_rows(rag_db, ingest, monkeypatch):
    monkeypatch.setattr(ingest, "embed", _hashed_embedding)
    long_text = "word " * 600
    with connect() as db:
        ingest.ensure_schema(db)
        first = ingest.ingest_document(db, "a.pdf", long_text)
        ingest.ingest_document(db, "b.pdf", "other")
        again = ingest.ingest_document(db, "a.pdf", long_text)
        shorter = ingest.ingest_document(db, "a.pdf", "short")

    assert first == again > 1
    assert shorter == 1
    assert _count("SELECT count(*) FROM rag.documents WHERE source = 'a.pdf'") == 1
    assert _count("SELECT count(*) FROM rag.documents WHERE source = 'b.pdf'") == 1


def test_failed_embedding_keeps_the_previous_rows(rag_db, ingest, monkeypatch):
    monkeypatch.setattr(ingest, "embed", _hashed_embedding)
    with connect() as db:
        ingest.ensure_schema(db)
        ingest.ingest_document(db, "a.pdf", "original")

        def boom(text):
            raise RuntimeError("bedrock down")

        monkeypatch.setattr(ingest, "embed", boom)
        with pytest.raises(RuntimeError):
            ingest.ingest_document(db, "a.pdf", "replacement")

    assert _count("SELECT count(*) FROM rag.documents WHERE content = 'original'") == 1


def test_ensure_schema_is_idempotent_and_builds_the_hnsw_index(rag_db, ingest):
    with connect() as db:
        ingest.ensure_schema(db)
        ingest.ensure_schema(db)
        index = db.execute(
            "SELECT indexdef FROM pg_indexes WHERE schemaname = 'rag' AND tablename = 'documents'"
        ).fetchall()

    assert any("hnsw" in row[0] and "vector_cosine_ops" in row[0] for row in index)


def test_pdf_ingest_stores_the_file_name_and_numbers_the_chunks(rag_db, ingest, monkeypatch):
    monkeypatch.setattr(ingest, "embed", _hashed_embedding)
    with connect() as db:
        ingest.ensure_schema(db)
        stored = ingest.ingest_pdf(db, SAMPLE_PDF)
        rows = db.execute("SELECT DISTINCT source FROM rag.documents").fetchall()
        numbers = [r[0] for r in db.execute("SELECT chunk_no FROM rag.documents ORDER BY 1")]

    assert rows == [("Amazon Bedrock FAQs.pdf",)]
    assert stored > 10
    assert numbers == list(range(stored))


def test_pdf_without_text_fails_with_a_clear_message(rag_db, ingest, tmp_path):
    blank = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with blank.open("wb") as handle:
        writer.write(handle)

    with connect() as db:
        ingest.ensure_schema(db)
        with pytest.raises(ValueError, match="blank.pdf.*no extractable text"):
            ingest.ingest_pdf(db, blank)


def test_default_documents_are_the_two_faq_pdfs(ingest):
    assert [path.name for path in ingest.default_documents()] == [
        "Amazon Aurora FAQs.pdf",
        "Amazon Bedrock FAQs.pdf",
    ]
    assert all(path.is_file() for path in ingest.default_documents())


def _write_pdf(path: Path, *, password: str | None = None, with_text: bool = True) -> Path:
    """Write a small PDF: page 1 of the sample FAQ, or a blank page, optionally encrypted."""
    writer = PdfWriter()
    if with_text:
        writer.add_page(PdfReader(SAMPLE_PDF).pages[5])
    else:
        writer.add_blank_page(width=200, height=200)
    if password:
        writer.encrypt(password)
    with path.open("wb") as handle:
        writer.write(handle)
    return path


@pytest.fixture
def mixed_files(tmp_path):
    """One good PDF and three unreadable files, in an order that puts the good one last."""
    not_a_pdf = tmp_path / "notes.pdf"
    not_a_pdf.write_text("this is plain text, not a PDF")
    return {
        "encrypted": _write_pdf(tmp_path / "locked.pdf", password="secret"),
        "not_pdf": not_a_pdf,
        "blank": _write_pdf(tmp_path / "scan.pdf", with_text=False),
        "good": _write_pdf(tmp_path / "good.pdf"),
    }


def test_main_reports_each_unreadable_file_ingests_the_rest_and_exits_non_zero(
    rag_db, ingest, monkeypatch, mixed_files, capsys
):
    monkeypatch.setattr(ingest, "embed", _hashed_embedding)
    order = ["encrypted", "not_pdf", "blank", "good"]

    status = ingest.main([str(mixed_files[key]) for key in order])

    captured = capsys.readouterr()
    assert status == 1
    assert "locked.pdf" in captured.err and "encrypted" in captured.err
    assert "notes.pdf" in captured.err and "not a readable PDF" in captured.err
    assert "scan.pdf" in captured.err and "no extractable text" in captured.err
    assert "Traceback" not in captured.err
    assert "good.pdf:" in captured.out and "chunks stored" in captured.out
    assert "3 of 4 files were not ingested" in captured.err
    assert _count("SELECT count(DISTINCT source) FROM rag.documents") == 1
    assert _count("SELECT count(*) FROM rag.documents WHERE source = 'good.pdf'") > 0


def test_main_exits_zero_when_every_file_is_ingested(rag_db, ingest, monkeypatch, mixed_files):
    monkeypatch.setattr(ingest, "embed", _hashed_embedding)

    assert ingest.main([str(mixed_files["good"])]) == 0


def test_main_stops_with_the_bedrock_fix_keeps_the_stored_files_and_exits_1(
    rag_db, ingest, monkeypatch, tmp_path, capsys
):
    first, second = _write_pdf(tmp_path / "first.pdf"), _write_pdf(tmp_path / "second.pdf")

    def refuse_once_a_file_is_stored(text):
        if _count():
            raise ClientError(
                {"Error": {"Code": "AccessDeniedException", "Message": "No access to the model."}},
                "InvokeModel",
            )
        return _hashed_embedding(text)

    monkeypatch.setattr(ingest, "embed", refuse_once_a_file_is_stored)

    status = ingest.main([str(first), str(second)])

    captured = capsys.readouterr()
    assert status == 1
    assert captured.out.startswith("first.pdf: ") and "second.pdf" not in captured.out
    assert captured.err == (
        f"Amazon Bedrock in us-west-2 refused the call to {EMBEDDING_MODEL}: the AWS identity in "
        "use is not allowed to call it, or its credentials have expired (AccessDeniedException: "
        "No access to the model). Fix: Allow the IAM role or user in use to invoke "
        f"{EMBEDDING_MODEL} in us-west-2, then try again. If it uses temporary credentials, they "
        "may have expired. On the workshop box, the instance role supplies the credentials: in "
        "the terminal that started this command or app, stop it, run `unset AWS_ACCESS_KEY_ID "
        "AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_PROFILE`, then start it again. On your own "
        "computer, refresh your AWS credentials, then start it again the same way. Files reported "
        "as stored are kept. A rerun ingests every file again and replaces its chunks, so none "
        "are stored twice.\n"
    )
    assert _count("SELECT count(DISTINCT source) FROM rag.documents") == 1


@pytest.mark.parametrize(
    ("kind", "words"),
    [
        ("encrypted", "encrypted"),
        ("not_pdf", "not a readable PDF"),
        ("blank", "no extractable text"),
    ],
)
def test_ingest_pdf_raises_one_clear_error_naming_the_file(
    rag_db, ingest, mixed_files, kind, words
):
    path = mixed_files[kind]
    with connect() as db:
        ingest.ensure_schema(db)
        with pytest.raises(ingest.UnreadableDocumentError, match=f"{path.name}.*{words}"):
            ingest.ingest_pdf(db, path)


def test_main_shows_the_reason_when_database_settings_are_missing(
    ingest, monkeypatch, mixed_files, capsys
):
    monkeypatch.delenv("PGHOST", raising=False)

    status = ingest.main([str(mixed_files["good"])])

    err = capsys.readouterr().err
    assert status == 1
    assert "PGHOST is not set" in err
    assert "Could not reach the database" not in err


def test_main_says_could_not_reach_the_database_for_an_operational_error(
    ingest, monkeypatch, mixed_files, capsys
):
    monkeypatch.setenv("PGHOST", "127.0.0.1")
    monkeypatch.setenv("PGPORT", "1")

    status = ingest.main([str(mixed_files["good"])])

    assert status == 1
    assert "Could not reach the database" in capsys.readouterr().err


def test_main_hides_the_host_its_address_and_the_user_of_a_failed_connection(
    ingest, monkeypatch, mixed_files, capsys
):
    def refuse():
        raise psycopg.OperationalError(LIBPQ_FAILURE)

    monkeypatch.setattr(ingest, "connect", refuse)

    status = ingest.main([str(mixed_files["good"])])

    assert status == 1
    assert capsys.readouterr().err == f"Could not reach the database: {LIBPQ_FAILURE_SHOWN}\n"
