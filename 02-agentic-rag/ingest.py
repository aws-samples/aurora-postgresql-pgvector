"""Load PDFs into Aurora PostgreSQL: read, chunk, embed and store in ``rag.documents``.

Run from the repository root:

    uv run python 02-agentic-rag/ingest.py                 # the two FAQ PDFs in data/
    uv run python 02-agentic-rag/ingest.py report.pdf ...  # the files you name

Re-running for a file replaces that file's rows, so ingesting twice never duplicates chunks.
"""

import logging
import sys
from pathlib import Path
from typing import IO

import numpy as np
import psycopg
from botocore.exceptions import BotoCoreError, ClientError
from pgvector.psycopg import register_vector
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PyPdfError

from workshop_common.bedrock import aws_failure, embed
from workshop_common.chunking import chunk_text
from workshop_common.db import connect
from workshop_common.pins import EMBEDDING_MODEL
from workshop_common.redaction import redacted_error

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_FILE_NAMES = ("Amazon Aurora FAQs.pdf", "Amazon Bedrock FAQs.pdf")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
STOPPED = (
    "Files reported as stored are kept. A rerun ingests every file again and replaces its "
    "chunks, so none are stored twice."
)

# pypdf repairs minor cross-reference damage on its own and logs each repair as a warning.
logging.getLogger("pypdf").setLevel(logging.ERROR)


class UnreadableDocumentError(ValueError):
    """A file cannot be ingested; the message names the file and the likely cause."""


SCHEMA_SQL = (
    "CREATE EXTENSION IF NOT EXISTS vector",
    "CREATE SCHEMA IF NOT EXISTS rag",
    """
    CREATE TABLE IF NOT EXISTS rag.documents (
        id bigserial PRIMARY KEY,
        source text NOT NULL,
        chunk_no int NOT NULL,
        content text NOT NULL,
        embedding vector(1024) NOT NULL,
        UNIQUE (source, chunk_no)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS documents_embedding_idx
    ON rag.documents USING hnsw (embedding vector_cosine_ops)
    """,
)


def default_documents() -> list[Path]:
    """Return the two sample FAQ PDFs that ship with the lab."""
    return [DATA_DIR / name for name in DEFAULT_FILE_NAMES]


def ensure_schema(conn: psycopg.Connection) -> None:
    """Create the extension, the ``rag`` schema, the table and its HNSW index if missing.

    Args:
        conn: Autocommit connection.
    """
    for statement in SCHEMA_SQL:
        conn.execute(statement)
    register_vector(conn)


def read_pdf(source: str | Path | IO[bytes], name: str | None = None) -> str:
    """Return the text of every page of a PDF, pages separated by a blank line.

    Args:
        source: A file path or a binary file object.
        name: The file name to use in error messages; defaults to the file name of a path.

    Raises:
        UnreadableDocumentError: If the PDF is encrypted, corrupt or not a PDF.
    """
    if name is None:
        name = Path(source).name
    try:
        reader = PdfReader(source)
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except FileNotDecryptedError as error:
        raise UnreadableDocumentError(
            f"{name}: the PDF is encrypted. Remove the password and ingest it again."
        ) from error
    except PyPdfError as error:
        raise UnreadableDocumentError(
            f"{name}: not a readable PDF. The file is corrupt or is not a PDF ({error})."
        ) from error


def ingest_document(conn: psycopg.Connection, name: str, text: str) -> int:
    """Replace the rows of ``name`` with the chunks of ``text``.

    Chunks are embedded first. The delete and the inserts then run in one transaction, so a
    failure at any point leaves the previous rows in place.

    Args:
        conn: Autocommit connection with the pgvector adapter registered.
        name: The source name stored with every chunk (the file name).
        text: The document text.

    Returns:
        The number of chunks stored.

    Raises:
        UnreadableDocumentError: If ``text`` produces no chunks (for example a scanned PDF).
    """
    chunks = chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    if not chunks:
        raise UnreadableDocumentError(
            f"{name}: no extractable text. A scanned image without text needs OCR before it can "
            "be ingested."
        )
    rows = [
        (name, number, chunk, np.asarray(embed(chunk), dtype=np.float32))
        for number, chunk in enumerate(chunks)
    ]
    with conn.transaction():
        conn.execute("DELETE FROM rag.documents WHERE source = %s", (name,))
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO rag.documents (source, chunk_no, content, embedding) "
                "VALUES (%s, %s, %s, %s)",
                rows,
            )
    return len(rows)


def ingest_pdf(
    conn: psycopg.Connection, source: str | Path | IO[bytes], name: str | None = None
) -> int:
    """Read a PDF and replace its rows in ``rag.documents``.

    Args:
        conn: Autocommit connection with the pgvector adapter registered.
        source: A file path or a binary file object.
        name: The source name to store; defaults to the file name of a path.

    Returns:
        The number of chunks stored.

    Raises:
        UnreadableDocumentError: If the PDF is encrypted, corrupt, not a PDF or has no text.
    """
    if name is None:
        name = Path(source).name
    return ingest_document(conn, name, read_pdf(source, name))


def ingest_all(conn: psycopg.Connection, paths: list[Path]) -> int:
    """Ingest each path, report unreadable files on stderr and return how many failed."""
    failed = 0
    for path in paths:
        try:
            print(f"{path.name}: {ingest_pdf(conn, path)} chunks stored", flush=True)
        except UnreadableDocumentError as error:
            print(error, file=sys.stderr)
            failed += 1
    return failed


def main(arguments: list[str]) -> int:
    """Ingest the PDFs named in ``arguments``, or the sample FAQs when there are none.

    Returns:
        0 when every file was ingested, 1 when a file is missing, the database settings are
        missing or unreachable, any file could not be read, or Amazon Bedrock refused an
        embedding call. That last one stops the run; the files stored before it are kept.
    """
    paths = [Path(argument) for argument in arguments] or default_documents()
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        print(f"File not found: {', '.join(missing)}", file=sys.stderr)
        return 1
    try:
        with connect() as conn:
            ensure_schema(conn)
            failed = ingest_all(conn, paths)
    except psycopg.OperationalError as error:
        print(f"Could not reach the database: {redacted_error(error)}", file=sys.stderr)
        return 1
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    except (ClientError, BotoCoreError) as error:
        print(aws_failure(error, EMBEDDING_MODEL), STOPPED, file=sys.stderr)
        return 1
    if failed:
        print(f"{failed} of {len(paths)} files were not ingested.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
