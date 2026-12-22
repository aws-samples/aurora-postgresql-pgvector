"""The ``search_documents`` agent tool: nearest-chunk search over ``rag.documents``.

The lab 2 ingest script splits PDFs into chunks, embeds each chunk with Titan Text Embeddings V2
and stores them in ``rag.documents``. This tool embeds the question the same way and returns the
chunks closest to it by cosine distance. You control the chunking and the SQL, which is what
separates this retriever from the Amazon Bedrock Knowledge Base one.
"""

from typing import Any

import numpy as np
import psycopg
from strands import tool

from workshop_common.bedrock import embed
from workshop_common.db import checked_connect, settings_problem

MIN_RESULTS = 1
MAX_RESULTS = 10

SEARCH_SQL = """
    SELECT source, chunk_no, content, embedding <=> %(embedding)s AS distance
    FROM rag.documents
    ORDER BY embedding <=> %(embedding)s, id
    LIMIT %(limit)s
"""
COUNT_SQL = "SELECT source, count(*) FROM rag.documents GROUP BY source ORDER BY 2 DESC, 1"
NO_DOCUMENTS_TABLE = "the rag.documents table does not exist"
NO_DOCUMENTS = "the rag.documents table is empty"
DOCUMENTS_FIX = (
    "Load the documents in Lab 2, task 1: run `uv run python 02-agentic-rag/ingest.py` from the "
    "repository root."
)


def documents_problem(conn: psycopg.Connection) -> dict[str, str] | None:
    """Return the ``{"error", "fix"}`` when ``rag.documents`` does not exist or is empty, else None.

    ``ingest.py`` creates the table before it embeds anything, so a first run that stops early
    leaves it empty.
    """
    if not conn.execute("SELECT to_regclass('rag.documents') IS NOT NULL").fetchone()[0]:
        return {"error": NO_DOCUMENTS_TABLE, "fix": DOCUMENTS_FIX}
    if not conn.execute("SELECT EXISTS (SELECT 1 FROM rag.documents)").fetchone()[0]:
        return {"error": NO_DOCUMENTS, "fix": DOCUMENTS_FIX}
    return None


def document_counts() -> dict[str, Any]:
    """Return ``{"counts": {source: chunks}}``, the largest first, or the ``error`` and ``fix``."""
    conn, problem = checked_connect()
    if problem:
        return problem
    with conn:
        problem = documents_problem(conn)
        return problem or {"counts": dict(conn.execute(COUNT_SQL).fetchall())}


@tool
def search_documents(query: str, k: int = 5) -> dict:
    """Search the PDF chunks stored in Aurora PostgreSQL by meaning.

    Use this for questions about the documents the participant ingested into the database. Each
    result is a passage with the file it came from (``source``) and its position in that file
    (``chunk_no``). A small ``distance`` means the passage is close to the question. Search again
    with different words when the results do not answer the question.

    Args:
        query: The question or topic to look for, in plain words.
        k: How many passages to return, clamped to 1 through 10.

    Returns:
        A dict with ``results``, a list ordered by cosine distance (nearest first) whose items
        have ``source``, ``chunk_no``, ``content`` and ``distance``; or ``error`` and ``fix`` when
        the query is blank, the database settings are missing or unreachable, or the
        ``rag.documents`` table does not exist yet or is empty.
    """
    if not query.strip():
        return {"error": "the query is blank", "fix": "Pass a non-empty search phrase."}
    problem = settings_problem()
    if problem:
        return problem
    limit = max(MIN_RESULTS, min(MAX_RESULTS, int(k)))
    embedding = embed(query)
    conn, problem = checked_connect()
    if problem:
        return problem
    with conn:
        problem = documents_problem(conn)
        if problem:
            return problem
        params = {"embedding": np.asarray(embedding, dtype=np.float32), "limit": limit}
        rows = conn.execute(SEARCH_SQL, params).fetchall()
    return {"results": [_row_to_dict(row) for row in rows]}


def _row_to_dict(row: tuple) -> dict[str, Any]:
    source, chunk_no, content, distance = row
    return {
        "source": source,
        "chunk_no": chunk_no,
        "content": content,
        "distance": round(float(distance), 6),
    }
