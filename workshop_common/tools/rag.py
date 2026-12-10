"""The ``search_documents`` agent tool: nearest-chunk search over ``rag.documents``.

The lab 2 ingest script splits PDFs into chunks, embeds each chunk with Titan Text Embeddings V2
and stores them in ``rag.documents``. This tool embeds the question the same way and returns the
chunks closest to it by cosine distance. You control the chunking and the SQL, which is what
separates this retriever from the Amazon Bedrock Knowledge Base one.
"""

import os
from typing import Any

import numpy as np
import psycopg
from strands import tool

from workshop_common.bedrock import embed
from workshop_common.db import connect

MIN_RESULTS = 1
MAX_RESULTS = 10

SEARCH_SQL = """
    SELECT source, chunk_no, content, embedding <=> %(embedding)s AS distance
    FROM rag.documents
    ORDER BY embedding <=> %(embedding)s, id
    LIMIT %(limit)s
"""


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
        ``rag.documents`` table does not exist yet.
    """
    if not query.strip():
        return {"error": "the query is blank", "fix": "Pass a non-empty search phrase."}
    if not os.environ.get("PGHOST"):
        return {
            "error": "PGHOST is not set, so the database settings are missing",
            "fix": "Run `source ~/.workshop/pg-env.sh` in the terminal that starts this agent.",
        }
    limit = max(MIN_RESULTS, min(MAX_RESULTS, int(k)))
    embedding = embed(query)
    try:
        conn = connect()
    except psycopg.OperationalError as error:
        return {
            "error": f"could not connect to the database: {error}",
            "fix": "Check PGHOST, PGPORT, PGUSER, PGPASSWORD and that the database is running.",
        }
    with conn:
        if not conn.execute("SELECT to_regclass('rag.documents') IS NOT NULL").fetchone()[0]:
            return {
                "error": "the rag.documents table does not exist",
                "fix": (
                    "Load the documents in module 3, task 1: run "
                    "`uv run python 02-agentic-rag/ingest.py` from the repository root."
                ),
            }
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
