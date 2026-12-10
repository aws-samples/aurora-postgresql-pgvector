"""The ``search_travel_knowledge`` agent tool: nearest-sentence search over the travel table.

Lab 5's loader stores 500 travel sentences in ``travel_knowledge_base`` with a Titan Text
Embeddings V2 vector each. This tool embeds the question the same way and returns the sentences
closest to it by cosine distance.
"""

import os

import numpy as np
import psycopg
from strands import tool

from workshop_common.bedrock import embed
from workshop_common.db import connect, table_exists

MIN_RESULTS = 1
MAX_RESULTS = 10

SEARCH_SQL = """
    SELECT id, content, category, embedding <=> %(embedding)s AS distance
    FROM public.travel_knowledge_base
    ORDER BY embedding <=> %(embedding)s, id
    LIMIT %(limit)s
"""


@tool
def search_travel_knowledge(query: str, k: int = 5) -> dict:
    """Search the travel knowledge base in Aurora PostgreSQL by meaning.

    Use this for questions about destinations, food, history, transportation and travel tips.
    Each result is one sentence with its ``category``. A small ``distance`` means the sentence is
    close to the question. Search again with different words when the results do not answer it.

    Args:
        query: The question or topic to look for, in plain words.
        k: How many sentences to return, clamped to 1 through 10.

    Returns:
        A dict with ``results``, a list ordered by cosine distance (nearest first) whose items
        have ``id``, ``content``, ``category`` and ``distance``; or ``error`` and ``fix`` when
        the query is blank, the database settings are missing or unreachable, or the
        ``travel_knowledge_base`` table does not exist yet.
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
        if not table_exists(conn, "public.travel_knowledge_base"):
            return {
                "error": "the travel_knowledge_base table does not exist",
                "fix": (
                    "Load the knowledge base in module 6: run "
                    "`uv run python 05-valkey-cache-memory/load_travel_knowledge_base.py` "
                    "from the repository root."
                ),
            }
        params = {"embedding": np.asarray(embedding, dtype=np.float32), "limit": limit}
        rows = conn.execute(SEARCH_SQL, params).fetchall()
    return {"results": [_row_to_dict(row) for row in rows]}


def _row_to_dict(row: tuple) -> dict:
    row_id, content, category, distance = row
    return {
        "id": row_id,
        "content": content,
        "category": category,
        "distance": round(float(distance), 6),
    }
