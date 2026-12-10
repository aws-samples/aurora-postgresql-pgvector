"""Lab 3 agent tools: movie search and review summaries computed inside Aurora PostgreSQL.

Aurora machine learning (the ``aws_ml`` extension) lets SQL call Amazon Bedrock. These tools
only run SQL: the query embedding (Titan Text Embeddings V2) and the review summary (Claude)
are produced by the database through ``aws_bedrock.invoke_model_get_embeddings`` and
``aws_bedrock.invoke_model``, not by this Python process. The SQL functions
``movie.get_top6_movies`` and ``movie.get_reviews_summary`` live in
``03-aurora-ml/data/functions.sql``.
"""

import json
import os
from typing import Any

import psycopg
from psycopg.rows import dict_row
from strands import tool

from workshop_common.db import connect
from workshop_common.pins import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL

EMBEDDING_MODEL_ID = EMBEDDING_MODEL
MIN_RESULTS = 1
MAX_RESULTS = 20
DEFAULT_RESULTS = 5
OVERVIEW_CHARS = 300

FACTS_SQL = """
    SELECT
        to_regclass('movie.movies') IS NOT NULL AS movies_table,
        to_regclass('movie.reviews') IS NOT NULL AS reviews_table,
        to_regprocedure('movie.get_top6_movies(text)') IS NOT NULL AS top6_function,
        to_regprocedure('movie.get_reviews_summary(bigint)') IS NOT NULL AS summary_function,
        EXISTS (
            SELECT 1 FROM pg_attribute
            WHERE attrelid = to_regclass('movie.movies')
              AND attname = 'movie_embedding' AND NOT attisdropped
        ) AS embedding_column,
        EXISTS (
            SELECT 1 FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
            WHERE n.nspname = 'aws_bedrock' AND p.proname = 'invoke_model_get_embeddings'
        ) AS embeddings_function,
        EXISTS (
            SELECT 1 FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
            WHERE n.nspname = 'aws_bedrock' AND p.proname = 'invoke_model'
        ) AS model_function
"""

HAS_EMBEDDINGS_SQL = "SELECT EXISTS (SELECT 1 FROM movie.movies WHERE movie_embedding IS NOT NULL)"

MISSING_TEXT = {
    "movies_table": "the movie.movies table does not exist",
    "reviews_table": "the movie.reviews table does not exist",
    "top6_function": "the function movie.get_top6_movies does not exist",
    "summary_function": "the function movie.get_reviews_summary does not exist",
    "embedding_column": "the column movie.movies.movie_embedding does not exist",
    "embeddings_function": (
        "aws_bedrock.invoke_model_get_embeddings does not exist (the aws_ml extension is not "
        "installed in this database)"
    ),
    "model_function": (
        "aws_bedrock.invoke_model does not exist (the aws_ml extension is not installed in "
        "this database)"
    ),
}
SETUP_FIX = (
    "Finish module 4: run `psql -f 03-aurora-ml/setup.sql` from the repository root, which "
    "installs aws_ml and loads the movies, then `uv run python 03-aurora-ml/fill_embeddings.py` "
    "to embed them. The cluster needs the Bedrock IAM role the workshop template provides."
)

RECOMMEND_NEEDS = ("movies_table", "embedding_column", "embeddings_function", "top6_function")
SEARCH_NEEDS = ("movies_table", "embedding_column", "embeddings_function")
SUMMARY_NEEDS = ("movies_table", "reviews_table", "model_function", "summary_function")

TOP6_SQL = "SELECT id, title, poster, overview FROM movie.get_top6_movies(%s)"

SEARCH_SQL = """
    SELECT id, title, overview, poster, distance
    FROM (
        SELECT m.id, m.title, m.overview, m.poster,
               m.movie_embedding <=> (
                   SELECT aws_bedrock.invoke_model_get_embeddings(
                       model_id := 'amazon.titan-embed-text-v2:0',
                       content_type := 'application/json',
                       json_key := 'embedding',
                       model_input := %(query_json)s::text
                   )::vector(1024)
               ) AS distance
        FROM movie.movies m
        WHERE m.movie_embedding IS NOT NULL
        ORDER BY distance
        LIMIT %(limit)s
    ) AS nearest
    ORDER BY distance
"""

TITLE_SQL = "SELECT title FROM movie.movies WHERE id = %s::bigint"
SUMMARY_SQL = "SELECT movie.get_reviews_summary(%s::bigint)"


def _checked_connection(
    needs: tuple[str, ...], *, needs_embeddings: bool = False
) -> tuple[psycopg.Connection | None, dict[str, str] | None]:
    """Open a connection and check the objects a tool needs.

    Returns:
        ``(connection, None)`` when everything exists, or ``(None, {"error", "fix"})`` when the
        database settings are missing, the database is unreachable, or an object is missing.
    """
    if not os.environ.get("PGHOST"):
        return None, {
            "error": "PGHOST is not set, so the database settings are missing",
            "fix": "Run `source ~/.workshop/pg-env.sh` in the terminal that starts this agent.",
        }
    try:
        conn = connect()
    except psycopg.OperationalError as error:
        return None, {
            "error": f"could not connect to the database: {error}",
            "fix": "Check PGHOST, PGPORT, PGUSER, PGPASSWORD and that the database is running.",
        }
    try:
        found = conn.cursor(row_factory=dict_row).execute(FACTS_SQL).fetchone()
        missing = [MISSING_TEXT[need] for need in needs if not found[need]]
        if not missing and needs_embeddings:
            if not conn.execute(HAS_EMBEDDINGS_SQL).fetchone()[0]:
                missing = ["no movie has an embedding yet (movie.movies.movie_embedding is empty)"]
    except BaseException:
        conn.close()
        raise
    if missing:
        conn.close()
        return None, {"error": "; ".join(missing), "fix": SETUP_FIX}
    return conn, None


def _shorten(text: str | None) -> str:
    text = text or ""
    return text if len(text) <= OVERVIEW_CHARS else text[:OVERVIEW_CHARS] + "..."


@tool
def recommend_movies(query: str) -> dict:
    """Recommend the six movies closest in meaning to a description.

    The database embeds the query with Amazon Titan Text Embeddings V2 through Aurora machine
    learning (``movie.get_top6_movies``) and returns the six nearest movies by cosine distance,
    nearest first. Use it for requests such as "movies like Alien" or "a cozy mystery set in
    Italy". The results carry an ``id`` that ``summarize_reviews`` accepts.

    Args:
        query: What the participant wants to watch, in plain words.

    Returns:
        A dict with ``results``, a list of six items with ``id``, ``title``, ``poster`` (a path
        on the image host) and ``overview`` (shortened); or ``error`` and ``fix`` when the query
        is blank, the database settings are missing or unreachable, or the movie data, the
        embeddings or Aurora machine learning are not set up yet.
    """
    if not query.strip():
        return {"error": "the query is blank", "fix": "Pass a non-empty description."}
    conn, problem = _checked_connection(RECOMMEND_NEEDS, needs_embeddings=True)
    if problem:
        return problem
    with conn, conn.cursor(row_factory=dict_row) as cursor:
        rows = cursor.execute(TOP6_SQL, (query,)).fetchall()
    return {"results": [{**row, "overview": _shorten(row["overview"])} for row in rows]}


@tool
def search_movies(query: str, k: int = DEFAULT_RESULTS) -> dict:
    """Search movies by meaning and return the nearest ones with their cosine distance.

    One SQL statement embeds the query inside Aurora (Aurora machine learning calls Amazon
    Titan Text Embeddings V2) and orders the movies by cosine distance to it. A small
    ``distance`` means a close match. Use it instead of ``recommend_movies`` when you need more
    or fewer than six movies, or the distances.

    Args:
        query: What to look for, in plain words.
        k: How many movies to return, clamped to 1 through 20. A value that is not a whole
            number gives 5.

    Returns:
        A dict with ``results``, a list ordered nearest first whose items have ``id``,
        ``title``, ``overview`` (shortened), ``poster`` and ``distance``; or ``error`` and
        ``fix`` when the query is blank, the database settings are missing or unreachable, or the
        movie data, the embeddings or Aurora machine learning are not set up yet.
    """
    if not query.strip():
        return {"error": "the query is blank", "fix": "Pass a non-empty search phrase."}
    limit = _clamped_limit(k)
    request = {"inputText": query, "dimensions": EMBEDDING_DIMENSIONS, "normalize": True}
    conn, problem = _checked_connection(SEARCH_NEEDS, needs_embeddings=True)
    if problem:
        return problem
    with conn, conn.cursor(row_factory=dict_row) as cursor:
        rows = cursor.execute(
            SEARCH_SQL, {"query_json": json.dumps(request), "limit": limit}
        ).fetchall()
    return {"results": [_search_row(row) for row in rows]}


def _clamped_limit(k: object) -> int:
    """Return ``k`` clamped to the allowed range, or the default when it is not a whole number."""
    if isinstance(k, bool) or not isinstance(k, (int, str)):
        return DEFAULT_RESULTS
    try:
        return max(MIN_RESULTS, min(MAX_RESULTS, int(k)))
    except ValueError:
        return DEFAULT_RESULTS


def _search_row(row: dict[str, Any]) -> dict[str, Any]:
    return {**row, "overview": _shorten(row["overview"]), "distance": round(row["distance"], 6)}


@tool
def summarize_reviews(movie_id: int) -> dict:
    """Summarize the reviews of one movie with Claude, which runs inside the database.

    ``movie.get_reviews_summary`` gathers the movie's reviews and sends them to Claude through
    Aurora machine learning (``aws_bedrock.invoke_model``). The model call happens in the
    database, not in this agent, and takes a few seconds. Get the ``movie_id`` from
    ``recommend_movies`` or ``search_movies``.

    Args:
        movie_id: The ``id`` of the movie, as returned by the search tools.

    Returns:
        A dict with ``movie_id``, ``title`` and ``summary`` (plain text; it says so when the
        movie has no reviews); or ``error`` and ``fix`` when no movie has that id, the database
        settings are missing or unreachable, or the movie data or Aurora machine learning are
        not set up yet.
    """
    conn, problem = _checked_connection(SUMMARY_NEEDS)
    if problem:
        return problem
    with conn:
        row = conn.execute(TITLE_SQL, (int(movie_id),)).fetchone()
        if row is None:
            return {
                "error": f"no movie has the id {movie_id}",
                "fix": "Find an id with recommend_movies or search_movies first.",
            }
        summary = conn.execute(SUMMARY_SQL, (int(movie_id),)).fetchone()[0]
    return {"movie_id": int(movie_id), "title": row[0], "summary": summary}
