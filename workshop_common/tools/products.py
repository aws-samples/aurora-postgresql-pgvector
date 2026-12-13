"""The ``search_products`` agent tool: hybrid full-text and vector search over ``products``.

The query ranks the catalog twice, once by cosine distance to the query embedding and once by
full-text rank, then fuses the two rankings with reciprocal rank fusion (RRF, k = 60). A row
that scores well in either list reaches the top, and a row in both lists beats a row in one.
"""

import re
from typing import Any, NamedTuple

import numpy as np
import psycopg
from strands import tool

from workshop_common.bedrock import embed
from workshop_common.db import checked_connect, settings_problem

MIN_RESULTS = 1
MAX_RESULTS = 20
CANDIDATES = 50
HNSW_EF_SEARCH = 2 * CANDIDATES
RRF_K = 60
DESCRIPTION_CHARS = 300

PRODUCTS_FIX = (
    "Run `uv run python 01-pgvector-fundamentals/load_products.py` from the repository root, or "
    "run the Lab 1 notebook to the end (Lab 1, task 3)."
)
NOT_LAB_1_FIX = (
    "It is not the table Lab 1 builds, so the Lab 1 load stops without changing it. Rename or "
    f"drop that table first. {PRODUCTS_FIX}"
)
PRODUCTS_SQL = """
    SELECT to_regclass('products') IS NOT NULL,
           EXISTS (
               SELECT 1 FROM pg_attribute
               WHERE attrelid = to_regclass('products') AND attname = 'embedding'
                 AND NOT attisdropped
           ),
           EXISTS (
               SELECT 1 FROM pg_attribute
               WHERE attrelid = to_regclass('products') AND attname = 'search_vector'
                 AND NOT attisdropped
           )
"""
EMBEDDED_ROWS_SQL = "SELECT count(*), count(*) FILTER (WHERE embedding IS NULL) FROM products"


def _any_word_query(parameter: str) -> str:
    """Return SQL that parses a ``websearch`` phrase and ORs its words together."""
    return (
        f"replace(websearch_to_tsquery('english', %({parameter})s)::text, ' & ', ' | ')::tsquery"
    )


CATEGORY_FILTER = "AND category = %(category)s"
EXCLUSION_FILTER = f"AND NOT (search_vector @@ {_any_word_query('negative')})"

# With relaxed scans, PostgreSQL can treat the HNSW output as sorted. The + 0 forces
# a fresh sort of the limited candidate set before rank fusion (pgvector, iterative scans).
VECTOR_LEG_SQL = """
    SELECT id, row_number() OVER (ORDER BY distance + 0, id) AS rank
    FROM (
        SELECT id, embedding <=> %(embedding)s AS distance
        FROM products
        WHERE true {filter} {exclusion}
        ORDER BY embedding <=> %(embedding)s
        LIMIT %(candidates)s
    ) AS nearest
"""

TEXT_LEG_SQL = (
    """
    SELECT id, row_number() OVER (ORDER BY rank_score DESC, id) AS rank
    FROM (
        SELECT id, ts_rank_cd(search_vector, """
    + _any_word_query("positive")
    + """) AS rank_score
        FROM products
        WHERE search_vector @@ """
    + _any_word_query("positive")
    + """ {filter} {exclusion}
        ORDER BY rank_score DESC, id
        LIMIT %(candidates)s
    ) AS matching
"""
)

HYBRID_SQL = (
    "WITH vector_leg AS (" + VECTOR_LEG_SQL + "),\n"
    "text_leg AS (" + TEXT_LEG_SQL + """),
fused AS (
    SELECT coalesce(v.id, t.id) AS id,
           coalesce(1.0 / (%(k)s + v.rank), 0) + coalesce(1.0 / (%(k)s + t.rank), 0) AS score
    FROM vector_leg v
    FULL OUTER JOIN text_leg t ON t.id = v.id
)
SELECT p.id, p.product_name, p.category, p.price, p.description, p.image_url, f.score
FROM fused f
JOIN products p ON p.id = f.id
ORDER BY f.score DESC, p.id
LIMIT %(limit)s
"""
)


def hybrid_sql(category: bool = False, negated: bool = False) -> str:
    """Return the hybrid query, with the category filter and the exclusion when asked for.

    The exclusion (``negated``) sits in both candidate queries, before their ``LIMIT``, so a
    negated word removes a product from the full-text list and from the vector list alike.

    Args:
        category: Add the category filter to both candidate queries.
        negated: Add the negated-words exclusion to both candidate queries.

    Returns:
        SQL with ``%(name)s`` parameters, ready for ``psycopg``.
    """
    return HYBRID_SQL.format(
        filter=CATEGORY_FILTER if category else "",
        exclusion=EXCLUSION_FILTER if negated else "",
    )


# One or more leading "-" negate a word or a quoted phrase. Dashes that stand alone are no
# word: left in the positive phrase, websearch would read them as a negation of the next word.
NEGATED_TERM = re.compile(r'(?<!\S)-+("[^"]*"|[^\s-]\S*)')
LONE_DASHES = re.compile(r"(?<!\S)-+(?!\S)")


def query_terms(query: str) -> tuple[str, str]:
    """Split a search phrase into its positive text and its negated text.

    ``websearch`` syntax marks a negated word or phrase with a leading ``-``. The text leg
    matches any positive word and excludes every row that contains a negated one, so the
    negated words must be parsed on their own and never joined into the OR query. A doubled
    ``--`` negates like a single ``-``; left on the word, ``websearch`` would read it as "rows
    without the word" and the exclusion would keep only rows that contain it. Dashes with a
    space on both sides are dropped, so "toy - robot" matches toy or robot.

    Args:
        query: The phrase as the shopper typed it.

    Returns:
        ``(positive, negative)``, each a ``websearch`` phrase that can be empty.
    """
    negative = " ".join(match.group(1) for match in NEGATED_TERM.finditer(query))
    positive = LONE_DASHES.sub(" ", NEGATED_TERM.sub(" ", query))
    return " ".join(positive.split()), negative


def apply_search_settings(
    conn: psycopg.Connection, category: str | None, negated: bool = False
) -> None:
    """Set the HNSW options for the current transaction (call inside ``conn.transaction()``).

    ``hnsw.ef_search`` is raised to ``HNSW_EF_SEARCH`` so that the index can return all
    ``CANDIDATES`` rows; at the default of 40 it returns at most 40. A category filter also
    turns on iterative scans so that a narrow category is not starved of candidates, and so
    does a negated word, which removes rows after the index scan.

    Args:
        conn: Connection with an open transaction.
        category: Optional category filter of the query that follows.
        negated: Whether the query that follows excludes negated words.
    """
    conn.execute(f"SET LOCAL hnsw.ef_search = {int(HNSW_EF_SEARCH)}")
    if category is not None or negated:
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")


def run_hybrid(
    conn: psycopg.Connection,
    embedding: Any,
    text: str,
    limit: int,
    category: str | None = None,
) -> list[tuple]:
    """Run the hybrid query in its own transaction and return the fused rows.

    Each row is ``(id, product_name, category, price, description, image_url, score)``.

    Args:
        conn: Open connection with the pgvector adapter registered.
        embedding: Query embedding.
        text: Query text for the full-text leg, in ``websearch`` syntax.
        limit: Number of fused rows to return.
        category: Optional top-level category that every row must belong to.

    Returns:
        The fused rows, best score first, at most ``limit`` of them.
    """
    positive, negative = query_terms(text)
    params = {
        "embedding": np.asarray(embedding, dtype=np.float32),
        "positive": positive,
        "negative": negative,
        "category": category,
        "candidates": CANDIDATES,
        "k": RRF_K,
        "limit": limit,
    }
    sql = hybrid_sql(category is not None, bool(negative))
    with conn.transaction():
        apply_search_settings(conn, category, bool(negative))
        return conn.execute(sql, params).fetchall()


def _row_to_dict(row: tuple) -> dict[str, Any]:
    identifier, name, category, price, description, image_url, score = row
    return {
        "id": identifier,
        "product_name": name,
        "category": category,
        "price": float(price) if price is not None else None,
        "description": (description or "")[:DESCRIPTION_CHARS],
        "image_url": image_url,
        "score": round(float(score), 6),
    }


class ProductsState(NamedTuple):
    """What ``products`` holds: whether it exists, its two search columns and its rows."""

    exists: bool
    has_embedding: bool
    has_search_vector: bool
    rows: int
    unembedded: int

    @property
    def not_lab_1_table(self) -> bool:
        """Whether ``products`` exists without an embedding column, so Lab 1 did not build it."""
        return self.exists and not self.has_embedding


def products_state(conn: psycopg.Connection) -> ProductsState:
    """Read the ``products`` table's columns, its row count and its rows without an embedding."""
    exists, has_embedding, has_search_vector = conn.execute(PRODUCTS_SQL).fetchone()
    rows = unembedded = 0
    if has_embedding:
        rows, unembedded = conn.execute(EMBEDDED_ROWS_SQL).fetchone()
    return ProductsState(exists, has_embedding, has_search_vector, rows, unembedded)


def embedding_problem(state: ProductsState) -> str | None:
    """Return why ``products`` is not a loaded catalog, else None.

    A loaded catalog has rows and an embedding in every row. The Lab 4 and Lab 6 checks, the
    ``search_products`` tool and ``load_products.py`` all decide with this function.
    """
    if not state.exists:
        return "the products table does not exist"
    if state.not_lab_1_table:
        return "the products table has no embedding column"
    if state.rows == 0:
        return "the products table is empty"
    if state.unembedded:
        verb = "has" if state.unembedded == 1 else "have"
        return f"{state.unembedded:,} of the {state.rows:,} rows in products {verb} no embedding"
    return None


def products_problem(conn: psycopg.Connection) -> dict[str, str] | None:
    """Return the ``{"error", "fix"}`` when ``products`` is not ready to search, else None.

    Search needs a loaded catalog (see ``embedding_problem``) and the full-text column that the
    last section of the Lab 1 notebook adds.
    """
    state = products_state(conn)
    error = embedding_problem(state)
    if error is None and not state.has_search_vector:
        error = "the products table has no search_vector column"
    if error is None:
        return None
    return {"error": error, "fix": NOT_LAB_1_FIX if state.not_lab_1_table else PRODUCTS_FIX}


def _category_hint(conn: psycopg.Connection, category: str | None) -> str | None:
    """Return a hint listing the valid categories when ``category`` matches no product."""
    if category is None:
        return None
    names = [row[0] for row in conn.execute("SELECT DISTINCT category FROM products ORDER BY 1")]
    if category in names:
        return None
    return f"No product has the category {category!r}. Valid categories: {', '.join(names)}."


@tool
def search_products(query: str, max_results: int = 5, category: str | None = None) -> dict:
    """Search the product catalog by meaning and by exact words at the same time.

    Use this to find products from a description ("a robot kit for a beginner who wants to learn
    to code") or from a name, model or other exact attribute ("Sphero SPRK+"). Put a leading
    ``-`` before a word or a quoted phrase to leave out products that contain it ("toy -plastic",
    'robot -"kit for kids"'). Only the other words are embedded, because the embedding model
    does not read ``-`` as "not". Pass ``category`` to restrict the search to one top-level
    category such as "Toys & Games".

    Args:
        query: What the shopper is looking for, in plain words. A leading ``-`` excludes a word
            or quoted phrase.
        max_results: How many products to return, clamped to 1 through 20.
        category: Optional top-level category that every result must belong to.

    Returns:
        A dict with ``query``, ``category``, ``count`` and ``results`` (each result has
        ``id``, ``product_name``, ``category``, ``price``, ``description``, ``image_url`` and
        ``score``), plus a ``hint`` listing the valid categories when ``category`` matches no
        product, or ``error`` and ``fix`` when the query is blank, the database settings are
        missing or unreachable, or the ``products`` table is missing, empty, has a row without
        an embedding or has no full-text column yet.
    """
    if not query.strip():
        return {"error": "the query is blank", "fix": "Pass a non-empty search phrase."}
    problem = settings_problem()
    if problem:
        return problem
    limit = max(MIN_RESULTS, min(MAX_RESULTS, int(max_results)))
    positive, negative = query_terms(query)
    embedding = embed(positive if negative and positive else query)
    conn, problem = checked_connect()
    if problem:
        return problem
    with conn:
        problem = products_problem(conn)
        if problem:
            return problem
        rows = run_hybrid(conn, embedding, query, limit, category)
        hint = None if rows else _category_hint(conn, category)
    response = {
        "query": query,
        "category": category,
        "count": len(rows),
        "results": [_row_to_dict(row) for row in rows],
    }
    if hint:
        response["hint"] = hint
    return response
