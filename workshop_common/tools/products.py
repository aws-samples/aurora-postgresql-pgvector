"""The ``search_products`` agent tool: hybrid full-text and vector search over ``products``.

The query ranks the catalog twice, once by cosine distance to the query embedding and once by
full-text rank, then fuses the two rankings with reciprocal rank fusion (RRF, k = 60). A row
that scores well in either list reaches the top, and a row in both lists beats a row in one.
"""

from typing import Any

import numpy as np
from strands import tool

from workshop_common.bedrock import embed
from workshop_common.db import connect

MIN_RESULTS = 1
MAX_RESULTS = 20
CANDIDATES = 50
RRF_K = 60
DESCRIPTION_CHARS = 300

CATEGORY_FILTER = "AND category = %(category)s"

HYBRID_SQL = """
WITH vector_leg AS (
    SELECT id, row_number() OVER (ORDER BY distance) AS rank
    FROM (
        SELECT id, embedding <=> %(embedding)s AS distance
        FROM products
        WHERE true {filter}
        ORDER BY embedding <=> %(embedding)s
        LIMIT %(candidates)s
    ) AS nearest
),
text_leg AS (
    SELECT id, row_number() OVER (ORDER BY rank_score DESC, id) AS rank
    FROM (
        SELECT id, ts_rank_cd(search_vector, tsq.query) AS rank_score
        FROM products,
             (SELECT replace(websearch_to_tsquery('english', %(text)s)::text, ' & ', ' | ')
                     ::tsquery AS query) AS tsq
        WHERE search_vector @@ tsq.query {filter}
        ORDER BY rank_score DESC
        LIMIT %(candidates)s
    ) AS matching
),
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


@tool
def search_products(query: str, max_results: int = 5, category: str | None = None) -> dict:
    """Search the product catalog by meaning and by exact words at the same time.

    Use this to find products from a description ("a quiet keyboard for travel") or from a
    name, model or other exact attribute ("Logitech K380"). Pass ``category`` to restrict the
    search to one top-level category such as "Toys & Games".

    Args:
        query: What the shopper is looking for, in plain words.
        max_results: How many products to return, clamped to 1 through 20.
        category: Optional top-level category that every result must belong to.

    Returns:
        A dict with ``query``, ``category``, ``count`` and ``results`` (each result has
        ``id``, ``product_name``, ``category``, ``price``, ``description``, ``image_url`` and
        ``score``), or ``error`` and ``fix`` when the query is blank or the ``products`` table
        does not exist yet.
    """
    if not query.strip():
        return {"error": "the query is blank", "fix": "Pass a non-empty search phrase."}
    limit = max(MIN_RESULTS, min(MAX_RESULTS, int(max_results)))
    with connect() as conn:
        if not conn.execute("SELECT to_regclass('products') IS NOT NULL").fetchone()[0]:
            return {
                "error": "the products table does not exist",
                "fix": "Run module 2 (pgvector fundamentals) to load and embed the catalog.",
            }
        params = {
            "embedding": np.asarray(embed(query), dtype=np.float32),
            "text": query,
            "category": category,
            "candidates": CANDIDATES,
            "k": RRF_K,
            "limit": limit,
        }
        with conn.transaction():
            if category is not None:
                conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            rows = conn.execute(
                HYBRID_SQL.format(filter=CATEGORY_FILTER if category is not None else ""), params
            ).fetchall()
    return {
        "query": query,
        "category": category,
        "count": len(rows),
        "results": [_row_to_dict(row) for row in rows],
    }
