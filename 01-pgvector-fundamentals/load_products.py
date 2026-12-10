"""Load Lab 1's product catalog into ``products`` without the notebook.

Run it from the repository root when you skipped Lab 1 and a later lab needs ``products``:

    uv run python 01-pgvector-fundamentals/load_products.py

When ``products`` already holds every catalog row with its embedding, as it does after the Lab 1
notebook, the script embeds nothing and drops nothing. It only adds the full-text column if that
is missing. Otherwise it embeds every product with Titan Text Embeddings V2 and loads the rows
through the same functions the Lab 1 notebook calls (``workshop_common/catalog.py``), then adds
the full-text column that the ``search_products`` tool reads. Embedding the 10,002 products takes
a few minutes. A load removes the two HNSW indexes that Lab 1, tasks 2 and 3 build, and says so.
"""

import sys
import time

import psycopg

from workshop_common.bedrock import region
from workshop_common.catalog import add_search_column, embed_all, load_products, read_catalog
from workshop_common.db import checked_connect

ALREADY_LOADED = (
    "products already holds all {rows:,} catalog rows with their embeddings. Nothing was "
    "embedded, loaded or dropped."
)
SEARCH_COLUMN_ADDED = "Added the full-text column that search_products reads."
INDEXES_NOT_BUILT = (
    "The Lab 1 vector indexes are not built: Lab 1, task 2 builds products_embedding_hnsw "
    "(notebook section 3), and Lab 1, task 3 builds products_embedding_halfvec (notebook section "
    "5). Until then, a vector search reads every row."
)


def complete_rows(conn: psycopg.Connection, expected: int) -> int | None:
    """Return the row count when ``products`` holds ``expected`` rows, each with an embedding.

    Returns None when the table or its ``embedding`` column is missing, the count differs, or a
    row has no embedding.
    """
    if not has_column(conn, "embedding"):
        return None
    rows, unembedded = conn.execute(
        "SELECT count(*), count(*) FILTER (WHERE embedding IS NULL) FROM products"
    ).fetchone()
    return rows if rows == expected and unembedded == 0 else None


def has_column(conn: psycopg.Connection, name: str) -> bool:
    """Return True when the ``products`` table has the column ``name``."""
    return conn.execute(
        "SELECT EXISTS (SELECT 1 FROM pg_attribute WHERE attrelid = to_regclass('products') "
        "AND attname = %s AND NOT attisdropped)",
        (name,),
    ).fetchone()[0]


def keep_loaded(conn: psycopg.Connection, rows: int) -> str:
    """Add the full-text column if it is missing, and return what the script did."""
    message = ALREADY_LOADED.format(rows=rows)
    if has_column(conn, "search_vector"):
        return message
    add_search_column(conn)
    return f"{message} {SEARCH_COLUMN_ADDED}"


def main() -> None:
    """Check the Region and the database, then load the catalog unless it is already there."""
    try:
        region()
    except RuntimeError as error:
        print(error)
        sys.exit(1)
    conn, problem = checked_connect()
    if problem:
        print(f"{problem['error']}. {problem['fix']}")
        sys.exit(1)
    started = time.perf_counter()
    with conn:
        catalog = read_catalog()
        rows = complete_rows(conn, len(catalog))
        if rows is not None:
            print(keep_loaded(conn, rows))
            return
        embeddings = embed_all(catalog["text"].tolist())
        loaded = load_products(conn, catalog, embeddings)
        add_search_column(conn)
    seconds = time.perf_counter() - started
    print(
        f"Loaded {loaded.rows:,} rows into products in {seconds:.0f} s: {loaded.new:,} new, "
        f"{loaded.rows - loaded.new:,} updated. products now holds {loaded.total:,} rows."
    )
    print(INDEXES_NOT_BUILT)


if __name__ == "__main__":
    main()
