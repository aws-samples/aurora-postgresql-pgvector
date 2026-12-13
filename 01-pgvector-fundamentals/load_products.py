"""Load Lab 1's product catalog into ``products`` without the notebook.

Run it from the repository root when you skipped Lab 1 and a later lab needs ``products``:

    uv run python 01-pgvector-fundamentals/load_products.py

When ``products`` already holds every catalog row with its embedding, as it does after the Lab 1
notebook, the script embeds nothing and drops nothing. It only adds the full-text column if that
is missing. Otherwise it embeds every product with Titan Text Embeddings V2 and loads the rows
through the same functions the Lab 1 notebook calls (``workshop_common/catalog.py``), then adds
the full-text column that the ``search_products`` tool reads. Embedding the 10,002 products takes
a few minutes. A load removes the two HNSW indexes that Lab 1, tasks 2 and 3 build, and says so.
The load is one transaction: when it fails, the script says so and ``products`` keeps its rows,
its indexes and its full-text column. A ``products`` table with no ``embedding`` column is not
Lab 1's, so the script stops before it embeds anything and changes nothing. When Amazon Bedrock
refuses an embedding call, the script stops with the fix before it changes ``products``.
"""

import sys
import time

import psycopg

from workshop_common.bedrock import region, stopping_on_bedrock_failure
from workshop_common.catalog import (
    NotLab1TableError,
    add_search_column,
    embed_all,
    load_products,
    read_catalog,
    require_lab_1_table,
)
from workshop_common.db import checked_connect
from workshop_common.pins import EMBEDDING_MODEL
from workshop_common.tools.products import ProductsState, embedding_problem, products_state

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
PRODUCTS_UNCHANGED = "The products table was not changed."
LOAD_FAILED = (
    "The load failed: {error}. " + PRODUCTS_UNCHANGED + " Fix the cause, then run this script "
    "again."
)


def keep_loaded(conn: psycopg.Connection, state: ProductsState) -> str:
    """Add the full-text column if it is missing, and return what the script did."""
    message = ALREADY_LOADED.format(rows=state.rows)
    if state.has_search_vector:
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
        state = products_state(conn)
        try:
            require_lab_1_table(state)
        except NotLab1TableError as error:
            print(error)
            sys.exit(1)
        catalog = read_catalog()
        if embedding_problem(state) is None and state.rows == len(catalog):
            print(keep_loaded(conn, state))
            return
        with stopping_on_bedrock_failure(EMBEDDING_MODEL, PRODUCTS_UNCHANGED):
            embeddings = embed_all(catalog["text"].tolist())
        try:
            loaded = load_products(conn, catalog, embeddings)
        except psycopg.Error as error:
            print(LOAD_FAILED.format(error=error.diag.message_primary or str(error).strip()))
            sys.exit(1)
        add_search_column(conn)
    seconds = time.perf_counter() - started
    print(
        f"Loaded {loaded.rows:,} rows into products in {seconds:.0f} s: {loaded.new:,} new, "
        f"{loaded.rows - loaded.new:,} updated. products now holds {loaded.total:,} rows."
    )
    print(INDEXES_NOT_BUILT)


if __name__ == "__main__":
    main()
