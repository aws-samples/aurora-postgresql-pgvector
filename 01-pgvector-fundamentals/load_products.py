"""Load Lab 1's product catalog into ``products`` without the notebook.

Run it from the repository root when you skipped Lab 1 and a later lab needs ``products``:

    uv run python 01-pgvector-fundamentals/load_products.py

It embeds every product with Titan Text Embeddings V2 and loads the rows through the same
functions the Lab 1 notebook calls (``workshop_common/catalog.py``), then adds the full-text
column that the ``search_products`` tool reads. Embedding the 10,002 products takes a few
minutes. Running it again replaces the rows with the same values.
"""

import sys
import time

from workshop_common.bedrock import region
from workshop_common.catalog import add_search_column, embed_all, load_products, read_catalog
from workshop_common.db import checked_connect


def main() -> None:
    """Check the Region and the database, then embed, load and index the catalog."""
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
        embeddings = embed_all(catalog["text"].tolist())
        loaded = load_products(conn, catalog, embeddings)
        add_search_column(conn)
    seconds = time.perf_counter() - started
    print(
        f"Loaded {loaded.rows:,} rows into products in {seconds:.0f} s: {loaded.new:,} new, "
        f"{loaded.rows - loaded.new:,} updated. products now holds {loaded.total:,} rows."
    )


if __name__ == "__main__":
    main()
