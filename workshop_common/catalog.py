"""Lab 1's product catalog: read it, embed it with Titan Text Embeddings V2, load ``products``.

The Lab 1 notebook and ``01-pgvector-fundamentals/load_products.py`` both call these functions,
so ``products`` holds the same rows whichever one a participant runs.
"""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import psycopg
from botocore.exceptions import ClientError
from pgvector.psycopg import register_vector
from tqdm import tqdm

from workshop_common.bedrock import embed
from workshop_common.tools.products import ProductsState, products_state

CATALOG_CSV = (
    Path(__file__).resolve().parent.parent / "01-pgvector-fundamentals" / "data" / "amazon.csv"
)
MAX_WORKERS = 16
MAX_TEXT_CHARS = 8000
RETRY_ATTEMPTS = 6
THROTTLE_CODES = {"ThrottlingException", "ServiceUnavailableException", "ModelTimeoutException"}
PRICE = re.compile(r"\$([\d,]+(?:\.\d+)?)")

TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS products (
        id             text PRIMARY KEY,
        product_name   text NOT NULL,
        category       text NOT NULL,
        category_path  text,
        price          numeric(10, 2),
        description    text,
        specification  text,
        image_url      text,
        product_url    text,
        embedding      vector(1024) NOT NULL
    )
"""
COLUMNS = (
    "id", "product_name", "category", "category_path", "price", "description",
    "specification", "image_url", "product_url", "embedding",
)
COPY_TYPES = ("text", "text", "text", "text", "numeric", "text", "text", "text", "text", "vector")
SEARCH_COLUMN_SQL = """
    ALTER TABLE products ADD COLUMN IF NOT EXISTS search_vector tsvector GENERATED ALWAYS AS (
        to_tsvector('english',
                    coalesce(product_name, '') || ' ' || coalesce(description, '') || ' '
                    || coalesce(specification, ''))
    ) STORED
"""
NOT_LAB_1_TABLE = (
    "products exists but has no embedding column, so it is not the table Lab 1 builds. The "
    "load stopped before it changed anything. Rename or drop that table, then load the catalog "
    "again."
)
EMBEDDINGS_MISMATCH = (
    "The catalog has {rows:,} rows but there are {vectors:,} embeddings, so the load stopped "
    "before it changed anything. Embed the catalog again, then load it."
)
SEARCH_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS products_search_vector_gin ON products USING gin (search_vector)"
)


class Loaded(NamedTuple):
    """What one load did: catalog rows written, how many were new, and the table's row count."""

    rows: int
    new: int
    total: int


def first_price(text: object) -> Decimal | None:
    """Return the first dollar amount in ``text``, such as ``$1,299.99``, or None."""
    match = PRICE.search(text) if isinstance(text, str) else None
    return Decimal(match.group(1).replace(",", "")) if match else None


def read_catalog(path: Path = CATALOG_CSV) -> pd.DataFrame:
    """Read the catalog CSV into one row per product, with the ``text`` that gets embedded.

    A product's top-level ``category`` is the first part of its category path, or
    ``Uncategorized``. Its ``text`` is ``name. description specification``, cut to
    ``MAX_TEXT_CHARS``.
    """
    raw = pd.read_csv(path)
    catalog = pd.DataFrame(
        {
            "id": raw["Uniq Id"],
            "product_name": raw["Product Name"].fillna("").str.strip(),
            "category_path": raw["Category"].fillna(""),
            "description": raw["About Product"].fillna(""),
            "specification": raw["Product Specification"].fillna(""),
            "price": raw["Selling Price"].map(first_price),
            "image_url": raw["Image"].fillna(""),
            "product_url": raw["Product Url"].fillna(""),
        }
    )
    top_level = catalog["category_path"].str.split(" | ", regex=False).str[0].str.strip()
    catalog["category"] = top_level.replace("", "Uncategorized")
    catalog["text"] = (
        catalog["product_name"] + ". " + catalog["description"] + " " + catalog["specification"]
    ).str.strip().str.slice(0, MAX_TEXT_CHARS)
    if not catalog["id"].is_unique or (catalog["text"].str.len() <= 1).any():
        raise ValueError(f"{path} repeats a product id or has a product with no text")
    return catalog


def embed_with_retry(text: str) -> list[float]:
    """Embed ``text``, retrying a throttled request with exponential backoff.

    Raises:
        ClientError: If Bedrock refuses the request for another reason, or still throttles it
            after ``RETRY_ATTEMPTS`` attempts.
    """
    for attempt in range(RETRY_ATTEMPTS):
        try:
            return embed(text)
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code")
            if code not in THROTTLE_CODES or attempt == RETRY_ATTEMPTS - 1:
                raise
            time.sleep(min(30.0, 0.5 * 2**attempt))
    raise AssertionError("unreachable")


def embed_all(texts: list[str]) -> np.ndarray:
    """Embed ``texts`` with ``MAX_WORKERS`` requests at a time; one float32 row per text."""
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        # Bound outstanding requests so a rejected call does not queue the entire catalog.
        pending = pool.map(embed_with_retry, texts, buffersize=2 * MAX_WORKERS)
        vectors = list(tqdm(pending, total=len(texts), desc="Embedding"))
    return np.asarray(vectors, dtype=np.float32)


class NotLab1TableError(RuntimeError):
    """``products`` exists but has no embedding column, so it is not the table Lab 1 builds."""


def require_lab_1_table(state: ProductsState) -> None:
    """Raise ``NotLab1TableError`` when ``products`` exists but Lab 1 did not build it.

    A load into that table cannot work, so the load stops before it changes anything.
    """
    if state.not_lab_1_table:
        raise NotLab1TableError(NOT_LAB_1_TABLE)


def _stage_rows(conn: psycopg.Connection, catalog: pd.DataFrame, embeddings: np.ndarray) -> None:
    """Copy the catalog into the temporary table ``products_load`` with binary ``COPY``."""
    conn.execute("CREATE TEMP TABLE products_load (LIKE products) ON COMMIT DROP")
    with conn.cursor() as cursor:
        with cursor.copy(
            f"COPY products_load ({', '.join(COLUMNS)}) FROM STDIN WITH (FORMAT BINARY)"
        ) as copy:
            copy.set_types(list(COPY_TYPES))
            for row, vector in zip(catalog.itertuples(index=False), embeddings):
                price = None if pd.isna(row.price) else row.price
                copy.write_row((
                    row.id, row.product_name, row.category, row.category_path, price,
                    row.description, row.specification, row.image_url, row.product_url,
                    vector,
                ))


def load_products(
    conn: psycopg.Connection, catalog: pd.DataFrame, embeddings: np.ndarray
) -> Loaded:
    """Create ``products`` if needed and upsert one row per catalog product, all or nothing.

    The table is kept, not dropped, because Lab 4's views and foreign key depend on it. The
    notebook's later sections add two HNSW indexes and the full-text column, so a load drops them
    and every load starts the same way. Everything runs in one transaction: the rows go through
    binary ``COPY`` into a staging table, then the drops, the upsert, ``ANALYZE`` and the final
    count. A failure at any point rolls all of it back, so the table keeps its rows, its HNSW and
    GIN indexes and its full-text column. After a successful load, ``add_search_column`` restores
    the column, and Lab 1, tasks 2 and 3 build the indexes again. The drops lock ``products`` until
    the transaction ends, so other sessions wait for the load to finish.

    Args:
        conn: An autocommit connection to the workshop database.
        catalog: The rows from ``read_catalog``.
        embeddings: One vector per catalog row, in the same order.

    Raises:
        NotLab1TableError: If ``products`` exists without an embedding column. Nothing is
            changed.
        ValueError: If there is not one embedding per catalog row. Nothing is changed.
    """
    if len(embeddings) != len(catalog):
        raise ValueError(EMBEDDINGS_MISMATCH.format(rows=len(catalog), vectors=len(embeddings)))
    require_lab_1_table(products_state(conn))
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    column_list = ", ".join(COLUMNS)
    assignments = ", ".join(f"{name} = EXCLUDED.{name}" for name in COLUMNS[1:])
    with conn.transaction():
        conn.execute(TABLE_SQL)
        _stage_rows(conn, catalog, embeddings)
        conn.execute("DROP INDEX IF EXISTS products_embedding_hnsw, products_embedding_halfvec")
        conn.execute("DROP INDEX IF EXISTS products_search_vector_gin")
        conn.execute("ALTER TABLE products DROP COLUMN IF EXISTS search_vector")
        rows_before = conn.execute("SELECT count(*) FROM products").fetchone()[0]
        conn.execute(
            f"""
            INSERT INTO products ({column_list})
            SELECT {column_list} FROM products_load
            ON CONFLICT (id) DO UPDATE SET {assignments}
            """
        )
        conn.execute("ANALYZE products")
        total = conn.execute("SELECT count(*) FROM products").fetchone()[0]
    return Loaded(rows=len(catalog), new=total - rows_before, total=total)


def add_search_column(conn: psycopg.Connection) -> None:
    """Add the generated full-text column and its GIN index, unless they already exist.

    ``search_products`` ranks by this column as well as by ``embedding``.
    """
    conn.execute(SEARCH_COLUMN_SQL)
    conn.execute(SEARCH_INDEX_SQL)
    conn.execute("ANALYZE products")
