"""Load the AZFlights travel knowledge base into Aurora PostgreSQL.

Run from the repository root, after `source ~/.workshop/pg-env.sh`:

    uv run python 05-valkey-cache-memory/load_travel_knowledge_base.py --truncate

``travel_knowledge_base.csv`` has no header and three columns: ``id``, ``content`` and
``category``. Each ``content`` is one fact about one of 20 cities, and names its city. Each
sentence is embedded with Amazon Titan Text Embeddings V2 (1024 dimensions, normalized) and
stored in ``travel_knowledge_base``. Loading calls Amazon Bedrock once per sentence, so it takes
a minute or two.
"""

import argparse
import csv
from collections.abc import Callable
from pathlib import Path

import psycopg
from tqdm import tqdm

from workshop_common.bedrock import embed
from workshop_common.db import connect

DEFAULT_CSV = Path(__file__).resolve().parent / "travel_knowledge_base.csv"
COLUMNS = 3

Row = tuple[int, str, str]


def read_rows(csv_path: Path) -> list[Row]:
    """Return ``(id, content, category)`` for each row of the UTF-8 CSV.

    The CSV holds no vectors: ``load_rows`` embeds the content, so the stored vectors always
    come from the model in ``pins.py``.

    Raises:
        ValueError: If a row does not have three columns.
    """
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        rows = []
        for number, row in enumerate(csv.reader(csv_file), start=1):
            if len(row) != COLUMNS:
                raise ValueError(
                    f"{csv_path.name} line {number}: expected {COLUMNS} columns, found {len(row)}"
                )
            rows.append((int(row[0]), row[1], row[2]))
    return rows


def ensure_table(conn: psycopg.Connection) -> None:
    """Create the extension, the table and its HNSW index when they are missing."""
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS travel_knowledge_base (
            id integer PRIMARY KEY,
            content text NOT NULL,
            embedding vector(1024) NOT NULL,
            category text
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS travel_kb_embedding_hnsw_idx
        ON travel_knowledge_base USING hnsw (embedding vector_cosine_ops)
        """
    )


def load_rows(
    conn: psycopg.Connection,
    rows: list[Row],
    *,
    embedder: Callable[[str], list[float]] = embed,
    truncate: bool = False,
) -> int:
    """Embed ``rows``, then upsert them in one transaction, and return how many were stored.

    Every sentence is embedded before the first row is written, and the optional truncate and
    all inserts commit together, so a Bedrock throttle or a database error leaves the old rows.

    Args:
        conn: An autocommit connection.
        rows: ``(id, content, category)`` tuples from ``read_rows``.
        embedder: Turns a sentence into a 1024-dimension vector.
        truncate: Delete the existing rows first.
    """
    ensure_table(conn)
    embedded = [
        (row_id, content, embedder(content), category)
        for row_id, content, category in tqdm(rows, desc="Embedding", unit="row")
    ]
    with conn.transaction():
        if truncate:
            conn.execute("TRUNCATE TABLE travel_knowledge_base")
        with conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO travel_knowledge_base (id, content, embedding, category)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET
                    content = EXCLUDED.content,
                    embedding = EXCLUDED.embedding,
                    category = EXCLUDED.category
                """,
                embedded,
            )
    return len(rows)


def main() -> None:
    """Load the CSV into Aurora and print how many rows were stored."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="the travel CSV")
    parser.add_argument("--truncate", action="store_true", help="delete existing rows first")
    arguments = parser.parse_args()
    with connect() as conn:
        count = load_rows(conn, read_rows(arguments.csv), truncate=arguments.truncate)
    print(f"Stored {count} travel sentences in travel_knowledge_base.")


if __name__ == "__main__":
    main()
