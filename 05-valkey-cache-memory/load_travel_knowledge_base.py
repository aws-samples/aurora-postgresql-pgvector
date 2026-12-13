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
import re
import sys
from collections.abc import Callable
from pathlib import Path

import psycopg
from tqdm import tqdm

from workshop_common.bedrock import embed, stopping_on_bedrock_failure
from workshop_common.db import connect
from workshop_common.pins import EMBEDDING_MODEL
from workshop_common.redaction import redacted_error

DEFAULT_CSV = Path(__file__).resolve().parent / "travel_knowledge_base.csv"
COLUMNS = 3

Row = tuple[int, str, str]


def read_rows(csv_path: Path) -> list[Row]:
    """Return ``(id, content, category)`` for each row of the CSV.

    The file is UTF-8, with or without the byte order mark that Excel's "CSV UTF-8" format
    writes. The CSV holds no vectors: ``load_rows`` embeds the content, so the stored vectors
    always come from the model in ``pins.py``.

    Args:
        csv_path: A CSV file with no header row and three columns: a whole-number id, the
            sentence and its category.

    Raises:
        ValueError: ``<file name> line <n>: <what is wrong>`` when a row does not have three
            columns, its id is not a whole number (a header row, for example), or its content
            or category is empty.
    """
    with csv_path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.reader(csv_file)
        return [_parse_row(row, f"{csv_path.name} line {reader.line_num}") for row in reader]


def _parse_row(row: list[str], where: str) -> Row:
    """Return one CSV row as ``(id, content, category)``, or fail naming ``where`` it is."""
    if len(row) != COLUMNS:
        raise ValueError(f"{where}: expected {COLUMNS} columns, found {len(row)}")
    row_id, content, category = row
    if not re.fullmatch(r"[0-9]+", row_id):
        raise ValueError(
            f"{where}: the id {row_id!r} is not a whole number; the CSV has no header row"
        )
    if not content.strip():
        raise ValueError(f"{where}: the content is empty")
    if not category.strip():
        raise ValueError(f"{where}: the category is empty")
    return int(row_id), content, category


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
    if not rows:
        raise ValueError("The travel dataset is empty. Check the CSV before loading it.")
    if len({row_id for row_id, _, _ in rows}) != len(rows):
        raise ValueError("The travel dataset has duplicate IDs. Use a unique ID for each row.")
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
    """Load the CSV into Aurora and print how many rows were stored.

    Without the database settings, or when the database cannot be reached, it prints why and
    exits with status 1, with the host, its address and the user hidden (``redacted_error``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="the travel CSV")
    parser.add_argument("--truncate", action="store_true", help="delete existing rows first")
    arguments = parser.parse_args()
    try:
        conn = connect()
    except psycopg.OperationalError as error:
        print(f"Could not reach the database: {redacted_error(error)}", file=sys.stderr)
        raise SystemExit(1) from None
    except RuntimeError as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from None
    try:
        with conn, stopping_on_bedrock_failure(EMBEDDING_MODEL, "Existing travel rows were kept."):
            count = load_rows(conn, read_rows(arguments.csv), truncate=arguments.truncate)
    except (OSError, ValueError, csv.Error, psycopg.Error) as error:
        print(f"Could not load travel data: {redacted_error(error)}", file=sys.stderr)
        raise SystemExit(1) from None
    print(f"Stored {count} travel sentences in travel_knowledge_base.")


if __name__ == "__main__":
    main()
