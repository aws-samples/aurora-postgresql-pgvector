"""Seed the synthetic ``shop`` schema and the ``analytics`` views the lab 4 agent reads.

Run from the repository root, in a terminal where you ran `source ~/.workshop/pg-env.sh`:

    uv run python 04-mcp-data-agent/seed_orders.py

The orders are synthetic: a seeded random generator makes about 2,000 customers and 20,000
orders for 2025-01-01 through 2026-11-30, priced from lab 1's ``products`` table. The same seed
gives the same rows every time.

Orders before 2026-01-01 are history: they go to Amazon S3 as Parquet files (one per quarter of
2025, in the bucket named by ``LAKE_BUCKET``), and Aurora reads them in place through the
``aurora_analytics`` extension as ``analytics.order_lines_history``. Orders from 2026-01-01 stay
in ``shop``. Running the script again drops and recreates ``shop`` and the ``lake`` schema and,
when the ``mcp_reader`` role exists, grants it the views again. Before it writes anything it
checks its prerequisites and exits 1 with the fix for each one that is missing.

The ``analytics`` views are the only tables the read-only agent can see. They leave out the
``embedding`` and ``search_vector`` columns of ``products``.
"""

import os
import random
import sys
from datetime import datetime, timedelta, timezone
from typing import Any

import boto3
import psycopg
from setup_reader import ROLE, grant_view_access, reader_views

from workshop_common import lake
from workshop_common.bedrock import REGION
from workshop_common.db import connect, table_exists

SEED = 20261210
CUSTOMERS = 2000
ORDERS = 20000
WINDOW_START = datetime(2025, 1, 1, tzinfo=timezone.utc)
WINDOW_END = datetime(2026, 12, 1, tzinfo=timezone.utc) - timedelta(seconds=1)
SIGNUP_START = datetime(2024, 1, 1, tzinfo=timezone.utc)
SEGMENTS = ("consumer", "small_business", "enterprise")
SEGMENT_WEIGHTS = (70, 22, 8)
REGIONS = ("north_america", "europe", "asia_pacific", "latin_america")
REGION_WEIGHTS = (40, 30, 20, 10)
STATUSES = ("delivered", "shipped", "cancelled", "returned")
STATUS_WEIGHTS = (80, 6, 8, 6)
QUANTITIES = (1, 2, 3, 4, 5)
QUANTITY_WEIGHTS = (60, 25, 8, 5, 2)
MAX_ITEMS_PER_ORDER = 4
MISSING_BUCKET_FIX = (
    "LAKE_BUCKET is not set. It names the workshop's lake bucket and `workshop-refresh-env` "
    "writes it to ~/.workshop/pg-env.sh: run `source ~/.workshop/pg-env.sh` in this terminal, "
    "then run this script again."
)
ANALYTICS_FIX = (
    "The lake needs Aurora PostgreSQL 18.6 or later with `aurora_analytics.enabled = true` in "
    "the cluster parameter group and the `AuroraAnalytics` role on the cluster. The workshop "
    "stack sets both: point PGHOST at the workshop cluster and run this script again."
)
MISSING_PRODUCTS_FIX = (
    "The products table does not exist. Finish module 2 first: run the pgvector fundamentals "
    "notebook (01-pgvector-fundamentals), which creates and fills products. Then run this "
    "script again."
)

SCHEMA_SQL = """
    DROP SCHEMA IF EXISTS shop CASCADE;
    CREATE SCHEMA shop;
    CREATE TABLE shop.customers (
        customer_id int PRIMARY KEY,
        segment     text NOT NULL,
        region      text NOT NULL,
        created_at  timestamptz NOT NULL
    );
    CREATE TABLE shop.orders (
        order_id    int PRIMARY KEY,
        customer_id int NOT NULL REFERENCES shop.customers (customer_id),
        ordered_at  timestamptz NOT NULL,
        status      text NOT NULL
    );
    CREATE TABLE shop.order_items (
        order_id    int NOT NULL REFERENCES shop.orders (order_id),
        product_id  text NOT NULL REFERENCES public.products (id),
        quantity    int NOT NULL CHECK (quantity > 0),
        unit_price  numeric(10, 2) NOT NULL
    );
"""

INDEX_SQL = """
    CREATE INDEX order_items_order_id ON shop.order_items (order_id);
    CREATE INDEX orders_ordered_at ON shop.orders (ordered_at);
"""

ANALYTICS_SQL = """
    CREATE SCHEMA IF NOT EXISTS analytics;
    CREATE OR REPLACE VIEW analytics.customers AS
        SELECT customer_id, segment, region, created_at FROM shop.customers;
    CREATE OR REPLACE VIEW analytics.orders AS
        SELECT order_id, customer_id, ordered_at, status FROM shop.orders;
    CREATE OR REPLACE VIEW analytics.order_items AS
        SELECT order_id, product_id, quantity, unit_price FROM shop.order_items;
    CREATE OR REPLACE VIEW analytics.products AS
        SELECT id, product_name, category, category_path, price, description, specification,
               image_url, product_url
        FROM public.products;
    CREATE OR REPLACE VIEW analytics.order_lines AS
        SELECT o.order_id, o.ordered_at, o.status, o.customer_id, i.product_id,
               p.product_name, p.category, i.quantity, i.unit_price,
               i.quantity * i.unit_price AS line_revenue
        FROM shop.order_items i
        JOIN shop.orders o ON o.order_id = i.order_id
        JOIN public.products p ON p.id = i.product_id;
"""
HISTORY_VIEW_SQL = """
    CREATE OR REPLACE VIEW analytics.order_lines_history AS
        SELECT order_id, customer_id, ordered_at, status, product_id, quantity, unit_price,
               quantity * unit_price AS line_revenue
        FROM lake.order_lines
"""
HISTORY_COMMENT_SQL = """
    COMMENT ON VIEW analytics.order_lines_history IS
        'Order lines before 2026-01-01, read from Parquet in Amazon S3 through aurora_analytics '
        '(synthetic 2025 history). One row per ordered product, with line_revenue = quantity * '
        'unit_price. Orders from 2026-01-01 are in analytics.orders and analytics.order_items.'
"""
COMMENTS_SQL = """
    COMMENT ON VIEW analytics.order_lines IS
        'One row per ordered product: the order, the product and its category, and '
        'line_revenue = quantity * unit_price. Filter on status to leave out cancelled orders.';
    COMMENT ON COLUMN analytics.orders.status IS
        'delivered, shipped, cancelled or returned';
"""


def _random_time(rng: random.Random, start: datetime, end: datetime) -> datetime:
    return start + timedelta(seconds=rng.randrange(int((end - start).total_seconds()) + 1))


def generate_customers(rng: random.Random) -> list[tuple[Any, ...]]:
    """Return ``(customer_id, segment, region, created_at)`` rows."""
    signup_end = WINDOW_END - timedelta(days=30)
    return [
        (
            number,
            rng.choices(SEGMENTS, SEGMENT_WEIGHTS)[0],
            rng.choices(REGIONS, REGION_WEIGHTS)[0],
            _random_time(rng, SIGNUP_START, signup_end),
        )
        for number in range(1, CUSTOMERS + 1)
    ]


def generate_orders(
    rng: random.Random, customers: list[tuple[Any, ...]], products: list[tuple[str, Any]]
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    """Return the order rows and the order item rows.

    An order is placed no earlier than its customer signed up or than the start of the window.
    Each item takes its ``unit_price`` from the product's price in ``products``.
    """
    orders: list[tuple[Any, ...]] = []
    items: list[tuple[Any, ...]] = []
    for order_id in range(1, ORDERS + 1):
        customer_id, _, _, created_at = customers[rng.randrange(len(customers))]
        placed = _random_time(rng, max(created_at, WINDOW_START), WINDOW_END)
        orders.append((order_id, customer_id, placed, rng.choices(STATUSES, STATUS_WEIGHTS)[0]))
        for product_id, price in rng.sample(products, rng.randint(1, MAX_ITEMS_PER_ORDER)):
            quantity = rng.choices(QUANTITIES, QUANTITY_WEIGHTS)[0]
            items.append((order_id, product_id, quantity, price))
    return orders, items


def _copy(conn: psycopg.Connection, table: str, columns: str, rows: list[tuple[Any, ...]]) -> None:
    with conn.cursor() as cursor, cursor.copy(f"COPY {table} ({columns}) FROM STDIN") as copy:
        for row in rows:
            copy.write_row(row)


def seed(conn: psycopg.Connection) -> tuple[dict[str, int], list[tuple[Any, ...]]]:
    """Drop and recreate ``shop`` with the orders from the cutoff on, plus the ``analytics`` views.

    Returns the local row counts and the order lines before the cutoff, which belong in the lake.
    """
    products = conn.execute(
        "SELECT id, price FROM products WHERE price IS NOT NULL ORDER BY id"
    ).fetchall()
    if not products:
        raise SystemExit("products has no row with a price, so there is nothing to order.")
    rng = random.Random(SEED)
    customers = generate_customers(rng)
    split = lake.split_history(*generate_orders(rng, customers, products))
    with conn.transaction():
        conn.execute(SCHEMA_SQL)
        _copy(conn, "shop.customers", "customer_id, segment, region, created_at", customers)
        _copy(conn, "shop.orders", "order_id, customer_id, ordered_at, status", split.orders)
        _copy(conn, "shop.order_items", "order_id, product_id, quantity, unit_price", split.items)
        conn.execute(INDEX_SQL)
        conn.execute(ANALYTICS_SQL)
        conn.execute(COMMENTS_SQL)
    conn.execute("ANALYZE shop.customers")
    conn.execute("ANALYZE shop.orders")
    conn.execute("ANALYZE shop.order_items")
    counts = {
        "customers": len(customers),
        "orders": len(split.orders),
        "order_items": len(split.items),
    }
    return counts, split.lake_lines


def create_history_view(conn: psycopg.Connection) -> None:
    """Create ``analytics.order_lines_history`` over ``lake.order_lines`` and comment it."""
    conn.execute(HISTORY_VIEW_SQL)
    conn.execute(HISTORY_COMMENT_SQL)


def attach_lake(conn: psycopg.Connection, bucket: str, region: str) -> None:
    """Make the uploaded Parquet files readable: extension, ``lake`` schema, foreign table, view.

    Run as the master user. ``lake`` is dropped and recreated, which also drops the history view
    and its grants; ``regrant_reader`` gives them back.
    """
    statement = lake.foreign_table_sql(bucket, region)
    with conn.transaction():
        conn.execute("CREATE EXTENSION IF NOT EXISTS aurora_analytics")
        conn.execute("DROP SCHEMA IF EXISTS lake CASCADE")
        conn.execute("CREATE SCHEMA lake")
        conn.execute(statement)
        create_history_view(conn)


def lake_row_count(conn: psycopg.Connection) -> int:
    """Return ``count(*)`` of the foreign table: proof that Aurora reads the files in Amazon S3."""
    return conn.execute("SELECT count(*) FROM lake.order_lines").fetchone()[0]


def lake_count_problem(expected: int, found: int) -> str | None:
    """Return a message when Aurora reads a different number of lake lines than were written."""
    if expected == found:
        return None
    return (
        f"The lake holds the wrong number of order lines: expected {expected:,}, read {found:,}. "
        f"Stale objects under s3://<LAKE_BUCKET>/{lake.LAKE_PREFIX} from an earlier run, or a "
        "partial read, are the likely causes. Empty that prefix and run this script again."
    )


def check_prerequisites(conn: psycopg.Connection, bucket: str) -> list[str]:
    """Return what is missing, each with its fix, without writing anything."""
    problems = []
    if not table_exists(conn, "public.products"):
        problems.append(MISSING_PRODUCTS_FIX)
    if not bucket:
        problems.append(MISSING_BUCKET_FIX)
    else:
        try:
            lake.validate_bucket_name(bucket)
        except ValueError as error:
            problems.append(f"LAKE_BUCKET: {error}")
    available = conn.execute(
        "SELECT 1 FROM pg_available_extensions WHERE name = 'aurora_analytics'"
    ).fetchone()
    enabled = conn.execute("SELECT current_setting('aurora_analytics.enabled', true)").fetchone()
    if not available:
        problems.append(f"The aurora_analytics extension is not available here. {ANALYTICS_FIX}")
    elif enabled[0] != "on":
        problems.append(f"aurora_analytics.enabled is not on. {ANALYTICS_FIX}")
    return problems


def regrant_reader(conn: psycopg.Connection) -> list[str] | None:
    """Give an existing ``mcp_reader`` its view grants back; return None when it does not exist.

    Recreating ``shop`` drops the ``analytics`` views and with them the role's grants. Only
    ``USAGE`` on ``analytics`` and ``SELECT`` on its views are granted; the password and the
    role's other settings are left to ``setup_reader.py``.
    """
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (ROLE,)).fetchone()
    if not exists:
        return None
    with conn.transaction():
        return grant_view_access(conn, reader_views(conn))


def report(
    counts: dict[str, int], lake_orders: int, lake_lines: int, grants: list[str] | None
) -> None:
    """Print the counts, which source holds what, and the state of the reader's grants."""
    print("Seeded synthetic data (not real customers or orders), random seed", SEED)
    for name, count in counts.items():
        print(f"  shop.{name}: {count:,} rows (orders from 2026-01-01)")
    print(f"  lake.order_lines: {lake_lines:,} rows from {lake_orders:,} orders before 2026-01-01")
    print("    Parquet files in Amazon S3, read in place by aurora_analytics")
    print("    proof: SELECT count(*) FROM lake.order_lines ->", f"{lake_lines:,}")
    print("  analytics views: customers, orders, order_items, products, order_lines,")
    print("    order_lines_history")
    if grants is None:
        print(f"The role {ROLE} does not exist yet: setup_reader.py is the next step.")
    else:
        print(f"The role {ROLE} exists; granting it the new views again (no password change):")
        for statement in grants:
            print(f"  {statement}")


def main(s3_client=None) -> None:
    """Check, seed, upload the history, attach the lake and print the counts; or exit 1.

    Args:
        s3_client: An S3 client; built for the lab's Region when omitted.
    """
    try:
        conn = connect()
    except (RuntimeError, psycopg.OperationalError) as error:
        print(f"Could not connect to the database: {error}")
        sys.exit(1)
    bucket = os.environ.get("LAKE_BUCKET", "")
    with conn:
        problems = check_prerequisites(conn, bucket)
        if problems:
            print("Nothing was changed. Fix this first:")
            for problem in problems:
                print(f"- {problem}")
            sys.exit(1)
        counts, lake_lines = seed(conn)
        files = lake.parquet_files(lake_lines)
        client = s3_client or boto3.client("s3", region_name=REGION)
        failure = lake.upload_history(client, bucket, files)
        if failure:
            print(f"{failure}\nThe shop tables are seeded; run this script again after the fix.")
            sys.exit(1)
        attach_lake(conn, bucket, REGION)
        grants = regrant_reader(conn)
        total = lake_row_count(conn)
    mismatch = lake_count_problem(len(lake_lines), total)
    if mismatch:
        print(mismatch)
        sys.exit(1)
    report(counts, len({line[0] for line in lake_lines}), total, grants)


if __name__ == "__main__":
    main()
