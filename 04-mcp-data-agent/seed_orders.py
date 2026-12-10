"""Seed the synthetic ``shop`` schema and the ``analytics`` views the lab 4 agent reads.

Run from the repository root, in a terminal where you ran `source ~/.workshop/pg-env.sh`:

    uv run python 04-mcp-data-agent/seed_orders.py

The orders are synthetic: a seeded random generator makes about 2,000 customers and 20,000
orders for 2025-01-01 through 2026-11-30, priced from lab 1's ``products`` table. The same seed
gives the same rows every time, and running the script again drops and recreates ``shop``
and, when the ``mcp_reader`` role exists, grants it the views again.

The ``analytics`` views are the only tables the read-only agent can see. They leave out the
``embedding`` and ``search_vector`` columns of ``products``.
"""

import random
import sys
from datetime import datetime, timedelta, timezone
from typing import Any

import psycopg
from setup_reader import ROLE, grant_view_access, reader_views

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


def seed(conn: psycopg.Connection) -> dict[str, int]:
    """Drop and recreate ``shop`` and the ``analytics`` views, and return the row counts."""
    products = conn.execute(
        "SELECT id, price FROM products WHERE price IS NOT NULL ORDER BY id"
    ).fetchall()
    if not products:
        raise SystemExit("products has no row with a price, so there is nothing to order.")
    rng = random.Random(SEED)
    customers = generate_customers(rng)
    orders, items = generate_orders(rng, customers, products)
    with conn.transaction():
        conn.execute(SCHEMA_SQL)
        _copy(conn, "shop.customers", "customer_id, segment, region, created_at", customers)
        _copy(conn, "shop.orders", "order_id, customer_id, ordered_at, status", orders)
        _copy(conn, "shop.order_items", "order_id, product_id, quantity, unit_price", items)
        conn.execute(INDEX_SQL)
        conn.execute(ANALYTICS_SQL)
        conn.execute(COMMENTS_SQL)
    conn.execute("ANALYZE shop.customers")
    conn.execute("ANALYZE shop.orders")
    conn.execute("ANALYZE shop.order_items")
    return {"customers": len(customers), "orders": len(orders), "order_items": len(items)}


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


def main() -> None:
    """Seed the database named by the PG* variables, or print the fix and exit 1."""
    try:
        conn = connect()
    except (RuntimeError, psycopg.OperationalError) as error:
        print(f"Could not connect to the database: {error}")
        sys.exit(1)
    with conn:
        if not table_exists(conn, "public.products"):
            print(MISSING_PRODUCTS_FIX)
            sys.exit(1)
        counts = seed(conn)
        grants = regrant_reader(conn)
    print("Seeded synthetic data (not real customers or orders), random seed", SEED)
    for name, count in counts.items():
        print(f"  shop.{name}: {count:,} rows")
    print("  analytics views: customers, orders, order_items, products, order_lines")
    if grants is None:
        print(f"The role {ROLE} does not exist yet: setup_reader.py is the next step.")
    else:
        print(f"The role {ROLE} exists; granting it the new views again (no password change):")
        for statement in grants:
            print(f"  {statement}")


if __name__ == "__main__":
    main()
