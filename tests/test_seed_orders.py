"""Tests for the lab 4 seed: synthetic orders over lab 1's products, in the shop schema."""

from datetime import timezone
from pathlib import Path

import pytest

from workshop_common.db import connect

LAB = "04-mcp-data-agent"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB

CHECKSUM_SQL = """
    SELECT md5(string_agg(row_text, '|' ORDER BY row_text)) FROM (
        SELECT {columns}::text AS row_text FROM {table}
    ) AS rows
"""
TABLES = {
    "shop.customers": "customer_id, segment, region, created_at",
    "shop.orders": "order_id, customer_id, ordered_at, status",
    "shop.order_items": "order_id, product_id, quantity, unit_price",
}


@pytest.fixture
def seed(load_lab_module, monkeypatch):
    monkeypatch.syspath_prepend(str(LAB_DIR))
    return load_lab_module(LAB, "seed_orders")


def snapshot() -> dict[str, tuple[int, str]]:
    """Return ``(row count, md5 of every row)`` for each shop table."""
    found = {}
    with connect() as db:
        for table, columns in TABLES.items():
            count = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            digest = db.execute(
                CHECKSUM_SQL.format(columns=f"({columns})", table=table)
            ).fetchone()[0]
            found[table] = (count, digest)
    return found


def test_the_same_seed_gives_identical_rows_twice(seed, catalog_db):
    seed.main()
    first = snapshot()
    seed.main()

    assert snapshot() == first
    assert first["shop.customers"][0] == 2000
    assert first["shop.orders"][0] == 20000
    assert first["shop.order_items"][0] > 20000


def test_customers_carry_no_names_or_emails(seed, catalog_db):
    seed.main()

    with connect() as db:
        columns = [
            row[0]
            for row in db.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'shop' AND table_name = 'customers' ORDER BY ordinal_position"
            )
        ]

    assert columns == ["customer_id", "segment", "region", "created_at"]


def test_orders_fall_in_the_stated_window_and_follow_the_customer_signup(seed, catalog_db):
    seed.main()

    with connect() as db:
        low, high = db.execute(
            "SELECT min(ordered_at), max(ordered_at) FROM shop.orders"
        ).fetchone()
        early = db.execute(
            "SELECT count(*) FROM shop.orders o JOIN shop.customers c USING (customer_id) "
            "WHERE o.ordered_at < c.created_at"
        ).fetchone()[0]
        statuses = {r[0] for r in db.execute("SELECT DISTINCT status FROM shop.orders")}

    assert low.astimezone(timezone.utc).date().isoformat() >= "2025-01-01"
    assert high.astimezone(timezone.utc).date().isoformat() <= "2026-11-30"
    assert early == 0
    assert statuses == {"delivered", "shipped", "cancelled", "returned"}


def test_item_prices_come_from_products_and_unpriced_products_are_skipped(seed, catalog_db):
    seed.main()

    with connect() as db:
        mismatched = db.execute(
            "SELECT count(*) FROM shop.order_items i JOIN products p ON p.id = i.product_id "
            "WHERE i.unit_price <> p.price"
        ).fetchone()[0]
        unpriced = db.execute(
            "SELECT count(*) FROM shop.order_items WHERE product_id = 'P005'"
        ).fetchone()[0]
        foreign_keys = db.execute(
            "SELECT count(*) FROM pg_constraint WHERE contype = 'f' "
            "AND conrelid = 'shop.order_items'::regclass"
        ).fetchone()[0]

    assert mismatched == 0
    assert unpriced == 0
    assert foreign_keys == 2


def test_the_analytics_views_omit_the_embedding_and_the_search_vector(seed, catalog_db):
    seed.main()

    with connect() as db:
        views = {
            row[0]
            for row in db.execute(
                "SELECT table_name FROM information_schema.views WHERE table_schema = 'analytics'"
            )
        }
        product_columns = [
            row[0]
            for row in db.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'analytics' AND table_name = 'products'"
            )
        ]
        lines = db.execute(
            "SELECT category, sum(line_revenue) FROM analytics.order_lines "
            "WHERE status <> 'cancelled' AND ordered_at >= '2026-01-01' GROUP BY 1"
        ).fetchall()

    assert {"orders", "order_items", "customers", "products", "order_lines"} <= views
    assert "embedding" not in product_columns and "search_vector" not in product_columns
    assert "product_name" in product_columns
    assert len(lines) == 4


def test_without_the_products_table_it_prints_the_module_2_fix_and_exits_1(
    seed, conn, monkeypatch, capsys
):
    conn.execute("DROP DATABASE IF EXISTS mcp_lab_empty WITH (FORCE)")
    conn.execute("CREATE DATABASE mcp_lab_empty")
    monkeypatch.setenv("PGDATABASE", "mcp_lab_empty")
    try:
        with pytest.raises(SystemExit) as stop:
            seed.main()
    finally:
        conn.execute("DROP DATABASE IF EXISTS mcp_lab_empty WITH (FORCE)")

    assert stop.value.code == 1
    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert "products" in output and "module 2" in output


def test_the_output_says_the_data_is_synthetic(seed, catalog_db, capsys):
    seed.main()

    assert "synthetic" in capsys.readouterr().out.lower()

