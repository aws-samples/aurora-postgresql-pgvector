"""Tests for the lab 4 seed: synthetic orders over lab 1's products, in the shop schema."""

import contextlib
import random
from datetime import timezone
from pathlib import Path

import pytest

from workshop_common import lake
from workshop_common.db import connect

LAB = "04-mcp-data-agent"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB
BUCKET = "pgvector-lake-123456789012"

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


@pytest.fixture(autouse=True)
def lake_bucket(monkeypatch):
    monkeypatch.setenv("LAKE_BUCKET", BUCKET)


def run_seed(seed):
    """Run the local seed phase (the CLI's other phases need aurora_analytics) and return it."""
    with connect() as db:
        return seed.seed(db)


class Recorder:
    """A connection double for the attach phase, which needs the aurora_analytics extension."""

    def __init__(self, count: int = 0):
        self.statements: list[str] = []
        self.count = count

    def execute(self, query, params=None):
        text = query if isinstance(query, str) else query.as_string(None)
        self.statements.append(" ".join(text.split()))
        return self

    def fetchone(self):
        return (self.count,)

    def transaction(self):
        return contextlib.nullcontext()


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
    run_seed(seed)
    first = snapshot()
    run_seed(seed)

    assert snapshot() == first
    assert first["shop.customers"][0] == 2000
    assert 0 < first["shop.orders"][0] < 20000


def test_customers_carry_no_names_or_emails(seed, catalog_db):
    run_seed(seed)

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
    run_seed(seed)

    with connect() as db:
        low, high = db.execute(
            "SELECT min(ordered_at), max(ordered_at) FROM shop.orders"
        ).fetchone()
        early = db.execute(
            "SELECT count(*) FROM shop.orders o JOIN shop.customers c USING (customer_id) "
            "WHERE o.ordered_at < c.created_at"
        ).fetchone()[0]
        statuses = {r[0] for r in db.execute("SELECT DISTINCT status FROM shop.orders")}

    assert low.astimezone(timezone.utc).date().isoformat() >= "2026-01-01"
    assert high.astimezone(timezone.utc).date().isoformat() <= "2026-11-30"
    assert early == 0
    assert statuses == {"delivered", "shipped", "cancelled", "returned"}


def test_item_prices_come_from_products_and_unpriced_products_are_skipped(seed, catalog_db):
    run_seed(seed)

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
    run_seed(seed)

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


def test_the_report_says_the_data_is_synthetic_and_shows_both_counts(seed, capsys):
    counts = {"customers": 2000, "orders": 9000, "order_items": 22000}

    seed.report(counts, 11000, 27000, None)

    printed = capsys.readouterr().out
    assert "synthetic" in printed.lower()
    assert "27,000" in printed and "Parquet" in printed and "Amazon S3" in printed
    assert "SELECT count(*) FROM lake.order_lines" in printed



def test_local_orders_start_at_the_cutoff_and_local_plus_lake_equal_the_totals(seed, catalog_db):
    counts, lake_lines = run_seed(seed)

    with connect() as db:
        low = db.execute("SELECT min(ordered_at) FROM shop.orders").fetchone()[0]
        products = db.execute(
            "SELECT id, price FROM products WHERE price IS NOT NULL ORDER BY id"
        ).fetchall()
    rng = random.Random(seed.SEED)
    orders, items = seed.generate_orders(rng, seed.generate_customers(rng), products)

    assert low >= lake.HISTORY_CUTOFF
    assert all(line[2] < lake.HISTORY_CUTOFF for line in lake_lines)
    assert counts["orders"] + len({line[0] for line in lake_lines}) == len(orders) == 20000
    assert counts["order_items"] + len(lake_lines) == len(items)
    assert counts["customers"] == 2000
    assert lake_lines and counts["orders"]


def test_without_aurora_analytics_the_cli_exits_1_and_leaves_shop_untouched(
    seed, catalog_db, capsys
):
    run_seed(seed)
    before = snapshot()

    with pytest.raises(SystemExit) as stop:
        seed.main()

    assert stop.value.code == 1
    printed = capsys.readouterr().out
    assert "aurora_analytics" in printed
    assert "18.6" in printed and "aurora_analytics.enabled = true" in printed
    assert "AuroraAnalytics" in printed
    assert snapshot() == before


def test_a_missing_lake_bucket_exits_1_naming_the_variable(seed, catalog_db, monkeypatch, capsys):
    run_seed(seed)
    before = snapshot()
    monkeypatch.delenv("LAKE_BUCKET")

    with pytest.raises(SystemExit) as stop:
        seed.main()

    assert stop.value.code == 1
    assert "LAKE_BUCKET" in capsys.readouterr().out
    assert snapshot() == before


def test_a_bad_bucket_name_exits_1_before_any_write(seed, catalog_db, monkeypatch, capsys):
    run_seed(seed)
    before = snapshot()
    monkeypatch.setenv("LAKE_BUCKET", "x'; DROP SCHEMA shop; --")

    with pytest.raises(SystemExit) as stop:
        seed.main()

    assert stop.value.code == 1
    assert "not a valid bucket name" in capsys.readouterr().out
    assert snapshot() == before


def test_attaching_the_lake_creates_the_foreign_table_and_the_history_view_in_order(seed):
    recorder = Recorder()

    seed.attach_lake(recorder, BUCKET, "us-west-2")

    start = [
        "CREATE EXTENSION IF NOT EXISTS aurora_analytics",
        "DROP SCHEMA IF EXISTS lake CASCADE",
        "CREATE SCHEMA lake",
    ]
    assert recorder.statements[:3] == start
    assert recorder.statements[3].startswith("CREATE FOREIGN TABLE lake.order_lines (")
    assert f"location 's3://{BUCKET}/lake/order_lines/'" in recorder.statements[3]
    assert "region 'us-west-2'" in recorder.statements[3]
    assert "CREATE OR REPLACE VIEW analytics.order_lines_history" in recorder.statements[4]
    assert "FROM lake.order_lines" in recorder.statements[4]
    comment = recorder.statements[5]
    assert comment.startswith("COMMENT ON VIEW analytics.order_lines_history")
    assert "before 2026-01-01" in comment and "Parquet" in comment and "Amazon S3" in comment


def test_the_lake_row_count_reads_the_foreign_table(seed):
    recorder = Recorder(count=27000)

    assert seed.lake_row_count(recorder) == 27000
    assert recorder.statements == ["SELECT count(*) FROM lake.order_lines"]
