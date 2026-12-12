"""Tests for the lab 4 seed: synthetic orders over lab 1's products, in the shop schema."""

import contextlib
import random
from datetime import timezone
from pathlib import Path

import boto3
import psycopg
import pytest
from botocore.stub import ANY, Stubber
from conftest import LIBPQ_FAILURE, LIBPQ_FAILURE_SHOWN

from workshop_common import lake
from workshop_common.db import connect

LAB = "04-mcp-data-agent"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB
BUCKET = "pgvector-lake-123456789012"
CLUSTER_ARN = "arn:aws:rds:us-east-2:123456789012:cluster:apg-pgvector"
RESTART_WITH_PG_ENV = (
    "In the terminal that started this command or app, stop it, run "
    "`source ~/.workshop/pg-env.sh`, then start it again."
)
BUCKET_FIX = (
    f"{RESTART_WITH_PG_ENV} `workshop-refresh-env` writes LAKE_BUCKET, the name of the "
    "workshop's lake bucket, to that file."
)
CLUSTER_ARN_FIX = (
    "- DB_CLUSTER_ARN is not set to an Aurora cluster ARN, so the lake's Region is unknown. "
    "`workshop-refresh-env` writes it to ~/.workshop/pg-env.sh. In the terminal that started "
    "this command or app, stop it, run `workshop-refresh-env` and "
    "`source ~/.workshop/pg-env.sh`, then start it again."
)
ANALYTICS_FIX = (
    "The lake needs Aurora PostgreSQL 18.6 or later with `aurora_analytics.enabled = true` in "
    "the cluster parameter group and the `AuroraAnalytics` role on the cluster. The workshop "
    "stack sets both. On the workshop box, ~/.workshop/pg-env.sh points PGHOST at its cluster: "
    "in the terminal that started this command or app, stop it, run "
    "`source ~/.workshop/pg-env.sh`, then start it again. On a laptop, point PGHOST at the "
    "workshop cluster, then start it again the same way."
)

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
    """Set what ``pg-env.sh`` sets: the bucket, and a cluster in a Region other than AWS_REGION."""
    monkeypatch.setenv("LAKE_BUCKET", BUCKET)
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)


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

    assert set(lake.ANALYTICS_VIEWS) - {lake.LAKE_VIEW} <= views
    assert "embedding" not in product_columns and "search_vector" not in product_columns
    assert "product_name" in product_columns
    assert len(lines) == 4


def test_without_the_products_table_it_prints_the_lab_1_fix_and_exits_1(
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
    assert "products" in output and "Lab 1" in output
    assert "uv run python 01-pgvector-fundamentals/load_products.py" in output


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
            "SELECT id, price, category FROM products WHERE price IS NOT NULL ORDER BY id"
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
    assert f"- LAKE_BUCKET is not set. {BUCKET_FIX}" in capsys.readouterr().out.splitlines()
    assert snapshot() == before


def test_one_run_prints_every_settings_fix_in_the_restart_wording(
    seed, catalog_db, monkeypatch, capsys
):
    monkeypatch.delenv("DB_CLUSTER_ARN")
    monkeypatch.delenv("LAKE_BUCKET")

    with pytest.raises(SystemExit) as stop:
        seed.main()

    assert stop.value.code == 1
    assert capsys.readouterr().out.splitlines() == [
        "Nothing was changed. Fix this first:",
        CLUSTER_ARN_FIX,
        f"- LAKE_BUCKET is not set. {BUCKET_FIX}",
        f"- The aurora_analytics extension is not available here. {ANALYTICS_FIX}",
    ]


def test_no_region_exits_1_with_the_fix_before_connecting(seed, monkeypatch, tmp_path, capsys):
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setattr(seed, "connect", lambda: pytest.fail("connected without a Region"))

    with pytest.raises(SystemExit) as stop:
        seed.main()

    assert stop.value.code == 1
    assert capsys.readouterr().out.startswith("No AWS Region is set")


@pytest.mark.parametrize("value", [None, "", "us-east-2", "arn:aws:rds:us-east-2:1:db:x"])
def test_a_missing_or_malformed_cluster_arn_exits_1_before_any_write(
    seed, catalog_db, monkeypatch, capsys, value
):
    run_seed(seed)
    before = snapshot()
    if value is None:
        monkeypatch.delenv("DB_CLUSTER_ARN")
    else:
        monkeypatch.setenv("DB_CLUSTER_ARN", value)

    with pytest.raises(SystemExit) as stop:
        seed.main()

    assert stop.value.code == 1
    assert CLUSTER_ARN_FIX in capsys.readouterr().out.splitlines()
    assert snapshot() == before


def test_the_lake_reads_the_bucket_in_the_cluster_region_not_aws_region(
    seed, pipeline, monkeypatch
):
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    attached = []
    monkeypatch.setattr(
        seed, "attach_lake", lambda conn, bucket, lake_region: attached.append(lake_region)
    )
    client = s3_client()
    with Stubber(client) as stubber:
        stub_uploads(stubber)

        seed.main(s3_client=client)

    assert attached == ["us-east-2"]


def test_a_bad_bucket_name_exits_1_before_any_write(seed, catalog_db, monkeypatch, capsys):
    run_seed(seed)
    before = snapshot()
    monkeypatch.setenv("LAKE_BUCKET", "x'; DROP SCHEMA shop; --")

    with pytest.raises(SystemExit) as stop:
        seed.main()

    assert stop.value.code == 1
    printed = capsys.readouterr().out
    expected = "- LAKE_BUCKET: \"x'; DROP SCHEMA shop; --\" is not a valid bucket name (3 to 63"
    assert expected in printed
    assert (
        "Set LAKE_BUCKET to the LakeBucket output of the workshop stack. " + BUCKET_FIX
    ) in printed
    assert "LAKE_BUCKET is" not in printed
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


KEYS = [f"lake/order_lines/order_lines_2025q{n}.parquet" for n in (1, 2, 3, 4)]


def s3_client():
    return boto3.client(
        "s3", region_name="us-west-2", aws_access_key_id="test", aws_secret_access_key="test"
    )


@pytest.fixture
def pipeline(seed, catalog_db, monkeypatch):
    """Run ``main`` past the pre-flight with the aurora_analytics steps replaced by recorders.

    Returns ``(calls, lake_count)``: ``calls`` lists the phases in the order they ran, and
    ``lake_count`` is a one-item list holding what the stand-in count returns (None: the number
    of lines written).
    """
    calls: list[str] = []
    lake_count: list[int | None] = [None]
    written: list[int] = []

    def traced(name, real):
        def wrapper(*args, **kwargs):
            calls.append(name)
            return real(*args, **kwargs)

        return wrapper

    real_seed = seed.seed

    def seed_and_note(conn):
        counts, lines = real_seed(conn)
        written.append(len(lines))
        return counts, lines

    monkeypatch.setattr(seed, "check_prerequisites", lambda conn, bucket: ([], []))
    monkeypatch.setattr(seed, "seed", traced("seed", seed_and_note))
    monkeypatch.setattr(lake, "upload_history", traced("upload", lake.upload_history))
    monkeypatch.setattr(seed, "attach_lake", traced("attach", lambda *args: None))
    monkeypatch.setattr(seed, "regrant_reader", traced("regrant", seed.regrant_reader))
    monkeypatch.setattr(
        seed,
        "lake_row_count",
        traced("count", lambda conn: written[0] if lake_count[0] is None else lake_count[0]),
    )
    return calls, lake_count


def stub_uploads(stubber):
    for key in KEYS:
        stubber.add_response("put_object", {}, {"Bucket": BUCKET, "Key": key, "Body": ANY})


def test_main_seeds_uploads_attaches_regrants_and_counts_in_that_order(
    seed, pipeline, capsys
):
    calls, _ = pipeline
    client = s3_client()
    with Stubber(client) as stubber:
        stub_uploads(stubber)

        seed.main(s3_client=client)

        stubber.assert_no_pending_responses()

    assert calls == ["seed", "upload", "attach", "regrant", "count"]
    assert snapshot()["shop.orders"][0] > 0
    printed = capsys.readouterr().out
    assert "proof: SELECT count(*) FROM lake.order_lines" in printed


@pytest.mark.parametrize(("code", "status"), [("AccessDenied", 403), ("NoSuchBucket", 404)])
def test_main_stops_before_the_attach_with_one_fix_when_the_upload_fails(
    seed, pipeline, capsys, code, status
):
    calls, _ = pipeline
    client = s3_client()
    with Stubber(client) as stubber:
        stubber.add_client_error(
            "put_object",
            service_error_code=code,
            http_status_code=status,
            expected_params={"Bucket": BUCKET, "Key": KEYS[0], "Body": ANY},
        )

        with pytest.raises(SystemExit) as stop:
            seed.main(s3_client=client)

        stubber.assert_no_pending_responses()

    assert stop.value.code == 1
    assert capsys.readouterr().out.splitlines()[-2:] == [
        f"Could not write s3://{BUCKET}/{KEYS[0]}: {code}. Fix: {lake.UPLOAD_FIXES[code]}",
        "The shop tables are seeded, but the lake history is not in Amazon S3 yet.",
    ]
    assert calls == ["seed", "upload"]
    assert snapshot()["shop.orders"][0] > 0


def test_main_exits_1_when_aurora_reads_a_different_number_of_lake_lines(
    seed, pipeline, capsys
):
    _, lake_count = pipeline
    lake_count[0] = 5
    client = s3_client()
    with Stubber(client) as stubber:
        stub_uploads(stubber)

        with pytest.raises(SystemExit) as stop:
            seed.main(s3_client=client)

    assert stop.value.code == 1
    printed = capsys.readouterr().out
    assert "expected" in printed and ", read 5" in printed
    assert "lake/order_lines/" in printed and "partial read" in printed
    assert "proof:" not in printed


def test_a_matching_lake_count_raises_no_problem_and_a_mismatch_names_both_numbers(seed):
    assert seed.lake_count_problem(27000, 27000) is None
    message = seed.lake_count_problem(27000, 54000)
    assert "expected 27,000" in message and "read 54,000" in message


def test_a_failed_connection_hides_the_host_its_address_and_the_user(seed, monkeypatch, capsys):
    def refuse():
        raise psycopg.OperationalError(LIBPQ_FAILURE)

    monkeypatch.setattr(seed, "connect", refuse)

    with pytest.raises(SystemExit) as stop:
        seed.main()

    assert stop.value.code == 1
    assert capsys.readouterr().out == f"Could not connect to the database: {LIBPQ_FAILURE_SHOWN}\n"
