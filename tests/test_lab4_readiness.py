"""Lab 4 readiness after partial setup: what task 1 left behind, and how a rerun repairs it.

These run the real ``seed_orders.py`` and ``setup_reader.py`` against PostgreSQL, then ask the
readiness check (``analytics.seeded_problem`` and ``python -m workshop_common.check 4``). Local
PostgreSQL has no ``aurora_analytics``, so ``lake.order_lines`` is a stand-in: a plain table for
history that Aurora can read, a view over a function that fails the way an unreadable Parquet
file does, or no lake at all for a seed that stopped before the attach. Only a live event proves
that Aurora reads the real files in Amazon S3 within the check's timeout.
"""

import json
from pathlib import Path

import boto3
import psycopg
import pytest
from botocore.stub import Stubber

from workshop_common import check
from workshop_common.db import connect
from workshop_common.tools import analytics

LAB = "04-mcp-data-agent"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB
SECRET_ARN = "arn:aws:secretsmanager:us-west-2:123456789012:secret:apgpg-mcp-reader-AbCdEf"
LAB_4_ENV = {
    "AWS_REGION": "us-west-2",
    "DB_CLUSTER_ARN": "arn:aws:rds:us-west-2:123456789012:cluster:apg-pgvector",
    "MCP_READER_SECRET_ARN": SECRET_ARN,
    "LAKE_BUCKET": "pgvector-lake-123456789012",
}
LABEL = "Lab 4 orders and reader role"
READY = (
    f"{check.PASS} {LABEL}: the six views exist, mcp_reader can read them with no extra rights, "
    "and the history view returns rows."
)
UNREADABLE_LAKE_SQL = """
    DROP SCHEMA IF EXISTS lake CASCADE;
    CREATE SCHEMA lake;
    CREATE FUNCTION lake.read_parquet() RETURNS TABLE (
        order_id int, customer_id int, ordered_at timestamptz, status text, product_id text,
        quantity int, unit_price numeric(10, 2)
    ) LANGUAGE plpgsql AS $$
    BEGIN
        RAISE EXCEPTION 'could not read s3://pgvector-lake-123456789012/lake/order_lines/'
                        'order_lines_2025q1.parquet';
    END $$;
    CREATE VIEW lake.order_lines AS SELECT * FROM lake.read_parquet();
"""


@pytest.fixture
def lab4(load_lab_module, monkeypatch, owned_reader_role):
    """Return ``(seed_orders, setup_reader)`` with Lab 4's settings, and no reader role yet."""
    monkeypatch.syspath_prepend(str(LAB_DIR))
    for name, value in LAB_4_ENV.items():
        monkeypatch.setenv(name, value)
    return load_lab_module(LAB, "seed_orders"), load_lab_module(LAB, "setup_reader")


def set_up_reader(setup_reader, password: str = "first-test-password") -> None:
    """Run setup_reader.py with its secret answered by a stub."""
    client = boto3.client(
        "secretsmanager", region_name="us-west-2", aws_access_key_id="t", aws_secret_access_key="t"
    )
    stubber = Stubber(client)
    secret = json.dumps({"username": "mcp_reader", "password": password})
    stubber.add_response(
        "get_secret_value", {"ARN": SECRET_ARN, "SecretString": secret}, {"SecretId": SECRET_ARN}
    )
    with stubber:
        setup_reader.main(client, SECRET_ARN)


def seed_without_history(seed) -> None:
    """Run the seed as far as a failed upload leaves it: shop and five views, no lake attach."""
    with connect() as db:
        seed.seed(db)


def problem() -> dict | None:
    with connect() as db:
        return analytics.seeded_problem(db)


def orders_line(capsys) -> tuple[int, str]:
    """Run the Lab 4 check and return its exit code and the orders line."""
    code = check.main(["4"])
    lines = capsys.readouterr().out.splitlines()
    return code, next(line for line in lines if LABEL in line)


def reader_can_read_history(password: str = "first-test-password") -> int:
    with psycopg.connect(user="mcp_reader", password=password, autocommit=True) as reader:
        return reader.execute(f"SELECT count(*) FROM {analytics.HISTORY_VIEW}").fetchone()[0]


def test_a_first_seed_that_stopped_before_the_lake_waits_on_a_rerun_not_on_the_reader(lab4):
    seed, setup_reader = lab4

    seed_without_history(seed)

    assert problem() == {
        "error": "the seed did not finish: analytics.order_lines_history not created.",
        "fix": analytics.RESEED_FIX,
    }
    with pytest.raises(SystemExit) as stop:
        set_up_reader(setup_reader)
    assert stop.value.code == 1


def test_a_rerun_after_the_interruption_repairs_lab_4(lab4, seed_lab4, capsys):
    seed, setup_reader = lab4
    seed_without_history(seed)
    code, line = orders_line(capsys)
    assert code == 1 and line.startswith(f"{check.FAIL} {LABEL}: the seed did not finish")

    _, lake_lines = seed_lab4(seed)
    set_up_reader(setup_reader)

    assert problem() is None
    assert orders_line(capsys) == (0, READY)
    assert reader_can_read_history() == len(lake_lines)


def test_a_reseed_interrupted_after_loading_aurora_names_the_views_the_reader_lost(
    lab4, seed_lab4, capsys
):
    """A rerun recreates shop and four views over it, which drops their grants, then stops."""
    seed, setup_reader = lab4
    seed_lab4(seed)
    set_up_reader(setup_reader)

    seed_without_history(seed)

    lost = "analytics.customers, analytics.orders, analytics.order_items, analytics.order_lines"
    assert problem() == {"error": f"mcp_reader cannot read {lost}.", "fix": analytics.GRANT_FIX}
    code, line = orders_line(capsys)
    assert code == 1
    assert line == (
        f"{check.FAIL} {LABEL}: mcp_reader cannot read {lost}. Fix: {analytics.GRANT_FIX}"
    )


def test_a_complete_rerun_regrants_and_passes_again(lab4, seed_lab4, capsys):
    seed, setup_reader = lab4
    seed_lab4(seed)
    set_up_reader(setup_reader)

    _, lake_lines = seed_lab4(seed)
    with connect() as admin:
        seed.regrant_reader(admin)

    assert orders_line(capsys) == (0, READY)
    assert reader_can_read_history() == len(lake_lines)


def test_history_the_reader_is_granted_but_aurora_cannot_read_is_its_own_cross(
    lab4, seed_lab4, capsys
):
    seed, setup_reader = lab4
    seed_lab4(seed)
    with connect() as admin:
        admin.execute(UNREADABLE_LAKE_SQL)
        seed.create_history_view(admin)
    set_up_reader(setup_reader)

    code, line = orders_line(capsys)

    assert code == 1
    assert line == (
        f"{check.FAIL} {LABEL}: {analytics.HISTORY_VIEW} cannot be read: could not read "
        "s3://pgvector-lake-123456789012/lake/order_lines/order_lines_2025q1.parquet. "
        f"Fix: {analytics.HISTORY_FIX}"
    )
    with psycopg.connect(user="mcp_reader", password="first-test-password") as reader:
        assert reader.execute(
            "SELECT has_table_privilege('analytics.order_lines_history', 'SELECT')"
        ).fetchone()[0]


def test_the_live_and_history_counts_stay_distinct(lab4, seed_lab4):
    """The live orders count orders from 2026; the history counts 2025 order lines, not orders."""
    seed, setup_reader = lab4
    counts, lake_lines = seed_lab4(seed)
    set_up_reader(setup_reader)

    with psycopg.connect(user="mcp_reader", password="first-test-password") as reader:
        live, history_lines, history_orders = reader.execute(
            "SELECT (SELECT count(*) FROM analytics.orders), "
            f"(SELECT count(*) FROM {analytics.HISTORY_VIEW}), "
            f"(SELECT count(DISTINCT order_id) FROM {analytics.HISTORY_VIEW})"
        ).fetchone()

    assert live == counts["orders"]
    assert history_lines == len(lake_lines)
    assert history_orders == len({line[0] for line in lake_lines}) < history_lines
