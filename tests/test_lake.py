"""Tests for the lab 4 data lake: the split, the Parquet files, the upload and the SQL."""

import ast
import io
import json
import random
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import boto3
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from botocore.exceptions import EndpointConnectionError
from botocore.stub import ANY, Stubber

from workshop_common import lake

ROOT = Path(__file__).resolve().parent.parent
LAB_DIR = ROOT / "04-mcp-data-agent"
BUCKET = "pgvector-lake-123456789012"
UTC = timezone.utc
CUTOFF = lake.HISTORY_CUTOFF
KEYS = [f"lake/order_lines/order_lines_2025q{n}.parquet" for n in (1, 2, 3, 4)]
REFRESH_AND_RESTART = (
    "in the terminal that started this command or app, stop it, run `workshop-refresh-env` and "
    "`source ~/.workshop/pg-env.sh`, then start it again"
)
UPLOAD_FIXES = {
    "AccessDenied": (
        "The Code Editor role needs s3:PutObject on the bucket: allow it, then run this script "
        "again. If LAKE_BUCKET is not the LakeBucket output of the workshop stack, "
        f"{REFRESH_AND_RESTART}."
    ),
    "NoSuchBucket": (
        "The bucket does not exist, so LAKE_BUCKET is not the LakeBucket output of the workshop "
        "stack. In the terminal that started this command or app, stop it, run "
        "`workshop-refresh-env` and `source ~/.workshop/pg-env.sh`, then start it again."
    ),
}


@pytest.fixture(scope="module")
def generated():
    """Generate the full synthetic orders of lab 4 (no database needed)."""
    import importlib.util
    import sys

    sys.path.insert(0, str(LAB_DIR))
    try:
        path = LAB_DIR / "seed_orders.py"
        spec = importlib.util.spec_from_file_location("seed_orders_lake", path)
        seed = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(seed)
    finally:
        sys.path.remove(str(LAB_DIR))
    categories = ("Electronics", "Home & Kitchen", "Toys & Games", "Books")
    products = [(f"P{n:03d}", Decimal(f"{10 + n}.99"), categories[n % 4]) for n in range(1, 25)]

    def build():
        rng = random.Random(seed.SEED)
        customers = seed.generate_customers(rng)
        return seed.generate_orders(rng, customers, products)

    return build


def order(order_id: int, placed: datetime) -> tuple:
    return (order_id, 7, placed, "delivered")


def item(order_id: int) -> tuple:
    return (order_id, "P001", 2, Decimal("9.99"))


def test_the_cutoff_is_the_start_of_2026_utc():
    assert CUTOFF == datetime(2026, 1, 1, tzinfo=UTC)


def test_lines_before_the_cutoff_go_to_the_lake_and_a_line_at_the_cutoff_stays_local():
    orders = [
        order(1, CUTOFF - timedelta(seconds=1)),
        order(2, CUTOFF),
        order(3, CUTOFF + timedelta(days=3)),
    ]
    items = [item(1), item(2), item(2), item(3)]

    split = lake.split_history(orders, items)

    assert [line[0] for line in split.lake_lines] == [1]
    assert [row[0] for row in split.orders] == [2, 3]
    assert [row[0] for row in split.items] == [2, 2, 3]
    assert split.lake_lines[0] == (1, 7, CUTOFF - timedelta(seconds=1), "delivered", "P001", 2,
                                   Decimal("9.99"))


def test_the_union_of_both_sides_equals_the_unsplit_lines(generated):
    orders, items = generated()
    split = lake.split_history(orders, items)

    placed = {row[0]: row for row in orders}
    unsplit = sorted(
        (i[0], placed[i[0]][1], placed[i[0]][2], placed[i[0]][3], i[1], i[2], i[3]) for i in items
    )
    local = sorted(
        (i[0], placed[i[0]][1], placed[i[0]][2], placed[i[0]][3], i[1], i[2], i[3])
        for i in split.items
    )

    assert sorted(split.lake_lines + local) == unsplit
    assert len(split.lake_lines) + len(split.items) == len(items)
    assert len(split.orders) + len({line[0] for line in split.lake_lines}) == len(orders)
    assert split.lake_lines and split.items


def test_the_parquet_files_hold_the_rows_with_the_exact_schema(generated):
    split = lake.split_history(*generated())

    files = lake.parquet_files(split.lake_lines)

    assert list(files) == KEYS
    expected = pa.schema(
        [
            ("order_id", pa.int32()),
            ("customer_id", pa.int32()),
            ("ordered_at", pa.timestamp("us", tz="UTC")),
            ("status", pa.string()),
            ("product_id", pa.string()),
            ("quantity", pa.int32()),
            ("unit_price", pa.decimal128(10, 2)),
        ]
    )
    rows = []
    for key, data in files.items():
        table = pq.read_table(io.BytesIO(data))
        assert table.schema.equals(expected, check_metadata=False), key
        rows.extend(tuple(row.values()) for row in table.to_pylist())
    assert sorted(rows) == sorted(split.lake_lines)


def test_the_timestamp_is_parquet_timestamp_micros_adjusted_to_utc(generated):
    files = lake.parquet_files(lake.split_history(*generated()).lake_lines)

    column = pq.ParquetFile(io.BytesIO(files[KEYS[0]])).schema.column(2)

    assert column.physical_type == "INT64"
    assert "isAdjustedToUTC=true" in str(column.logical_type)
    assert "timeUnit=microseconds" in str(column.logical_type)


def test_each_file_holds_one_quarter_sorted_by_ordered_at(generated):
    files = lake.parquet_files(lake.split_history(*generated()).lake_lines)

    for quarter, key in enumerate(KEYS):
        times = pq.read_table(io.BytesIO(files[key]))["ordered_at"].to_pylist()
        assert times == sorted(times)
        assert times
        assert {t.month for t in times} <= set(range(quarter * 3 + 1, quarter * 3 + 4))
        assert {t.year for t in times} == {2025}


def test_the_same_seed_gives_identical_bytes_twice(generated):
    first = lake.parquet_files(lake.split_history(*generated()).lake_lines)
    second = lake.parquet_files(lake.split_history(*generated()).lake_lines)

    assert first == second


def test_an_empty_quarter_still_gets_a_file():
    lines = [(1, 7, datetime(2025, 2, 1, tzinfo=UTC), "delivered", "P001", 1, Decimal("1.00"))]

    files = lake.parquet_files(lines)

    assert list(files) == KEYS
    assert pq.read_table(io.BytesIO(files[KEYS[3]])).num_rows == 0


def test_a_line_outside_2025_is_refused_by_name():
    lines = [(1, 7, datetime(2024, 12, 31, tzinfo=UTC), "delivered", "P001", 1, Decimal("1.00"))]

    with pytest.raises(ValueError, match="2024-12-31"):
        lake.parquet_files(lines)


def s3_client():
    return boto3.client(
        "s3", region_name="us-west-2", aws_access_key_id="test", aws_secret_access_key="test"
    )


def test_upload_makes_four_put_object_calls_with_the_exact_bucket_and_keys():
    files = {key: b"parquet-" + key.encode() for key in KEYS}
    client = s3_client()
    with Stubber(client) as stubber:
        for key in KEYS:
            stubber.add_response(
                "put_object", {}, {"Bucket": BUCKET, "Key": key, "Body": files[key]}
            )

        assert lake.upload_history(client, BUCKET, files) is None
        stubber.assert_no_pending_responses()


@pytest.mark.parametrize("code", sorted(UPLOAD_FIXES))
def test_an_upload_error_names_the_bucket_and_the_fix(code):
    client = s3_client()
    with Stubber(client) as stubber:
        stubber.add_client_error(
            "put_object",
            service_error_code=code,
            http_status_code=403 if code == "AccessDenied" else 404,
            expected_params={"Bucket": BUCKET, "Key": KEYS[0], "Body": ANY},
        )

        message = lake.upload_history(client, BUCKET, {key: b"x" for key in KEYS})

    assert message == f"Could not write s3://{BUCKET}/{KEYS[0]}: {code}. Fix: {UPLOAD_FIXES[code]}"


def test_an_unreachable_amazon_s3_says_to_run_the_script_again():
    class Unreachable:
        def put_object(self, **_):
            raise EndpointConnectionError(endpoint_url="https://s3.example")

    message = lake.upload_history(Unreachable(), BUCKET, {KEYS[0]: b"x"})

    assert message == (
        f"Could not reach Amazon S3 to write s3://{BUCKET}/{KEYS[0]}: Could not connect to the "
        'endpoint URL: "https://s3.example". Fix: Run this script again when this host can reach '
        "Amazon S3."
    )


@pytest.mark.parametrize(
    "name",
    ["", "a", "Bad_Bucket", "a..b", "x'; DROP SCHEMA shop; --", "-abc", "abc-", "a" * 64, "abc\n"],
)
def test_a_bad_bucket_name_is_refused(name):
    with pytest.raises(ValueError, match="bucket"):
        lake.validate_bucket_name(name)


def test_a_valid_bucket_name_is_accepted():
    assert lake.validate_bucket_name(BUCKET) == BUCKET


def test_the_foreign_table_sql_states_the_location_format_region_and_every_column():
    text = lake.foreign_table_sql(BUCKET, "us-west-2").as_string(None)

    assert "CREATE FOREIGN TABLE lake.order_lines" in text
    assert "SERVER aurora_analytics_server" in text
    assert f"location 's3://{BUCKET}/lake/order_lines/'" in text
    assert "format 'parquet'" in text
    assert "region 'us-west-2'" in text
    for column in (
        '"order_id" integer',
        '"customer_id" integer',
        '"ordered_at" timestamptz',
        '"status" text',
        '"product_id" text',
        '"quantity" integer',
        '"unit_price" numeric(10,2)',
    ):
        assert column in text


def test_the_foreign_table_sql_refuses_a_bad_bucket_before_composing():
    with pytest.raises(ValueError, match="bucket"):
        lake.foreign_table_sql("x'; DROP SCHEMA shop; --", "us-west-2")


def test_a_region_with_a_quote_is_a_literal_not_sql():
    text = lake.foreign_table_sql(BUCKET, "us'-west").as_string(None)

    assert "region 'us''-west'" in text


@pytest.mark.parametrize(
    ("sql", "label"),
    [
        ("SELECT count(*) FROM analytics.orders", "live"),
        ("select * from analytics.order_lines where status = 'x'", "live"),
        ("SELECT sum(quantity) FROM analytics.order_lines_history", "lake"),
        (
            "SELECT 1 FROM analytics.order_items UNION ALL "
            "SELECT 1 FROM analytics.order_lines_history",
            "live + lake",
        ),
        ("SELECT 1", ""),
    ],
)
def test_sql_sources_labels_the_views_a_statement_reads(sql, label):
    assert lake.sql_sources(sql) == label


@pytest.mark.parametrize(
    ("sql", "label"),
    [
        ("SELECT count(*) FROM analytics.orders -- vs analytics.order_lines_history", "live"),
        ("/* analytics.orders */ SELECT sum(quantity) FROM analytics.order_lines_history", "lake"),
        ("/* outer /* analytics.orders */ still a comment */ SELECT 1", ""),
        ("SELECT 'analytics.order_lines_history' AS note FROM analytics.orders", "live"),
        ("SELECT 'it''s analytics.orders' FROM analytics.order_lines_history", "lake"),
        ("SELECT E'it\\'s analytics.orders' FROM analytics.order_lines_history", "lake"),
        ("SELECT $$analytics.order_lines_history$$ FROM analytics.orders", "live"),
        ("SELECT $note$ analytics.orders $note$ FROM analytics.order_lines_history", "lake"),
        ('SELECT 1 AS "analytics.order_lines_history" FROM analytics.orders', "live"),
        ('SELECT count(*) FROM "analytics"."order_lines_history"', "lake"),
        ("SELECT count(*) FROM analytics . orders", "live"),
        ("SELECT count(*) FROM ANALYTICS.ORDERS", "live"),
        ("SELECT count(*) FROM analytics.orders_backup", ""),
        ("SELECT $1::text, count(*) FROM analytics.orders", "live"),
        ("SELECT 'unterminated FROM analytics.orders", ""),
    ],
)
def test_comments_and_literals_do_not_count_as_views_a_statement_reads(sql, label):
    assert lake.sql_sources(sql) == label


def test_views_named_lists_each_view_once_in_order_of_first_mention():
    sql = (
        "SELECT * FROM analytics.order_lines_history h -- analytics.customers\n"
        "JOIN analytics.products p ON p.id = h.product_id "
        "UNION ALL SELECT * FROM analytics.order_lines JOIN analytics.products USING (id)"
    )

    assert lake.views_named(sql) == [
        "analytics.order_lines_history",
        "analytics.products",
        "analytics.order_lines",
    ]


def test_a_view_named_in_the_sql_is_a_hint_not_proof_that_its_rows_were_used():
    """The label reads the text: a branch that cannot return rows still names its view."""
    sql = (
        "SELECT sum(line_revenue) FROM analytics.order_lines "
        "UNION ALL SELECT sum(line_revenue) FROM analytics.order_lines_history WHERE false"
    )

    assert lake.sql_sources(sql) == "live + lake"


# Folders that hold no file of this repository: environments, worktrees and caches.
NOT_SOURCE = {".venv", ".local", ".git", "node_modules", "__pycache__", ".ipynb_checkpoints"}
# A collection with at least this many of the view names is a list of the views, not a mention.
# Three is too few: the shop table counts name customers, orders and order_items.
LISTED_VIEWS = 4


def notebook_code(path: Path) -> list[tuple[str, str]]:
    """Return a notebook's code cells, with magic and shell lines blanked as CI compiles them."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    found = []
    for number, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            lines = "".join(cell["source"]).splitlines()
            code = [("" if line.lstrip().startswith(("%", "!")) else line) for line in lines]
            found.append((f"{path.relative_to(ROOT)} cell {number}", "\n".join(code)))
    return found


def repository_code() -> list[tuple[str, str]]:
    """Return each Python file and notebook code cell of the repository as (where, source)."""
    found = []
    for path in sorted(ROOT.rglob("*.py")) + sorted(ROOT.rglob("*.ipynb")):
        relative = path.relative_to(ROOT)
        if not NOT_SOURCE.isdisjoint(relative.parts):
            continue
        if path.suffix == ".py":
            found.append((str(relative), path.read_text(encoding="utf-8")))
        else:
            found.extend(notebook_code(path))
    return found


def view_lists(source: str) -> list[int]:
    """Return the line of each list, tuple, set or dict literal that spells out the views."""
    views, lines = set(lake.ANALYTICS_VIEWS), []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            items = node.elts
        elif isinstance(node, ast.Dict):
            items = [key for key in node.keys if key is not None]
        else:
            continue
        named = {item.value for item in items if isinstance(item, ast.Constant)} & views
        if len(named) >= LISTED_VIEWS:
            lines.append(node.lineno)
    return lines


def test_the_six_analytics_views_are_one_list():
    """Setup, reseeding, the checks and the labels all read ``lake.ANALYTICS_VIEWS``."""
    assert len(lake.ANALYTICS_VIEWS) == 6
    assert len(set(lake.ANALYTICS_VIEWS)) == 6
    assert lake.ANALYTICS_VIEWS[-1] == lake.LAKE_VIEW


def test_no_other_file_spells_out_the_list_of_views():
    found = [
        f"{where}:{line}" for where, source in repository_code() for line in view_lists(source)
    ]

    assert [place.split(":")[0] for place in found] == ["workshop_common/lake.py"], found


def test_the_agents_prompt_names_the_six_views_in_the_lists_order():
    from workshop_common.tools.analytics_prompt import SYSTEM_PROMPT

    *first, last = lake.ANALYTICS_VIEWS

    assert f"The views are {', '.join(first)} and {last}." in " ".join(SYSTEM_PROMPT.split())
