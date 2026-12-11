"""The lab 4 data lake: 2025 order history as Parquet in Amazon S3, read by aurora_analytics.

Pure helpers, with no database or network of their own: the split of orders at the cutoff, the
Parquet files, the upload through a boto3 client, the foreign table SQL and the labels the app
shows for the views a statement reads.
"""

import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from botocore.exceptions import BotoCoreError, ClientError
from psycopg import sql

from workshop_common.restart import RESTART_WITH, restart_with

HISTORY_CUTOFF = datetime(2026, 1, 1, tzinfo=timezone.utc)
HISTORY_YEAR = 2025
LAKE_PREFIX = "lake/order_lines/"
BUCKET_NAME = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")
FOREIGN_SERVER = "aurora_analytics_server"

# (column, Parquet type, the PostgreSQL type that aurora_analytics maps it to). The integer
# widths and the decimal match the ``shop`` columns, so UNION ALL lines up without casts.
COLUMNS = (
    ("order_id", pa.int32(), "integer"),
    ("customer_id", pa.int32(), "integer"),
    ("ordered_at", pa.timestamp("us", tz="UTC"), "timestamptz"),
    ("status", pa.string(), "text"),
    ("product_id", pa.string(), "text"),
    ("quantity", pa.int32(), "integer"),
    ("unit_price", pa.decimal128(10, 2), "numeric(10,2)"),
)
SCHEMA = pa.schema([(name, parquet_type) for name, parquet_type, _ in COLUMNS])

REFRESH_SETTINGS = "`workshop-refresh-env` and `source ~/.workshop/pg-env.sh`"
UPLOAD_FIXES = {
    "AccessDenied": (
        "The Code Editor role needs s3:PutObject on the bucket: allow it, then run this script "
        "again. If LAKE_BUCKET is not the LakeBucket output of the workshop stack, "
        + RESTART_WITH.format(command=REFRESH_SETTINGS)
        + "."
    ),
    "NoSuchBucket": (
        "The bucket does not exist, so LAKE_BUCKET is not the LakeBucket output of the workshop "
        "stack. " + restart_with(REFRESH_SETTINGS)
    ),
}
OTHER_UPLOAD_FIX = "Check the error above and your AWS credentials, then run this script again."

LIVE_VIEWS = re.compile(
    r"\banalytics\.(customers|orders|order_items|products|order_lines)\b", re.IGNORECASE
)
LAKE_VIEW = re.compile(r"\banalytics\.order_lines_history\b", re.IGNORECASE)


@dataclass(frozen=True)
class Split:
    """Orders and items split at the cutoff.

    Attributes:
        lake_lines: One row per order line before the cutoff, in the lake's column order.
        orders: Order rows on or after the cutoff.
        items: Item rows of those orders.
    """

    lake_lines: list[tuple[Any, ...]]
    orders: list[tuple[Any, ...]]
    items: list[tuple[Any, ...]]


def split_history(orders: list[tuple[Any, ...]], items: list[tuple[Any, ...]]) -> Split:
    """Split orders at ``HISTORY_CUTOFF``; an order exactly at the cutoff stays local.

    Args:
        orders: ``(order_id, customer_id, ordered_at, status)`` rows.
        items: ``(order_id, product_id, quantity, unit_price)`` rows.
    """
    history = {row[0]: row for row in orders if row[2] < HISTORY_CUTOFF}
    lake_lines = [
        (i[0], history[i[0]][1], history[i[0]][2], history[i[0]][3], i[1], i[2], i[3])
        for i in items
        if i[0] in history
    ]
    return Split(
        lake_lines=lake_lines,
        orders=[row for row in orders if row[0] not in history],
        items=[row for row in items if row[0] not in history],
    )


def quarter_key(quarter: int) -> str:
    """Return the S3 key of a 2025 quarter file, ending ``order_lines_2025q1.parquet``."""
    return f"{LAKE_PREFIX}order_lines_{HISTORY_YEAR}q{quarter}.parquet"


def _parquet_bytes(lines: list[tuple[Any, ...]]) -> bytes:
    columns = list(zip(*lines)) if lines else [()] * len(COLUMNS)
    arrays = [
        pa.array(values, type=parquet_type)
        for values, (_, parquet_type, _) in zip(columns, COLUMNS)
    ]
    table = pa.table(arrays, schema=SCHEMA)
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    return sink.getvalue().to_pybytes()


def parquet_files(lines: list[tuple[Any, ...]]) -> dict[str, bytes]:
    """Return the four 2025 quarter files as ``{S3 key: Parquet bytes}``, each sorted by time.

    Raises:
        ValueError: A line is not in 2025; the message names the first one.
    """
    quarters: dict[int, list[tuple[Any, ...]]] = {1: [], 2: [], 3: [], 4: []}
    for line in lines:
        placed = line[2].astimezone(timezone.utc)
        if placed.year != HISTORY_YEAR:
            raise ValueError(
                f"Order {line[0]} was placed {placed.date()}; the lake holds only {HISTORY_YEAR}."
            )
        quarters[(placed.month - 1) // 3 + 1].append(line)
    return {
        quarter_key(quarter): _parquet_bytes(sorted(rows, key=lambda r: (r[2], r[0], r[4])))
        for quarter, rows in quarters.items()
    }


def upload_history(client, bucket: str, files: dict[str, bytes]) -> str | None:
    """Upload each file with ``put_object``; return None, or a message naming the bucket and fix."""
    for key, body in files.items():
        try:
            client.put_object(Bucket=bucket, Key=key, Body=body)
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code", "Unknown")
            fix = UPLOAD_FIXES.get(code, OTHER_UPLOAD_FIX)
            return f"Could not write s3://{bucket}/{key}: {code}. Fix: {fix}"
        except BotoCoreError as error:
            return (
                f"Could not reach Amazon S3 to write s3://{bucket}/{key}: {error}. Fix: Run this "
                "script again when this host can reach Amazon S3."
            )
    return None


MISSING_BUCKET_ERROR = "LAKE_BUCKET is not set"
BUCKET_FIX = (
    restart_with("`source ~/.workshop/pg-env.sh`")
    + " `workshop-refresh-env` writes LAKE_BUCKET, the name of the workshop's lake bucket, to "
    "that file."
)


def bucket_problem() -> dict[str, str] | None:
    """Return the ``{"error", "fix"}`` when ``LAKE_BUCKET`` is not set, else None."""
    if os.environ.get("LAKE_BUCKET"):
        return None
    return {"error": MISSING_BUCKET_ERROR, "fix": BUCKET_FIX}


def validate_bucket_name(name: str) -> str:
    """Return ``name`` when it is a plain S3 bucket name; raise ValueError otherwise."""
    if not BUCKET_NAME.fullmatch(name) or ".." in name:
        raise ValueError(
            f"{name!r} is not a valid bucket name (3 to 63 lowercase letters, digits, dots and "
            "hyphens, starting and ending with a letter or digit, no '..'). Set LAKE_BUCKET to the "
            "LakeBucket output of the workshop stack."
        )
    return name


def foreign_table_sql(bucket: str, region: str) -> sql.Composed:
    """Return ``CREATE FOREIGN TABLE lake.order_lines`` with every column and type stated.

    Raises:
        ValueError: The bucket name does not validate.
    """
    location = f"s3://{validate_bucket_name(bucket)}/{LAKE_PREFIX}"
    columns = sql.SQL(", ").join(
        sql.SQL(" ").join([sql.Identifier(name), sql.SQL(pg_type)]) for name, _, pg_type in COLUMNS
    )
    return sql.SQL(
        "CREATE FOREIGN TABLE lake.order_lines ({columns}) SERVER {server} "
        "OPTIONS (location {location}, format 'parquet', region {region})"
    ).format(
        columns=columns,
        server=sql.SQL(FOREIGN_SERVER),
        location=sql.Literal(location),
        region=sql.Literal(region),
    )


def sql_sources(statement: str) -> str:
    """Label a statement by the views it reads: ``live``, ``lake``, ``live + lake`` or ``""``."""
    live = bool(LIVE_VIEWS.search(statement))
    in_lake = bool(LAKE_VIEW.search(statement))
    return " + ".join(label for label, found in (("live", live), ("lake", in_lake)) if found)
