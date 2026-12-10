"""Check what a lab needs before you start it: ``uv run python -m workshop_common.check <lab>``.

Each prerequisite gets one line. A check mark means it is ready. A cross (required) or a warning
sign (optional) comes with what is missing and the fix, which names a lab task or a command. The
prerequisites are what earlier labs and their console steps create, plus the lab's own
environment values. The lines come from the same ``{"error", "fix"}`` checks the agents' tools
run, so the check and the tools say the same thing.

The command exits 0 when every required prerequisite is ready and 1 otherwise. It reads the
environment and opens one database connection. It calls no AWS service and starts no MCP server.
"""

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass

import psycopg

from workshop_common import lake
from workshop_common.bedrock import NO_REGION_ERROR, NO_REGION_FIX, region
from workshop_common.db import checked_connect
from workshop_common.tools import analytics
from workshop_common.tools.kb import kb_problem
from workshop_common.tools.products import products_problem
from workshop_common.tools.rag import documents_problem
from workshop_common.valkey_connection import settings_problem as valkey_problem

PASS = "✅"
FAIL = "❌"
WARN = "⚠️"
USAGE = "uv run python -m workshop_common.check LAB, where LAB is one of 1, 2, 3, 4, 5, 6"

Problem = dict[str, str]
Outcome = Problem | str


@dataclass(frozen=True)
class Connection:
    """The one database connection the checks share, or why there is none."""

    conn: psycopg.Connection | None
    problem: Problem | None


@dataclass(frozen=True)
class Prerequisite:
    """One line of the check: a label, and a check that returns a problem or what it found."""

    label: str
    check: Callable[[Connection], Outcome]


def database(db: Connection) -> Outcome:
    return db.problem or "the settings are loaded and the database answers"


def aws_region(_db: Connection) -> Outcome:
    try:
        return region()
    except RuntimeError:
        return {"error": NO_REGION_ERROR, "fix": NO_REGION_FIX}


def in_database(
    check: Callable[[psycopg.Connection], Problem | None], found: str
) -> Callable[[Connection], Outcome]:
    """Return a check that runs ``check`` on the connection, or reports why there is none."""

    def run(db: Connection) -> Outcome:
        if db.conn is None:
            return db.problem
        return check(db.conn) or found

    return run


def in_environment(
    check: Callable[[], Problem | None], found: str
) -> Callable[[Connection], Outcome]:
    """Return a check that runs ``check``, which reads only environment variables."""
    return lambda _db: check() or found


DATABASE = Prerequisite("Database", database)
REGION = Prerequisite("AWS Region", aws_region)
PRODUCTS = Prerequisite(
    "Lab 1 products table",
    in_database(products_problem, "loaded, with embeddings and the full-text column"),
)
DOCUMENTS = Prerequisite(
    "Lab 2 documents in rag.documents", in_database(documents_problem, "loaded")
)
KNOWLEDGE_BASE = Prerequisite("Lab 2 Knowledge Base", in_environment(kb_problem, "KB_ID is set"))
MCP_SETTINGS = Prerequisite(
    "Lab 4 MCP server settings",
    in_environment(
        analytics.settings_problem, "DB_CLUSTER_ARN and MCP_READER_SECRET_ARN are set"
    ),
)
LAKE_BUCKET = Prerequisite(
    "Lab 4 lake bucket", in_environment(lake.bucket_problem, "LAKE_BUCKET is set")
)
ORDERS = Prerequisite(
    "Lab 4 orders and reader role",
    in_database(analytics.seeded_problem, "the orders are seeded and mcp_reader exists"),
)
VALKEY = Prerequisite("Lab 5 Valkey cache", in_environment(valkey_problem, "VALKEY_HOST is set"))

REQUIRED = True
OPTIONAL = False
# Labs 2 and 5 need what their own tasks create (the Knowledge Base, the cache), so those lines
# stay crosses until then. Lab 6 runs without its optional parts: each specialist reports its
# own missing prerequisite, and memory falls back to this process.
NEEDS: dict[int, list[tuple[Prerequisite, bool]]] = {
    1: [(DATABASE, REQUIRED), (REGION, REQUIRED)],
    2: [(DATABASE, REQUIRED), (REGION, REQUIRED), (KNOWLEDGE_BASE, REQUIRED)],
    3: [(DATABASE, REQUIRED), (REGION, REQUIRED)],
    4: [
        (DATABASE, REQUIRED),
        (REGION, REQUIRED),
        (PRODUCTS, REQUIRED),
        (MCP_SETTINGS, REQUIRED),
        (LAKE_BUCKET, REQUIRED),
    ],
    5: [(DATABASE, REQUIRED), (REGION, REQUIRED), (VALKEY, REQUIRED)],
    6: [
        (DATABASE, REQUIRED),
        (REGION, REQUIRED),
        (PRODUCTS, REQUIRED),
        (DOCUMENTS, OPTIONAL),
        (KNOWLEDGE_BASE, OPTIONAL),
        (MCP_SETTINGS, OPTIONAL),
        (ORDERS, OPTIONAL),
        (VALKEY, OPTIONAL),
    ],
}


def line(prerequisite: Prerequisite, required: bool, outcome: Outcome) -> str:
    """Return the printed line for one prerequisite."""
    label = prerequisite.label if required else f"{prerequisite.label} (optional)"
    if isinstance(outcome, str):
        return f"{PASS} {label}: {outcome}."
    mark = FAIL if required else WARN
    return f"{mark} {label}: {sentence(outcome['error'])} Fix: {outcome['fix']}"


def sentence(error: str) -> str:
    """Return ``error`` on one line, ending with one full stop or its own question mark.

    A driver message can span lines, such as libpq's hint after a failed connection. Each line
    becomes a sentence of its own.
    """
    text = ""
    for part in filter(None, (" ".join(line.split()) for line in error.splitlines())):
        if text and not text.endswith((".", "?", "!", ":")):
            text += "."
        text = f"{text} {part}".strip()
    return text if text.endswith(("?", "!")) else f"{text.rstrip('.')}."


def summary(lab: int, blocked: bool, warned: bool) -> str:
    """Return the last line: ready, ready without the optional parts, or not ready."""
    if blocked:
        return f"Not ready for Lab {lab}. Fix each {FAIL} line, then run this check again."
    if warned:
        return (
            f"Ready for Lab {lab}. What a {WARN} line names is optional: "
            f"Lab {lab} runs without it."
        )
    return f"Ready for Lab {lab}."


def main(argv: list[str] | None = None) -> int:
    """Print one line per prerequisite of the lab in ``argv`` and return the exit code.

    Raises:
        SystemExit: With code 2 when ``argv`` does not name a lab from 1 to 6.
    """
    parser = argparse.ArgumentParser(prog="workshop_common.check", usage=USAGE)
    parser.add_argument("lab", choices=[str(lab) for lab in NEEDS], metavar="LAB")
    lab = int(parser.parse_args(argv).lab)
    conn, problem = checked_connect()
    db = Connection(conn, problem)
    try:
        results = [(item, required, item.check(db)) for item, required in NEEDS[lab]]
    finally:
        if conn is not None:
            conn.close()
    for item, required, outcome in results:
        print(line(item, required, outcome))
    missing = [required for _, required, outcome in results if not isinstance(outcome, str)]
    print(summary(lab, blocked=any(missing), warned=bool(missing)))
    return 1 if any(missing) else 0


if __name__ == "__main__":
    sys.exit(main())
