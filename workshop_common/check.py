"""Check what a lab needs before you start it: ``uv run python -m workshop_common.check <lab>``.

Each prerequisite gets one line. A check mark means it is ready. A cross (required) or a warning
sign (optional, or a setting this terminal lacks) comes with what is missing and the fix, which
names a lab task or a command. An hourglass marks what one of the lab's own tasks creates while it
does not exist yet, and names that task. Anything else wrong with such an item is a cross, except a
Knowledge Base that exists while this terminal has no ``KB_ID``: that line is a warning, the same
line Lab 6 shows. The prerequisites are what earlier labs and their console steps create, plus the
lab's own environment values. The lines come from the same ``{"error", "fix"}`` checks the agents'
tools run, so the check and the tools say the same thing.

The command exits 0 when every required prerequisite is ready and 1 otherwise: a warning sign or
an hourglass does not fail it. It reads the environment and opens one database connection, and
for Labs 5 and 6 it sends the Valkey cache one PING. For Labs 4 and 6 it checks all six Lab 4
views, the reader's grants and rights in the catalogs, then reads one row of the history view
with a 5 second statement timeout; on Aurora that read reaches the Parquet files in Amazon S3
through ``aurora_analytics``. For Labs 2 and 6 with ``KB_ID`` not set, it lists the Region's
Knowledge Bases, because ``KB_ID`` lives only in the terminal that set it: a Knowledge Base that
exists is not waiting to be created, and only this terminal's setting is missing. A set ``KB_ID``
is checked for its form only; ``uv run python -m workshop_common.tools.kb`` is the separate step
that proves retrieval. It calls no other AWS service, starts no MCP server and changes nothing.
"""

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass

import psycopg
from botocore.exceptions import BotoCoreError, ClientError

from workshop_common import lake
from workshop_common.bedrock import NO_REGION_ERROR, NO_REGION_FIX, region
from workshop_common.db import checked_connect
from workshop_common.tools import analytics
from workshop_common.tools.kb import (
    NO_KB_ID,
    kb_problem,
    knowledge_base_exists,
    listing_problem,
    not_set_here_problem,
)
from workshop_common.tools.products import products_problem
from workshop_common.tools.rag import NO_DOCUMENTS_TABLE, documents_problem
from workshop_common.valkey_connection import NO_HOST as NO_VALKEY_HOST
from workshop_common.valkey_connection import cache_problem

PASS = "✅"
FAIL = "❌"
WARN = "⚠️"
WAIT = "⏳"
USAGE = "uv run python -m workshop_common.check LAB, where LAB is one of 1, 2, 3, 4, 5, 6"

Problem = dict[str, str]


@dataclass(frozen=True)
class Unchecked:
    """A prerequisite in the database that was not checked, with the database line's problem."""

    problem: Problem


@dataclass(frozen=True)
class NotSetHere:
    """A prerequisite that exists, with the problem of the setting this terminal lacks."""

    problem: Problem


Outcome = Problem | Unchecked | NotSetHere | str


@dataclass(frozen=True)
class Connection:
    """The one database connection the checks share, or why there is none."""

    conn: psycopg.Connection | None
    problem: Problem | None


@dataclass(frozen=True)
class Prerequisite:
    """One line of the check: a label, and a check that returns a problem or what it found.

    ``absent_error`` is the error the check returns when the item does not exist yet. For an
    item the lab's own task creates, only that error waits; any other problem is a real error.
    """

    label: str
    check: Callable[[Connection], Outcome]
    absent_error: str = ""


@dataclass(frozen=True)
class Role:
    """How a missing prerequisite shows: its mark, and whether it fails the check.

    ``task`` names the task of the current lab that creates the prerequisite, such as
    ``Lab 2, task 3``. It is empty for what an earlier lab or the setup provides.
    """

    mark: str
    blocks: bool
    suffix: str = ""
    task: str = ""


REQUIRED = Role(FAIL, blocks=True)
OPTIONAL = Role(WARN, blocks=False, suffix=" (optional)")
# An item the lab uses that exists while this terminal lacks the setting that selects it. It
# warns without the optional label, and does not fail the check.
NOT_SET_HERE = Role(WARN, blocks=False)


def created_in(task: str) -> Role:
    """Return the role of a prerequisite that ``task`` of the current lab creates."""
    return Role(WAIT, blocks=False, task=task)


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
            return Unchecked(db.problem)
        return check(db.conn) or found

    return run


def in_environment(
    check: Callable[[], Problem | None], found: str
) -> Callable[[Connection], Outcome]:
    """Return a check that runs ``check`` without the database connection.

    ``check`` reads environment variables; the Valkey check also sends the cache one PING.
    """
    return lambda _db: check() or found


DATABASE = Prerequisite("Database", database)
REGION = Prerequisite("AWS Region", aws_region)
PRODUCTS = Prerequisite(
    "Lab 1 products table",
    in_database(products_problem, "loaded, with embeddings and the full-text column"),
)
DOCUMENTS = Prerequisite(
    "Lab 2 documents in rag.documents",
    in_database(documents_problem, "loaded"),
    absent_error=NO_DOCUMENTS_TABLE,
)


def knowledge_base(_db: Connection) -> Outcome:
    """Return what the Knowledge Base line shows: ``KB_ID``, or what the lookup found.

    An unset ``KB_ID`` does not show that the Knowledge Base is missing, because the variable
    lives only in the terminal that set it. So this lists the Region's Knowledge Bases, as the
    lookup in the fix does.

    Args:
        _db: The shared connection, which this check does not use.

    Returns:
        "KB_ID is set"; ``kb_problem``'s problem for a ``KB_ID`` that is not an ID, or when no
        Knowledge Base has the lab's name; ``NotSetHere`` with ``not_set_here_problem`` when
        one has; or ``listing_problem``'s problem when the list call fails.
    """
    problem = kb_problem()
    if problem is None:
        return "KB_ID is set"
    if problem["error"] != NO_KB_ID:
        return problem
    try:
        exists = knowledge_base_exists()
    except (RuntimeError, BotoCoreError, ClientError) as error:
        return listing_problem(error)
    return NotSetHere(not_set_here_problem()) if exists else problem


KNOWLEDGE_BASE = Prerequisite("Lab 2 Knowledge Base", knowledge_base, absent_error=NO_KB_ID)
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
    in_database(
        analytics.seeded_problem,
        "the six views exist, mcp_reader can read them with no extra rights, and the history view "
        "returns rows",
    ),
    absent_error=analytics.NOT_SEEDED,
)
VALKEY = Prerequisite(
    "Lab 5 Valkey cache",
    in_environment(cache_problem, "VALKEY_HOST is set and the cache answers"),
    absent_error=NO_VALKEY_HOST,
)

# A lab's prerequisites are what earlier labs, console steps and the setup provide. What its own
# tasks create shows as waiting, and does not fail the check. Lab 6 runs without its optional
# parts: each specialist reports its own missing prerequisite, and memory falls back to this
# process.
NEEDS: dict[int, list[tuple[Prerequisite, Role]]] = {
    1: [(DATABASE, REQUIRED), (REGION, REQUIRED)],
    2: [
        (DATABASE, REQUIRED),
        (REGION, REQUIRED),
        (DOCUMENTS, created_in("Lab 2, task 1")),
        (KNOWLEDGE_BASE, created_in("Lab 2, task 3")),
    ],
    3: [(DATABASE, REQUIRED), (REGION, REQUIRED)],
    4: [
        (DATABASE, REQUIRED),
        (REGION, REQUIRED),
        (PRODUCTS, REQUIRED),
        (MCP_SETTINGS, REQUIRED),
        (LAKE_BUCKET, REQUIRED),
        (ORDERS, created_in("Lab 4, task 1")),
    ],
    5: [(DATABASE, REQUIRED), (REGION, REQUIRED), (VALKEY, created_in("Lab 5, task 1"))],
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


def shown_role(prerequisite: Prerequisite, role: Role, outcome: Outcome) -> Role:
    """Return the role the line shows: its own, or required for a real error on a lab's item.

    What the lab's own task creates waits only while it is absent, or while the database line
    keeps it from being checked. An item that exists while this terminal lacks its setting
    warns. Any other problem with it is a real error, so it blocks.

    Args:
        prerequisite: The line's prerequisite.
        role: The role ``NEEDS`` gives it in this lab.
        outcome: What its check returned.

    Returns:
        ``role``, ``NOT_SET_HERE`` or ``REQUIRED``.
    """
    if isinstance(outcome, NotSetHere) and role.task:
        return NOT_SET_HERE
    if not role.task or isinstance(outcome, (str, Unchecked, NotSetHere)):
        return role
    absent = sentence(outcome["error"]) == sentence(prerequisite.absent_error)
    return role if absent else REQUIRED


def line(prerequisite: Prerequisite, role: Role, outcome: Outcome) -> str:
    """Return the printed line for one prerequisite, shown with ``role`` (see ``shown_role``).

    A waiting line reads "not created yet" and names the task, or says it was not checked when
    the database line failed.

    Args:
        prerequisite: The line's prerequisite, which gives its label.
        role: The role ``shown_role`` chose, which gives the mark and any suffix.
        outcome: What the prerequisite's check returned.

    Returns:
        The mark, the label, then the passed text, the waiting text, or the error and its fix.
    """
    label = f"{prerequisite.label}{role.suffix}"
    if isinstance(outcome, str):
        return f"{PASS} {label}: {outcome}."
    if role.task and isinstance(outcome, Unchecked):
        return f"{role.mark} {label}: not checked, because the database line failed."
    if role.task:
        return f"{role.mark} {label}: not created yet. You create this in {role.task}."
    problem = outcome.problem if isinstance(outcome, (Unchecked, NotSetHere)) else outcome
    return f"{role.mark} {label}: {sentence(problem['error'])} Fix: {problem['fix']}"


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


def summary(lab: int, missing: list[Role]) -> str:
    """Return the last line: not ready, or ready and what each kind of waiting or warning means.

    Args:
        lab: The lab the check is for.
        missing: The shown role of each line that is not ✅.

    Returns:
        "Not ready ..." when a role blocks; otherwise "Ready for Lab <n>." and one note for each
        kind of line shown: waiting, optional, or a setting this terminal does not have.
    """
    if any(role.blocks for role in missing):
        return f"Not ready for Lab {lab}. Fix each {FAIL} line, then run this check again."
    notes = [f"Ready for Lab {lab}."]
    if any(role.task for role in missing):
        notes.append(f"A {WAIT} line names what you create during Lab {lab}, so start without it.")
    if OPTIONAL in missing:
        notes.append(f"What a {WARN} line names is optional: Lab {lab} runs without it.")
    if NOT_SET_HERE in missing:
        notes.append(f"A {WARN} line names a setting this terminal does not have: its fix sets it.")
    return " ".join(notes)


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
        results = [(item, role, item.check(db)) for item, role in NEEDS[lab]]
    finally:
        if conn is not None:
            conn.close()
    shown = [(item, shown_role(item, role, outcome), outcome) for item, role, outcome in results]
    for item, role, outcome in shown:
        print(line(item, role, outcome))
    missing = [role for _, role, outcome in shown if not isinstance(outcome, str)]
    print(summary(lab, missing))
    return 1 if any(role.blocks for role in missing) else 0


if __name__ == "__main__":
    sys.exit(main())
