"""Create the least-privilege ``mcp_reader`` database role the lab 4 MCP server logs in as.

Run from the repository root, after `source ~/.workshop/pg-env.sh` and `seed_orders.py`:

    uv run python 04-mcp-data-agent/setup_reader.py

You run it as the database administrator (the PG* variables). The password comes from the
Secrets Manager secret in ``MCP_READER_SECRET_ARN`` (the secret holds ``username`` and
``password``), so it is never typed, printed or stored in a file. Running the script again sets
the password from the secret and the grants to the same state. An administrator who is not a
superuser, as on Aurora, can run it again too.

The role can log in and nothing else: no superuser, create-database or create-role right,
read-only transactions by default, a 10 second statement timeout, ``USAGE`` on the ``analytics``
schema and ``SELECT`` on its six Lab 4 views (``lake.ANALYTICS_VIEWS``), never on any other
view there.

Before it changes anything, the script checks that the six views exist and what an existing role
can really do (``reader_rights_problems``): elevated attributes, role memberships, grants to the
role anywhere, and rights on Lab 4's tables through ``PUBLIC`` or a membership. When the role
holds more than Lab 4 gives it, the script changes nothing, not even the password, and prints
each right with the statement that removes it: one the PG* user can run, or one that names the
role that must run it, such as the grantor of a grant. It never revokes those rights itself,
because another application may rely on them. The same check runs again before the transaction
commits, so a new role that would read Lab 4's tables through an existing grant to ``PUBLIC`` is
not created either.
"""

import json
import os
import re
import sys

import boto3
import psycopg
from botocore.exceptions import BotoCoreError, ClientError
from psycopg import sql

from workshop_common.db import connect
from workshop_common.lake import ANALYTICS_VIEWS
from workshop_common.redaction import redacted_error
from workshop_common.restart import REFRESH_SETTINGS, restart_with
from workshop_common.tools.analytics import (
    READER_ROLE,
    missing_views,
    reader_rights_problems,
)

ROLE = READER_ROLE
STATEMENT_TIMEOUT = "10s"
SECRET_ARN = re.compile(r"^arn:aws[\w-]*:secretsmanager:(?P<region>[a-z0-9-]+):\d{12}:secret:.+$")
SEED_FIX = "Run `uv run python 04-mcp-data-agent/seed_orders.py` first; it creates the views."
SECRET_SOURCE = (
    "The workshop stack creates the secret, and `workshop-refresh-env` writes its ARN to "
    "~/.workshop/pg-env.sh. "
    + restart_with(REFRESH_SETTINGS)
    + " Your role needs secretsmanager:GetSecretValue on the secret."
)
SECRET_FIX = f"Check MCP_READER_SECRET_ARN. {SECRET_SOURCE}"
NOT_A_SECRET_ARN = (
    "MCP_READER_SECRET_ARN does not look like a Secrets Manager secret ARN "
    "(arn:aws:secretsmanager:<region>:<account>:secret:<name>). The usual mistakes are a secret "
    "name instead of its ARN, or a stray `=` before `arn:`."
)
OPTIONS = sql.SQL("LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE")
# Only a superuser may name SUPERUSER in ALTER ROLE, and Aurora's master user is not one. The
# rights check refuses a superuser reader before this runs, so the role ends with OPTIONS either
# way.
UPDATE_OPTIONS = sql.SQL("LOGIN NOCREATEDB NOCREATEROLE")
EXISTING_ROLE_UNSAFE = (
    f"Nothing was changed. The role {ROLE} already exists and has rights that Lab 4 does not "
    "give it. Lab 4's reader may read only the six analytics views, so the script stops instead "
    "of reusing the role:"
)
NEW_ROLE_UNSAFE = (
    f"Nothing was changed. A new {ROLE} role would get rights that Lab 4 does not give it, "
    "through grants that already exist:"
)
REMOVE_AND_RERUN = (
    "Run each SQL line with psql as the PG* user, in the order shown, then run {rerun}. Where a "
    'right says "Run the next line as" another role, that role runs its line instead. The Lab 4 '
    "scripts never remove these rights themselves, because another application may rely on them."
)
RERUN_SETUP = "this script again"


def fail(message: str) -> None:
    """Print ``message`` and exit with status 1."""
    print(message)
    sys.exit(1)


def read_password(client, secret_arn: str) -> str:
    """Return the password in the secret, after checking that it is for ``mcp_reader``."""
    try:
        secret = json.loads(client.get_secret_value(SecretId=secret_arn)["SecretString"])
    except (BotoCoreError, ClientError, KeyError, ValueError) as error:
        fail(f"Could not read the secret {secret_arn}: {error}\n{SECRET_FIX}")
    if not isinstance(secret, dict) or secret.get("username") != ROLE or not secret.get("password"):
        fail(f"The secret must hold username {ROLE!r} and a password. {SECRET_FIX}")
    return secret["password"]


class UnsafeReaderError(Exception):
    """The reader role holds rights beyond Lab 4's grants; ``problems`` lists each with its fix."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__(f"{len(problems)} unexpected rights")
        self.problems = problems


def bullet(problem: str) -> str:
    """Return a problem as a list item, with its SQL line, if any, indented under it."""
    return "- " + problem.replace("\n", "\n  ")


def unsafe_message(intro: str, problems: list[str], rerun: str = RERUN_SETUP) -> str:
    """Return ``intro``, each problem with its SQL line, then how to run them and what next."""
    lines = [intro, *(bullet(problem) for problem in problems)]
    return "\n".join([*lines, REMOVE_AND_RERUN.format(rerun=rerun)])


def views_problem(conn: psycopg.Connection) -> str | None:
    """Return what to do when any of the six analytics views is missing, else None."""
    missing = missing_views(conn)
    if not missing:
        return None
    if len(missing) == len(ANALYTICS_VIEWS):
        return f"The analytics views do not exist yet. {SEED_FIX}"
    return f"These analytics views are missing: {', '.join(missing)}. {SEED_FIX}"


def set_password_and_options(conn: psycopg.Connection, password: str) -> str:
    """Create the role or update it, and return ``"created"`` or ``"updated"``.

    An update leaves out ``NOSUPERUSER`` (``UPDATE_OPTIONS``), so an administrator who is not a
    superuser, such as Aurora's master user, can run the script again. libpq hashes the password
    with SCRAM on the client, so the clear text never appears in a statement, in the server log
    or in the output.
    """
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (ROLE,)).fetchone()
    verifier = conn.pgconn.encrypt_password(password.encode(), ROLE.encode()).decode()
    verb = sql.SQL("ALTER ROLE" if exists else "CREATE ROLE")
    options = UPDATE_OPTIONS if exists else OPTIONS
    conn.execute(
        sql.SQL("{verb} {role} {options} PASSWORD {verifier}").format(
            verb=verb, role=sql.Identifier(ROLE), options=options, verifier=sql.Literal(verifier)
        )
    )
    return "updated" if exists else "created"


def grant_view_access(conn: psycopg.Connection) -> list[str]:
    """Grant ``USAGE`` on ``analytics`` and ``SELECT`` on the six views; return the statements.

    This is the whole of the role's data access: the views in ``ANALYTICS_VIEWS``, never another
    view in the schema. ``seed_orders.py`` calls it too, because recreating the views drops
    their grants.
    """
    role = sql.Identifier(ROLE)
    statements = [
        (
            sql.SQL("GRANT USAGE ON SCHEMA analytics TO {role}").format(role=role),
            f"GRANT USAGE ON SCHEMA analytics TO {ROLE}",
        )
    ]
    for view in ANALYTICS_VIEWS:
        grant = sql.SQL("GRANT SELECT ON analytics.{view} TO {role}")
        statements.append(
            (
                grant.format(view=sql.Identifier(view), role=role),
                f"GRANT SELECT ON analytics.{view} TO {ROLE}",
            )
        )
    for statement, _ in statements:
        conn.execute(statement)
    return [text for _, text in statements]


def apply_grants(conn: psycopg.Connection) -> list[str]:
    """Set the role's defaults and grants, and return each statement as text for printing."""
    role = sql.Identifier(ROLE)
    timeout = sql.Literal(STATEMENT_TIMEOUT)
    statements = [
        (
            sql.SQL("ALTER ROLE {role} SET default_transaction_read_only = on").format(role=role),
            f"ALTER ROLE {ROLE} SET default_transaction_read_only = on",
        ),
        (
            sql.SQL("ALTER ROLE {role} SET statement_timeout = {value}").format(
                role=role, value=timeout
            ),
            f"ALTER ROLE {ROLE} SET statement_timeout = '{STATEMENT_TIMEOUT}'",
        ),
    ]
    for statement, _ in statements:
        conn.execute(statement)
    return [text for _, text in statements] + grant_view_access(conn)


def configure(conn: psycopg.Connection, password: str) -> tuple[str, list[str]]:
    """Check the views and the role, then set the role up in one transaction; or exit 1.

    An existing role is checked before anything changes. The check runs again inside the
    transaction, after the grants, and a failure there rolls everything back, a new role included.

    Returns:
        ``"created"`` or ``"updated"``, and each statement that ran, as text.
    """
    problem = views_problem(conn)
    if problem:
        fail(problem)
    problems = reader_rights_problems(conn)
    if problems:
        fail(unsafe_message(EXISTING_ROLE_UNSAFE, problems))
    try:
        with conn.transaction():
            outcome = set_password_and_options(conn, password)
            statements = apply_grants(conn)
            problems = reader_rights_problems(conn)
            if problems:
                raise UnsafeReaderError(problems)
    except UnsafeReaderError as error:
        intro = NEW_ROLE_UNSAFE if outcome == "created" else EXISTING_ROLE_UNSAFE
        fail(unsafe_message(intro, error.problems))
    return outcome, statements


def secrets_client_for(secret_arn: str):
    """Return a Secrets Manager client for the Region in the secret's ARN.

    A value that is not an ARN is never printed: it may be the secret itself, pasted by mistake.
    """
    match = SECRET_ARN.match(secret_arn)
    if not match:
        fail(f"{NOT_A_SECRET_ARN}\n{SECRET_SOURCE}")
    return boto3.client("secretsmanager", region_name=match["region"])


def main(secrets_client=None, secret_arn: str | None = None) -> None:
    """Create or update ``mcp_reader`` from the secret and print each grant.

    Args:
        secrets_client: A Secrets Manager client; built from the secret's Region when omitted.
        secret_arn: The secret's ARN; ``MCP_READER_SECRET_ARN`` when omitted.
    """
    secret_arn = secret_arn or os.environ.get("MCP_READER_SECRET_ARN", "")
    if not secret_arn:
        fail(f"MCP_READER_SECRET_ARN is not set. {SECRET_SOURCE}")
    password = read_password(secrets_client or secrets_client_for(secret_arn), secret_arn)
    try:
        conn = connect()
    except (RuntimeError, psycopg.OperationalError) as error:
        fail(f"Could not connect to the database: {redacted_error(error)}")
    with conn:
        outcome, statements = configure(conn, password)
    print(f"Role {ROLE} {outcome}: {OPTIONS.as_string()}, password from the secret")
    for statement in statements:
        print(statement)


if __name__ == "__main__":
    main()
