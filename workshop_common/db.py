"""PostgreSQL connections for the labs, read from the PG* environment variables."""

import os

import psycopg
from pgvector.psycopg import register_vector

AGENT_TERMINAL = "the terminal that starts this agent"
SETTINGS_FIX = f"Run `source ~/.workshop/pg-env.sh` in {AGENT_TERMINAL}."
CONNECT_FIX = (
    "On the workshop box, run `workshop-refresh-env` to reload PGHOST, PGPORT, PGUSER and "
    "PGPASSWORD, then check that the Aurora cluster is available. On a laptop, set PGHOST, "
    "PGPORT, PGUSER and PGPASSWORD for your database, as Set up once in the repository's "
    "README.md shows."
)


def connect(*, autocommit: bool = True) -> psycopg.Connection:
    """Open a connection from ``PGHOST``, ``PGPORT``, ``PGUSER``, ``PGPASSWORD``, ``PGDATABASE``.

    The connection uses ``sslmode=require`` unless ``PGSSLMODE`` is set (CI and local test
    databases have no TLS). The pgvector adapter is registered when the ``vector`` extension
    is installed; after a ``CREATE EXTENSION vector`` on this connection, call
    ``pgvector.psycopg.register_vector`` once.

    Args:
        autocommit: Commit each statement on its own.

    Raises:
        RuntimeError: If ``PGHOST`` is not set.
    """
    if not os.environ.get("PGHOST"):
        raise RuntimeError(
            "PGHOST is not set. Run `source ~/.workshop/pg-env.sh` in this terminal to load "
            "the database connection settings."
        )
    conn = psycopg.connect(sslmode=os.environ.get("PGSSLMODE", "require"), autocommit=autocommit)
    try:
        installed = conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector'").fetchone()
        if installed:
            register_vector(conn)
        if not autocommit:
            conn.rollback()
    except BaseException:
        conn.close()
        raise
    return conn


def settings_problem() -> dict[str, str] | None:
    """Return the ``{"error", "fix"}`` a tool reports when ``PGHOST`` is not set, else None."""
    if os.environ.get("PGHOST"):
        return None
    return {"error": "PGHOST is not set, so the database settings are missing", "fix": SETTINGS_FIX}


def in_this_terminal(text: str) -> str:
    """Return ``text`` saying "this terminal" where it names the terminal that starts the agent.

    Labs 1 to 3 run their check and their scripts in the terminal that the fix is for.
    """
    return text.replace(AGENT_TERMINAL, "this terminal")


def checked_connect() -> tuple[psycopg.Connection | None, dict[str, str] | None]:
    """Open a connection, or say what a participant must fix first.

    Returns:
        ``(connection, None)``, or ``(None, {"error", "fix"})`` when ``PGHOST`` is not set or
        the database cannot be reached.
    """
    problem = settings_problem()
    if problem:
        return None, problem
    try:
        return connect(), None
    except psycopg.OperationalError as error:
        return None, {"error": f"could not connect to the database: {error}", "fix": CONNECT_FIX}


def table_exists(conn: psycopg.Connection, qualified_name: str) -> bool:
    """Return True when ``schema.table`` exists.

    Raises:
        ValueError: If ``qualified_name`` has no schema part.
    """
    if "." not in qualified_name:
        raise ValueError(f"expected schema.table, got {qualified_name!r}")
    return conn.execute("SELECT to_regclass(%s) IS NOT NULL", (qualified_name,)).fetchone()[0]
