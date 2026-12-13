"""PostgreSQL connections for the labs, read from the PG* environment variables."""

import os

import psycopg
from pgvector.psycopg import register_vector

from workshop_common.redaction import redacted_error
from workshop_common.restart import RESTART_WITH, restart_with

NO_SETTINGS_ERROR = "PGHOST is not set, so the database settings are missing"
SETTINGS_FIX = restart_with("`source ~/.workshop/pg-env.sh`")
CONNECT_FIX = (
    "On the workshop box, check that the Aurora cluster is available, and reload the database "
    "settings: "
    + RESTART_WITH.format(command="`workshop-refresh-env`")
    + ". On a laptop, set PGHOST, PGPORT, PGUSER and PGPASSWORD for your database, as Set up "
    "once in the repository's README.md shows, then start it again the same way."
)


def connect(*, autocommit: bool = True) -> psycopg.Connection:
    """Open a connection from ``PGHOST``, ``PGPORT``, ``PGUSER`` and ``PGDATABASE``.

    libpq reads the password from ``PGPASSWORD`` when it is set, as on a laptop, and otherwise
    from ``~/.pgpass``, as on the workshop box. The connection uses ``sslmode=require`` unless
    ``PGSSLMODE`` is set (CI and local test databases have no TLS). The pgvector adapter is
    registered when the ``vector`` extension is installed; after a ``CREATE EXTENSION vector``
    on this connection, call ``pgvector.psycopg.register_vector`` once.

    Args:
        autocommit: Commit each statement on its own.

    Raises:
        RuntimeError: If ``PGHOST`` is not set.
    """
    if not os.environ.get("PGHOST"):
        raise RuntimeError(f"{NO_SETTINGS_ERROR}. {SETTINGS_FIX}")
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
    return {"error": NO_SETTINGS_ERROR, "fix": SETTINGS_FIX}


def checked_connect() -> tuple[psycopg.Connection | None, dict[str, str] | None]:
    """Open a connection, or say what a participant must fix first.

    Returns:
        ``(connection, None)``, or ``(None, {"error", "fix"})`` when ``PGHOST`` is not set or
        the database cannot be reached. The error hides the host, its address and the user
        (see ``redacted_error``).
    """
    problem = settings_problem()
    if problem:
        return None, problem
    try:
        return connect(), None
    except psycopg.OperationalError as error:
        error_text = f"could not connect to the database: {redacted_error(error)}"
        return None, {"error": error_text, "fix": CONNECT_FIX}


def table_exists(conn: psycopg.Connection, qualified_name: str) -> bool:
    """Return True when ``schema.table`` exists.

    Raises:
        ValueError: If ``qualified_name`` has no schema part.
    """
    if "." not in qualified_name:
        raise ValueError(f"expected schema.table, got {qualified_name!r}")
    return conn.execute("SELECT to_regclass(%s) IS NOT NULL", (qualified_name,)).fetchone()[0]
