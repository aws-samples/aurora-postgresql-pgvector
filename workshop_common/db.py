"""PostgreSQL connections for the labs, read from the PG* environment variables."""

import os

import psycopg
from pgvector.psycopg import register_vector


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


def table_exists(conn: psycopg.Connection, qualified_name: str) -> bool:
    """Return True when ``schema.table`` exists.

    Raises:
        ValueError: If ``qualified_name`` has no schema part.
    """
    if "." not in qualified_name:
        raise ValueError(f"expected schema.table, got {qualified_name!r}")
    return conn.execute("SELECT to_regclass(%s) IS NOT NULL", (qualified_name,)).fetchone()[0]
