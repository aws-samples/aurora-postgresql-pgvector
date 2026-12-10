"""Shared fixtures: a pgvector-enabled connection that skips when no database is configured."""

import os

import psycopg
import pytest

from workshop_common.db import connect

NEEDS_POSTGRES = "needs PostgreSQL: set PGHOST"


@pytest.fixture
def conn():
    """Yield an autocommit connection to the PG* database, or skip when PGHOST is unset."""
    if not os.environ.get("PGHOST"):
        pytest.skip(NEEDS_POSTGRES)
    ssl = {"sslmode": os.environ["PGSSLMODE"]} if "PGSSLMODE" in os.environ else {}
    with psycopg.connect(autocommit=True, **ssl) as bootstrap:
        bootstrap.execute("CREATE EXTENSION IF NOT EXISTS vector")
    with connect() as connection:
        yield connection
