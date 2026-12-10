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


@pytest.fixture
def load_lab_module():
    """Return a loader for a module in a lab directory (lab names have hyphens: not importable)."""
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent

    def load(lab: str, name: str):
        spec = importlib.util.spec_from_file_location(f"{lab}.{name}", root / lab / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load
