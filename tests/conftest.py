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


CATALOG_DATABASE = "mcp_lab_test"
CATALOG_CATEGORIES = ("Electronics", "Home & Kitchen", "Toys & Games", "Books")


@pytest.fixture
def catalog_db(conn, monkeypatch):
    """Create a scratch database holding lab 1's ``products`` table and point ``PGDATABASE`` at it.

    The table has lab 1's columns, including the ``embedding`` vector and the generated
    ``search_vector``, with 24 products over four categories (one with a missing price).
    """
    conn.execute(f"DROP DATABASE IF EXISTS {CATALOG_DATABASE} WITH (FORCE)")
    conn.execute(f"CREATE DATABASE {CATALOG_DATABASE}")
    monkeypatch.setenv("PGDATABASE", CATALOG_DATABASE)
    ssl = {"sslmode": os.environ["PGSSLMODE"]} if "PGSSLMODE" in os.environ else {}
    with psycopg.connect(autocommit=True, **ssl) as db:
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute(
            """
            CREATE TABLE products (
                id text PRIMARY KEY, product_name text NOT NULL, category text NOT NULL,
                category_path text, price numeric(10, 2), description text,
                specification text, image_url text, product_url text,
                embedding vector(1024) NOT NULL,
                search_vector tsvector GENERATED ALWAYS AS (
                    to_tsvector('english', coalesce(product_name, ''))
                ) STORED
            )
            """
        )
        zeros = "[" + ",".join(["0"] * 1024) + "]"
        for number in range(24):
            category = CATALOG_CATEGORIES[number % len(CATALOG_CATEGORIES)]
            price = None if number == 5 else 10 + number * 7.5
            db.execute(
                "INSERT INTO products (id, product_name, category, price, embedding) "
                "VALUES (%s, %s, %s, %s, %s::vector)",
                (f"P{number:03d}", f"Product {number}", category, price, zeros),
            )
    try:
        yield
    finally:
        conn.execute(f"DROP DATABASE IF EXISTS {CATALOG_DATABASE} WITH (FORCE)")
