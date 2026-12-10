"""Shared fixtures: a pgvector-enabled connection that skips when no database is configured."""

import os
import sys
from pathlib import Path

import fakeredis
import psycopg
import pytest
from valkey.exceptions import ResponseError

from workshop_common.db import connect

NEEDS_POSTGRES = "needs PostgreSQL: set PGHOST"
NEEDS_VALKEY = "needs Valkey with search: set VALKEY_HOST"
CROSSSLOT = "CROSSSLOT Keys in request don't hash to the same slot"


class ClusterLikeClient(fakeredis.FakeValkey):
    """A fakeredis client that refuses what ElastiCache Serverless refuses.

    The lab's keys hash to different slots, so a command or transaction that names more than
    one of them fails with CROSSSLOT on a cluster-mode endpoint.
    """

    def mget(self, keys, *args):
        raise ResponseError(CROSSSLOT)

    def delete(self, *names):
        if len(names) > 1:
            raise ResponseError(CROSSSLOT)
        return super().delete(*names)

    def pipeline(self, transaction=True, shard_hint=None):
        if transaction:
            raise ResponseError(CROSSSLOT)
        return super().pipeline(transaction=False, shard_hint=shard_hint)


@pytest.fixture
def cluster_like_client():
    """Return a fake Valkey that refuses multi-key commands and transactions."""
    return ClusterLikeClient()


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


@pytest.fixture
def wipe_valkey(load_lab_module):
    """Return a function that drops lab 5's search index and deletes its cache and session keys.

    A missing index is ignored using the lab's own ``MISSING_INDEX_MESSAGES``; any other error,
    such as an unknown ``FT.DROPINDEX`` command, is raised.
    """
    missing = load_lab_module("05-valkey-cache-memory", "cache").MISSING_INDEX_MESSAGES

    def wipe(client):
        try:
            client.execute_command("FT.DROPINDEX", "semantic_cache")
        except ResponseError as error:
            if not any(text in str(error).lower() for text in missing):
                raise
        for pattern in ("cache:*", "session:*"):
            for key in client.scan_iter(match=pattern):
                client.delete(key)

    return wipe


@pytest.fixture
def valkey_server(load_lab_module, wipe_valkey, monkeypatch):
    """Yield lab 5's cluster client for the Valkey in ``VALKEY_HOST`` with nothing stored.

    The server must run in cluster mode with the search module (CI starts one). TLS is off
    because that container has none; the lab's own constructor turns it on everywhere else.
    Skips when ``VALKEY_HOST`` is unset.
    """
    if not os.environ.get("VALKEY_HOST"):
        pytest.skip(NEEDS_VALKEY)
    lab_dir = Path(__file__).resolve().parent.parent / "05-valkey-cache-memory"
    monkeypatch.syspath_prepend(str(lab_dir))
    try:
        client = load_lab_module("05-valkey-cache-memory", "agent").valkey_client(tls=False)
    finally:
        sys.modules.pop("memory", None)
    wipe_valkey(client)
    yield client
    wipe_valkey(client)
    client.close()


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


STANDIN_LAKE_SQL = """
    DROP SCHEMA IF EXISTS lake CASCADE;
    CREATE SCHEMA lake;
    CREATE TABLE lake.order_lines (
        order_id    integer,
        customer_id integer,
        ordered_at  timestamptz,
        status      text,
        product_id  text,
        quantity    integer,
        unit_price  numeric(10, 2)
    );
"""


@pytest.fixture
def seed_lab4():
    """Return a function that seeds lab 4 locally, with a plain ``lake.order_lines`` table.

    Local PostgreSQL has no ``aurora_analytics`` (a foreign table cannot read Parquet), so a
    plain table with the foreign table's columns stands in for it, filled with the order lines
    before the cutoff. The history view is the one the real attach step creates.
    """

    def run(seed_module):
        with connect() as db:
            counts, lake_lines = seed_module.seed(db)
            db.execute(STANDIN_LAKE_SQL)
            with db.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO lake.order_lines VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    lake_lines,
                )
            seed_module.create_history_view(db)
        return counts, lake_lines

    return run
