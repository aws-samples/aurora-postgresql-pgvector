"""Tests for workshop_common.db against a real PostgreSQL with pgvector."""

import pytest

from workshop_common.db import connect, table_exists


@pytest.fixture
def scratch_table(conn):
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute("DROP TABLE IF EXISTS public.workshop_db_test")
    conn.execute("CREATE TABLE public.workshop_db_test (id int, embedding vector(3))")
    yield "public.workshop_db_test"
    conn.execute("DROP TABLE IF EXISTS public.workshop_db_test")


def test_connect_round_trips_a_vector(conn, scratch_table):
    conn.execute(f"INSERT INTO {scratch_table} VALUES (%s, %s)", (1, [0.1, 0.2, 0.3]))
    row = conn.execute(f"SELECT embedding FROM {scratch_table}").fetchone()
    assert row[0].to_list() == pytest.approx([0.1, 0.2, 0.3])


def test_table_exists_true_for_created_table_false_for_missing(conn, scratch_table):
    assert table_exists(conn, scratch_table) is True
    assert table_exists(conn, "public.missing") is False


def test_table_exists_requires_a_qualified_name(conn):
    with pytest.raises(ValueError, match="schema.table"):
        table_exists(conn, "missing")


def test_connect_can_disable_autocommit(conn, scratch_table):
    with connect(autocommit=False) as other:
        other.execute(f"INSERT INTO {scratch_table} VALUES (1, '[1,2,3]')")
        assert conn.execute(f"SELECT count(*) FROM {scratch_table}").fetchone()[0] == 0
        other.rollback()


def test_connect_without_pghost_fails_with_a_clear_message(monkeypatch):
    monkeypatch.delenv("PGHOST", raising=False)
    with pytest.raises(RuntimeError, match="PGHOST"):
        connect()

