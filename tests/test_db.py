"""Tests for workshop_common.db against a real PostgreSQL with pgvector."""

import psycopg
import pytest
from conftest import DB_HOST, LIBPQ_FAILURE, LIBPQ_FAILURE_SHOWN

from workshop_common import db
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


class _FailingConnection:
    def __init__(self):
        self.closed = False

    def execute(self, *args, **kwargs):
        raise psycopg.OperationalError("extension lookup failed")

    def close(self):
        self.closed = True


def test_connect_closes_the_connection_when_setup_fails(monkeypatch):
    failing = _FailingConnection()
    monkeypatch.setenv("PGHOST", "localhost")
    monkeypatch.setattr(psycopg, "connect", lambda **kwargs: failing)
    with pytest.raises(psycopg.OperationalError, match="extension lookup failed"):
        connect()
    assert failing.closed


def test_settings_problem_names_pg_env_when_pghost_is_unset(monkeypatch):
    monkeypatch.delenv("PGHOST", raising=False)

    assert db.settings_problem() == {
        "error": "PGHOST is not set, so the database settings are missing",
        "fix": (
            "In the terminal that started this command or app, stop it, run "
            "`source ~/.workshop/pg-env.sh`, then start it again."
        ),
    }


def test_connect_without_pghost_says_to_restart_after_loading_the_settings(monkeypatch):
    monkeypatch.delenv("PGHOST", raising=False)
    monkeypatch.setattr(db.psycopg, "connect", lambda **_: pytest.fail("connected"))

    with pytest.raises(RuntimeError) as failure:
        connect()

    assert str(failure.value) == (
        "PGHOST is not set, so the database settings are missing. In the terminal that started "
        "this command or app, stop it, run `source ~/.workshop/pg-env.sh`, then start it again."
    )


def test_settings_problem_is_none_when_pghost_is_set(monkeypatch):
    monkeypatch.setenv("PGHOST", "db.example")

    assert db.settings_problem() is None


def test_checked_connect_reports_missing_settings_without_connecting(monkeypatch):
    monkeypatch.delenv("PGHOST", raising=False)
    monkeypatch.setattr(db.psycopg, "connect", lambda **_: pytest.fail("connected"))

    conn, problem = db.checked_connect()

    assert conn is None and problem == db.settings_problem()


def test_checked_connect_turns_a_refused_connection_into_a_fix(monkeypatch):
    monkeypatch.setenv("PGHOST", "db.example")

    def refuse(**_):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(db.psycopg, "connect", refuse)

    conn, problem = db.checked_connect()

    assert conn is None
    assert problem == {
        "error": "could not connect to the database: connection refused",
        "fix": (
            "On the workshop box, check that the Aurora cluster is available, and reload the "
            "database settings: in the terminal that started this command or app, stop it, run "
            "`workshop-refresh-env`, then start it again. On a laptop, set PGHOST, PGPORT, PGUSER "
            "and PGPASSWORD for your database, as Set up once in the repository's README.md "
            "shows, then start it again the same way."
        ),
    }


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (LIBPQ_FAILURE, LIBPQ_FAILURE_SHOWN),
        (
            f"failed to resolve host '{DB_HOST}': [Errno 8] nodename nor servname provided, or "
            "not known",
            "failed to resolve host '<PGHOST>': [Errno 8] nodename nor servname provided, or not "
            "known",
        ),
        (
            f'could not translate host name "{DB_HOST}" to address: Name or service not known',
            'could not translate host name "<PGHOST>" to address: Name or service not known',
        ),
        (
            f'connection to server at "{DB_HOST}" (10.0.1.23), port 5432 failed: FATAL:  no '
            'pg_hba.conf entry for host "10.0.0.5", user "alice", database "postgres", no '
            "encryption",
            'connection to server at "<PGHOST>", port 5432 failed: FATAL:  no pg_hba.conf entry '
            'for host "<address>", user "<user>", database "postgres", no encryption',
        ),
        (
            'connection to server at "localhost" (::1), port 5432 failed: FATAL:  role "alice" '
            "does not exist",
            'connection to server at "<PGHOST>", port 5432 failed: FATAL:  role "<user>" does not '
            "exist",
        ),
        (
            f'connection to server at "{DB_HOST}" (10.0.1.23), port 5432 failed: FATAL:  role '
            '"alice" is not permitted to log in',
            'connection to server at "<PGHOST>", port 5432 failed: FATAL:  role "<user>" is not '
            "permitted to log in",
        ),
        (
            f'connection to server at "{DB_HOST}" (10.0.1.23), port 5432 failed: FATAL:  too many '
            'connections for role "alice"',
            'connection to server at "<PGHOST>", port 5432 failed: FATAL:  too many connections '
            'for role "<user>"',
        ),
        (
            f'connection to server at "{DB_HOST}" (10.0.1.23), port 5432 failed: server '
            'certificate for "*.cluster-abc.us-west-2.rds.amazonaws.com" (and 2 other names) does '
            f'not match host name "{DB_HOST}"',
            'connection to server at "<PGHOST>", port 5432 failed: server certificate for '
            '"<certificate name>" (and 2 other names) does not match host name "<PGHOST>"',
        ),
    ],
)
def test_a_connection_error_hides_the_host_its_address_and_the_user(monkeypatch, error, shown):
    monkeypatch.setenv("PGHOST", "workshop")

    def refuse(**_):
        raise psycopg.OperationalError(error)

    monkeypatch.setattr(db.psycopg, "connect", refuse)

    conn, problem = db.checked_connect()

    assert conn is None
    assert problem == {
        "error": f"could not connect to the database: {shown}",
        "fix": db.CONNECT_FIX,
    }
