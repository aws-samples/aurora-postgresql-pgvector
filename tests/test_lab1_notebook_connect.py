"""Lab 1's notebook cells that connect show no login details when the connection fails."""

import json
from pathlib import Path

import pytest

NOTEBOOK = (
    Path(__file__).resolve().parent.parent
    / "01-pgvector-fundamentals"
    / "pgvector-fundamentals.ipynb"
)
CONNECTING_CELLS = ("e390a2a4", "2fec2016")
USER = "lab1_login_user"
PASSWORD = "lab1-secret-password"
HOST = "127.0.0.1"


def cell_source(cell_id: str) -> str:
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    [cell] = [found for found in cells if found["id"] == cell_id]
    return "".join(cell["source"])


@pytest.fixture
def unreachable_database(monkeypatch):
    """Point libpq at a port nothing listens on, with a user and password to look for."""
    for name, value in {
        "PGHOST": HOST,
        "PGPORT": "1",
        "PGUSER": USER,
        "PGPASSWORD": PASSWORD,
        "PGDATABASE": "postgres",
        "PGSSLMODE": "disable",
        "PGCONNECT_TIMEOUT": "2",
    }.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize("cell_id", CONNECTING_CELLS)
def test_a_failed_connection_shows_no_host_address_user_or_password(
    cell_id, unreachable_database, capsys
):
    shown = ""
    try:
        exec(compile(cell_source(cell_id), cell_id, "exec"), {})
    except BaseException as error:  # whatever the cell raises is what the participant reads
        shown = f"{type(error).__name__}: {error}"
        cause = error.__cause__ or error.__context__
        shown += f" {cause}" if cause else ""
    shown += capsys.readouterr().out

    assert "could not connect to the database" in shown
    for secret in (HOST, USER, PASSWORD):
        assert secret not in shown, secret
