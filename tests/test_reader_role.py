"""Tests for the lab 4 reader role: least privilege, set up from a Secrets Manager secret."""

import json
import os
from pathlib import Path

import boto3
import psycopg
import pytest
from botocore.stub import Stubber

from workshop_common.db import connect

LAB = "04-mcp-data-agent"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB
SECRET_ARN = "arn:aws:secretsmanager:us-west-2:123456789012:secret:apgpg-mcp-reader-AbCdEf"
SECRET_SOURCE = (
    "The workshop stack creates the secret, and `workshop-refresh-env` writes its ARN to "
    "~/.workshop/pg-env.sh. In the terminal that started this command or app, stop it, run "
    "`workshop-refresh-env` and `source ~/.workshop/pg-env.sh`, then start it again. Your role "
    "needs secretsmanager:GetSecretValue on the secret."
)
VIEWS = ["customers", "order_items", "order_lines", "order_lines_history", "orders", "products"]
FIRST_COLUMN = {
    "customers": "customer_id",
    "order_items": "order_id",
    "order_lines": "order_id",
    "order_lines_history": "order_id",
    "orders": "order_id",
    "products": "id",
}


@pytest.fixture
def modules(load_lab_module, monkeypatch):
    monkeypatch.syspath_prepend(str(LAB_DIR))
    return load_lab_module(LAB, "seed_orders"), load_lab_module(LAB, "setup_reader")


def secrets_client(password: str, *, username: str = "mcp_reader"):
    """Return a Secrets Manager client stubbed to hold one secret, plus its Stubber."""
    client = boto3.client(
        "secretsmanager",
        region_name="us-west-2",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    stubber = Stubber(client)
    stubber.add_response(
        "get_secret_value",
        {
            "ARN": SECRET_ARN,
            "SecretString": json.dumps({"username": username, "password": password}),
        },
        {"SecretId": SECRET_ARN},
    )
    stubber.activate()
    return client


def run_setup(setup_reader, password: str, **kwargs) -> None:
    setup_reader.main(secrets_client(password, **kwargs), SECRET_ARN)


def reader_connection(password: str) -> psycopg.Connection:
    """Log in as mcp_reader with a real password, on the same server as the tests."""
    return psycopg.connect(
        user="mcp_reader",
        password=password,
        sslmode=os.environ.get("PGSSLMODE", "require"),
        autocommit=True,
    )


@pytest.fixture
def reader(modules, owned_reader_role, seed_lab4):
    seed, setup_reader = modules
    seed_lab4(seed)
    run_setup(setup_reader, "first-test-password")
    with reader_connection("first-test-password") as connection:
        yield connection


def test_the_reader_selects_from_the_analytics_views(reader):
    assert reader.execute("SELECT count(*) FROM analytics.orders").fetchone()[0] > 5000
    assert reader.execute("SELECT count(*) FROM analytics.products").fetchone()[0] == 24
    top = reader.execute(
        "SELECT category FROM analytics.order_lines WHERE status <> 'cancelled' "
        "GROUP BY category ORDER BY sum(line_revenue) DESC LIMIT 3"
    ).fetchall()
    assert len(top) == 3


@pytest.mark.parametrize("table", ["shop.orders", "shop.customers", "public.products"])
def test_the_reader_cannot_read_the_base_tables(reader, table):
    with pytest.raises(psycopg.errors.InsufficientPrivilege, match="permission denied"):
        reader.execute(f"SELECT * FROM {table} LIMIT 1")


@pytest.mark.parametrize("view", VIEWS)
def test_the_reader_cannot_change_any_view(reader, view):
    column = FIRST_COLUMN[view]
    for statement in (
        f"INSERT INTO analytics.{view} DEFAULT VALUES",
        f"UPDATE analytics.{view} SET {column} = {column}",
        f"DELETE FROM analytics.{view}",
    ):
        with pytest.raises(
            psycopg.errors.Error, match="permission denied|cannot (insert|update|delete)"
        ):
            reader.execute(statement)


def test_the_role_defaults_are_read_only_with_a_10_second_timeout(reader):
    assert reader.execute("SHOW default_transaction_read_only").fetchone()[0] == "on"
    assert reader.execute("SHOW statement_timeout").fetchone()[0] == "10s"
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        reader.execute("CREATE TEMP TABLE scratch (x int)")


def test_the_role_has_no_elevated_attributes(reader):
    with connect() as admin:
        flags = admin.execute(
            "SELECT rolsuper, rolcreatedb, rolcreaterole, rolcanlogin, rolbypassrls "
            "FROM pg_roles WHERE rolname = 'mcp_reader'"
        ).fetchone()
        usable = admin.execute(
            "SELECT has_schema_privilege('mcp_reader', 'analytics', 'CREATE'), "
            "has_schema_privilege('mcp_reader', 'shop', 'USAGE')"
        ).fetchone()

    assert flags == (False, False, False, True, False)
    assert usable == (False, False)


def test_running_it_again_updates_the_password_and_keeps_the_grants(modules, reader):
    _, setup_reader = modules

    run_setup(setup_reader, "second-test-password")

    with pytest.raises(psycopg.OperationalError):
        reader_connection("first-test-password")
    with reader_connection("second-test-password") as again:
        assert again.execute("SELECT count(*) FROM analytics.customers").fetchone()[0] == 2000
    with connect() as admin:
        granted = admin.execute(
            "SELECT count(*) FROM information_schema.role_table_grants "
            "WHERE grantee = 'mcp_reader' AND table_schema = 'analytics' "
            "AND privilege_type = 'SELECT'"
        ).fetchone()[0]
        other = admin.execute(
            "SELECT count(*) FROM information_schema.role_table_grants "
            "WHERE grantee = 'mcp_reader' AND NOT (table_schema = 'analytics' "
            "AND privilege_type = 'SELECT')"
        ).fetchone()[0]
    assert granted == len(VIEWS)
    assert other == 0


def test_each_grant_is_printed_and_the_password_never_is(
    modules, owned_reader_role, seed_lab4, capsys
):
    seed, setup_reader = modules
    seed_lab4(seed)
    capsys.readouterr()

    run_setup(setup_reader, "a-very-secret-value")
    captured = capsys.readouterr()

    assert "a-very-secret-value" not in captured.out + captured.err
    assert "GRANT USAGE ON SCHEMA analytics" in captured.out
    for view in VIEWS:
        assert f"GRANT SELECT ON analytics.{view}" in captured.out


def test_without_the_analytics_views_it_says_to_seed_first_and_exits_1(modules, catalog_db, capsys):
    _, setup_reader = modules

    with pytest.raises(SystemExit) as stop:
        run_setup(setup_reader, "pw")

    assert stop.value.code == 1
    assert "seed_orders.py" in capsys.readouterr().out


def test_without_the_secret_variable_it_names_where_the_secret_comes_from(
    modules, monkeypatch, capsys
):
    _, setup_reader = modules
    monkeypatch.delenv("MCP_READER_SECRET_ARN", raising=False)

    with pytest.raises(SystemExit) as stop:
        setup_reader.main()

    assert stop.value.code == 1
    assert capsys.readouterr().out.strip() == f"MCP_READER_SECRET_ARN is not set. {SECRET_SOURCE}"


NOT_SECRET_ARNS = {
    "the secret itself": "{sentinel}",
    "the secret's JSON": '{{"username": "mcp_reader", "password": "{sentinel}"}}',
    "a secret name": "apgpg-mcp-reader-{sentinel}",
    "a stray =": "=arn:aws:secretsmanager:us-west-2:123456789012:secret:{sentinel}",
}


@pytest.mark.parametrize("value", NOT_SECRET_ARNS.values(), ids=NOT_SECRET_ARNS)
def test_a_variable_that_is_not_a_secret_arn_exits_1_and_is_never_printed(
    modules, monkeypatch, capsys, value
):
    _, setup_reader = modules
    sentinel = "do-not-print-9f3a"
    monkeypatch.setenv("MCP_READER_SECRET_ARN", value.format(sentinel=sentinel))

    with pytest.raises(SystemExit) as stop:
        setup_reader.main()

    captured = capsys.readouterr()
    assert stop.value.code == 1
    assert sentinel not in captured.out + captured.err
    for hint in (
        "MCP_READER_SECRET_ARN does not look like a Secrets Manager secret ARN",
        "(arn:aws:secretsmanager:<region>:<account>:secret:<name>)",
        "a secret name instead of its ARN",
        "a stray `=`",
    ):
        assert hint in captured.out
    assert captured.out.endswith(f"\n{SECRET_SOURCE}\n")
    assert captured.out.count("MCP_READER_SECRET_ARN") == 1


UNUSABLE_SECRETS = {
    "access denied": {"error": "AccessDeniedException"},
    "not found": {"error": "ResourceNotFoundException"},
    "plain text": {"SecretString": "{password}"},
    "cut-off JSON": {"SecretString": '{{"username": "mcp_reader", "password": "{password}'},
    "JSON string": {"SecretString": '"{password}"'},
    "JSON list": {"SecretString": '["mcp_reader", "{password}"]'},
    "binary only": {"SecretBinary": "{password}"},
    "another user": {"SecretString": '{{"username": "postgres", "password": "{password}"}}'},
}


@pytest.mark.parametrize("secret", UNUSABLE_SECRETS.values(), ids=UNUSABLE_SECRETS)
def test_a_secret_it_cannot_use_exits_1_and_never_prints_the_password(modules, capsys, secret):
    _, setup_reader = modules
    password = "do-not-print-9f3a"
    client = boto3.client(
        "secretsmanager",
        region_name="us-west-2",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    stubber = Stubber(client)
    if "error" in secret:
        stubber.add_client_error("get_secret_value", service_error_code=secret["error"])
    else:
        response = {name: value.format(password=password) for name, value in secret.items()}
        stubber.add_response("get_secret_value", {"ARN": SECRET_ARN, **response})
    stubber.activate()

    with pytest.raises(SystemExit) as stop:
        setup_reader.read_password(client, SECRET_ARN)

    captured = capsys.readouterr()
    assert stop.value.code == 1
    assert password not in captured.out + captured.err
    assert captured.out.count("MCP_READER_SECRET_ARN") == 1
    assert captured.out.endswith(f"Check MCP_READER_SECRET_ARN. {SECRET_SOURCE}\n")


def test_a_secret_for_another_user_is_refused(modules, catalog_db, seed_lab4, capsys):
    seed, setup_reader = modules
    seed_lab4(seed)

    with pytest.raises(SystemExit) as stop:
        run_setup(setup_reader, "pw", username="postgres")

    assert stop.value.code == 1
    assert "mcp_reader" in capsys.readouterr().out


def test_seeding_again_gives_the_reader_its_view_grants_back(
    modules, reader, seed_lab4, capsys
):
    seed, _ = modules
    capsys.readouterr()

    counts, lake_lines = seed_lab4(seed)
    with connect() as admin:
        grants_given = seed.regrant_reader(admin)
    seed.report(counts, 1, len(lake_lines), grants_given)

    printed = capsys.readouterr().out
    assert "GRANT USAGE ON SCHEMA analytics TO mcp_reader" in printed
    for view in VIEWS:
        assert f"GRANT SELECT ON analytics.{view} TO mcp_reader" in printed
    assert "first-test-password" not in printed
    assert reader.execute("SELECT count(*) FROM analytics.orders").fetchone()[0] == (
        counts["orders"]
    )
    history = reader.execute("SELECT count(*) FROM analytics.order_lines_history").fetchone()[0]
    assert history == len(lake_lines)
    with pytest.raises(psycopg.errors.InsufficientPrivilege, match="permission denied"):
        reader.execute("SELECT * FROM shop.orders LIMIT 1")
    with reader_connection("first-test-password"):
        pass
    with connect() as admin:
        grants = admin.execute(
            "SELECT table_schema, table_name, privilege_type FROM information_schema."
            "role_table_grants WHERE grantee = 'mcp_reader' ORDER BY 1, 2, 3"
        ).fetchall()
    assert grants == [("analytics", view, "SELECT") for view in VIEWS]


def test_seeding_without_the_reader_role_points_to_setup_reader(
    modules, owned_reader_role, seed_lab4, capsys
):
    seed, _ = modules
    counts, lake_lines = seed_lab4(seed)

    with connect() as admin:
        grants = seed.regrant_reader(admin)
    seed.report(counts, 1, len(lake_lines), grants)

    printed = capsys.readouterr().out
    assert "mcp_reader does not exist yet: setup_reader.py is the next step" in printed
    assert "GRANT" not in printed


def test_the_reader_reads_the_history_view_but_not_the_lake_table(reader):
    rows = reader.execute(
        "SELECT status, sum(quantity * unit_price) FROM analytics.order_lines_history "
        "WHERE ordered_at < '2026-01-01' GROUP BY status"
    ).fetchall()

    assert {row[0] for row in rows} == {"delivered", "cancelled", "returned"}
    with pytest.raises(psycopg.errors.InsufficientPrivilege, match="permission denied"):
        reader.execute("SELECT * FROM lake.order_lines LIMIT 1")
    with pytest.raises(psycopg.errors.InsufficientPrivilege, match="permission denied"):
        reader.execute("SELECT count(*) FROM lake.order_lines")


def test_the_reader_has_nothing_on_the_lake_schema(reader):
    with connect() as admin:
        privileges = admin.execute(
            "SELECT has_schema_privilege('mcp_reader', 'lake', 'USAGE'), "
            "has_table_privilege('mcp_reader', 'lake.order_lines', 'SELECT'), "
            "(SELECT count(*) FROM information_schema.role_table_grants "
            " WHERE grantee = 'mcp_reader' AND table_schema = 'lake')"
        ).fetchone()

    assert privileges == (False, False, 0)


def test_one_query_unions_live_orders_with_the_history_through_the_views(reader):
    total = reader.execute(
        "SELECT count(*) FROM (SELECT o.order_id, o.ordered_at FROM analytics.orders o "
        "UNION ALL SELECT order_id, ordered_at FROM analytics.order_lines_history) u"
    ).fetchone()[0]

    assert total > 20000


def reader_exists() -> bool:
    with connect() as admin:
        return admin.execute(
            "SELECT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'mcp_reader')"
        ).fetchone()[0]


def someone_elses_reader() -> None:
    """Create ``mcp_reader`` as if it were already on the cluster, or skip if it really is."""
    if reader_exists():
        pytest.skip("mcp_reader already exists on this cluster, so this test cannot stand one in")
    with connect() as admin:
        admin.execute("CREATE ROLE mcp_reader")


def drop_the_stand_in() -> None:
    assert reader_exists(), "a fixture dropped a mcp_reader role it did not create"
    with connect() as admin:
        admin.execute("DROP ROLE mcp_reader")


def test_a_test_that_owns_the_reader_skips_when_the_role_already_exists(catalog_db, request):
    someone_elses_reader()
    request.addfinalizer(drop_the_stand_in)

    with pytest.raises(pytest.skip.Exception, match="already exists on this cluster"):
        request.getfixturevalue("owned_reader_role")

    assert reader_exists()


def test_a_test_that_needs_no_reader_skips_and_keeps_one_it_did_not_create(
    catalog_db, request
):
    someone_elses_reader()
    request.addfinalizer(drop_the_stand_in)

    with pytest.raises(pytest.skip.Exception) as skipped:
        request.getfixturevalue("absent_reader_role")

    assert str(skipped.value) == (
        "mcp_reader already exists on this cluster. This test checks the line for a missing "
        "role, so it needs the role absent. It does not create or drop the role."
    )
    assert reader_exists()


def test_a_test_that_only_needs_the_reader_keeps_one_it_did_not_create(catalog_db, request):
    someone_elses_reader()
    request.addfinalizer(drop_the_stand_in)

    request.getfixturevalue("reader_role")

    assert reader_exists()
