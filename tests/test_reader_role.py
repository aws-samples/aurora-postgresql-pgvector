"""Tests for the lab 4 reader role: least privilege, set up from a Secrets Manager secret."""

import json
import os
import re
from pathlib import Path

import boto3
import psycopg
import pytest
from botocore.stub import Stubber
from conftest import AURORA_ADMIN, CATALOG_DATABASE, LIBPQ_FAILURE, LIBPQ_FAILURE_SHOWN

from workshop_common.db import connect
from workshop_common.lake import ANALYTICS_VIEWS
from workshop_common.tools import analytics

LAB = "04-mcp-data-agent"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB
SECRET_ARN = "arn:aws:secretsmanager:us-west-2:123456789012:secret:apgpg-mcp-reader-AbCdEf"
SECRET_SOURCE = (
    "The workshop stack creates the secret, and `workshop-refresh-env` writes its ARN to "
    "~/.workshop/pg-env.sh. In the terminal that started this command or app, stop it, run "
    "`workshop-refresh-env` and `source ~/.workshop/pg-env.sh`, then start it again. Your role "
    "needs secretsmanager:GetSecretValue on the secret."
)
VIEWS = sorted(ANALYTICS_VIEWS)
# The PG* user the tests start as, a superuser; the Aurora-shaped admin tests switch PG* away.
SUPERUSER = os.environ.get("PGUSER", "postgres")
SUPERUSER_PASSWORD = os.environ.get("PGPASSWORD", "")
FIRST_COLUMN = dict.fromkeys(VIEWS, "order_id") | {"customers": "customer_id", "products": "id"}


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


def test_a_failed_connection_hides_the_host_its_address_and_the_user(
    modules, monkeypatch, capsys
):
    _, setup_reader = modules

    def refuse():
        raise psycopg.OperationalError(LIBPQ_FAILURE)

    monkeypatch.setattr(setup_reader, "connect", refuse)

    with pytest.raises(SystemExit) as stop:
        run_setup(setup_reader, "first-test-password")

    assert stop.value.code == 1
    assert capsys.readouterr().out == f"Could not connect to the database: {LIBPQ_FAILURE_SHOWN}\n"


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


# Reruns that reuse a role: the script checks the role's real privileges before it changes
# anything, and stops when the role holds more than Lab 4 gives it.

READER_STATE_SQL = """
    SELECT a.rolpassword, a.rolsuper, a.rolcreatedb, a.rolcreaterole, a.rolreplication,
           a.rolbypassrls, a.rolcanlogin,
           (SELECT array_agg(m.roleid::regrole::text ORDER BY 1)
            FROM pg_auth_members m WHERE m.member = a.oid),
           (SELECT array_agg(format('%s.%s:%s', g.table_schema, g.table_name, g.privilege_type)
                             ORDER BY 1)
            FROM information_schema.role_table_grants g WHERE g.grantee = a.rolname),
           (SELECT array_agg(format('%s.%s.%s:%s', p.table_schema, p.table_name, p.column_name,
                                    p.privilege_type) ORDER BY 1)
            FROM information_schema.column_privileges p WHERE p.grantee = a.rolname),
           (SELECT array_agg(s.nspname ORDER BY 1) FROM pg_namespace s
            WHERE has_schema_privilege(a.oid, s.oid, 'USAGE') AND s.nspname NOT LIKE 'pg_%'
              AND s.nspname <> 'information_schema')
    FROM pg_authid a WHERE a.rolname = 'mcp_reader'
"""
PROTECTED = ["shop.orders", "shop.customers", "shop.order_items", "public.products",
             "lake.order_lines"]


def reader_state() -> tuple | None:
    """Return the reader's password hash, attributes, memberships and grants, or None."""
    with connect() as admin:
        return admin.execute(READER_STATE_SQL).fetchone()


def admin_run(*statements: str) -> None:
    with connect() as admin:
        for statement in statements:
            admin.execute(statement)


def privilege(table: str, kind: str = "SELECT") -> bool:
    with connect() as admin:
        return admin.execute(
            "SELECT has_table_privilege('mcp_reader', %s, %s)", (table, kind)
        ).fetchone()[0]


@pytest.fixture
def helper_roles(catalog_db):
    """Return a maker of uniquely named roles, each dropped with its grants after the test."""
    made: list[str] = []

    def make(stem: str) -> str:
        name = f"apgpg_test_{stem}_{os.getpid()}"
        admin_run(f"CREATE ROLE {name}")
        made.append(name)
        return name

    yield make
    with connect() as admin:
        for name in made:
            admin.execute(f"DROP OWNED BY {name}")
            admin.execute(f"DROP ROLE {name}")


def refused(setup_reader, capsys, password: str = "second-test-password") -> str:
    """Run the setup, expect exit 1, and return what it printed."""
    with pytest.raises(SystemExit) as stop:
        run_setup(setup_reader, password)
    assert stop.value.code == 1
    return capsys.readouterr().out


def test_a_clean_install_grants_exactly_the_six_views_and_nothing_else(reader):
    with connect() as admin:
        grants = admin.execute(
            "SELECT table_schema, table_name, privilege_type FROM information_schema."
            "role_table_grants WHERE grantee = 'mcp_reader' ORDER BY 1, 2, 3"
        ).fetchall()
    assert grants == [("analytics", view, "SELECT") for view in VIEWS]
    for table in PROTECTED:
        assert not privilege(table), table
    for view in VIEWS:
        for kind in ("INSERT", "UPDATE", "DELETE", "TRUNCATE", "REFERENCES", "TRIGGER"):
            assert not privilege(f"analytics.{view}", kind), (view, kind)


def test_an_extra_analytics_view_is_never_granted(modules, owned_reader_role, seed_lab4):
    seed, setup_reader = modules
    seed_lab4(seed)
    admin_run("CREATE VIEW analytics.extra AS SELECT customer_id FROM shop.customers")

    run_setup(setup_reader, "first-test-password")

    assert not privilege("analytics.extra")
    with connect() as admin:
        grants_given = seed.regrant_reader(admin)
    assert not any("analytics.extra" in statement for statement in grants_given)
    assert not privilege("analytics.extra")


def test_a_missing_view_stops_before_the_role_is_created(
    modules, owned_reader_role, seed_lab4, capsys
):
    seed, setup_reader = modules
    seed_lab4(seed)
    admin_run("DROP VIEW analytics.order_lines_history")
    capsys.readouterr()

    printed = refused(setup_reader, capsys, "first-test-password")

    assert "analytics.order_lines_history" in printed
    assert "seed_orders.py" in printed
    assert "GRANT" not in printed
    assert reader_state() is None


DIRECT_GRANTS = {
    "table": (
        "GRANT SELECT ON shop.orders TO mcp_reader",
        "shop.orders",
        "REVOKE ALL ON TABLE shop.orders FROM mcp_reader;",
    ),
    "column": (
        "GRANT SELECT (customer_id) ON shop.customers TO mcp_reader",
        "shop.customers",
        "REVOKE ALL ON TABLE shop.customers FROM mcp_reader;",
    ),
    "write on a lab view": (
        "GRANT INSERT ON analytics.orders TO mcp_reader",
        "analytics.orders",
        "REVOKE ALL ON TABLE analytics.orders FROM mcp_reader;",
    ),
    "schema create": (
        "GRANT CREATE ON SCHEMA analytics TO mcp_reader",
        "schema analytics",
        "REVOKE ALL ON SCHEMA analytics FROM mcp_reader;",
    ),
    "other schema": (
        "GRANT USAGE ON SCHEMA shop TO mcp_reader",
        "schema shop",
        "REVOKE ALL ON SCHEMA shop FROM mcp_reader;",
    ),
    "database": (
        "GRANT CREATE ON DATABASE mcp_lab_test TO mcp_reader",
        "database mcp_lab_test",
        "REVOKE ALL ON DATABASE mcp_lab_test FROM mcp_reader;",
    ),
    "default privileges": (
        "ALTER DEFAULT PRIVILEGES IN SCHEMA shop GRANT SELECT ON TABLES TO mcp_reader",
        "default privileges on new relations",
        "ALTER DEFAULT PRIVILEGES FOR ROLE postgres IN SCHEMA shop REVOKE ALL ON TABLES FROM "
        "mcp_reader;",
    ),
}


@pytest.mark.parametrize("granted", DIRECT_GRANTS.values(), ids=DIRECT_GRANTS)
def test_a_direct_grant_beyond_the_six_views_stops_setup_and_changes_nothing(
    modules, reader, capsys, granted
):
    _, setup_reader = modules
    grant, named, fix = granted
    admin_run(grant)
    before = reader_state()
    capsys.readouterr()

    printed = refused(setup_reader, capsys)

    assert "Nothing was changed" in printed
    assert named in printed and fix in printed
    assert "second-test-password" not in printed
    assert reader_state() == before
    with reader_connection("first-test-password"):
        pass


def test_a_stale_grant_on_an_extra_view_stops_setup(modules, reader, capsys):
    _, setup_reader = modules
    admin_run(
        "CREATE VIEW analytics.extra AS SELECT customer_id FROM shop.customers",
        "GRANT SELECT ON analytics.extra TO mcp_reader",
    )
    before = reader_state()
    capsys.readouterr()

    printed = refused(setup_reader, capsys)

    assert "REVOKE ALL ON TABLE analytics.extra FROM mcp_reader;" in printed
    assert reader_state() == before


def test_an_inherited_grant_stops_setup_and_leaves_the_other_role_alone(
    modules, reader, helper_roles, capsys
):
    _, setup_reader = modules
    analysts = helper_roles("analysts")
    admin_run(f"GRANT SELECT ON shop.orders TO {analysts}", f"GRANT {analysts} TO mcp_reader")
    before = reader_state()
    capsys.readouterr()

    printed = refused(setup_reader, capsys)

    assert f"REVOKE {analysts} FROM mcp_reader;" in printed
    assert "shop.orders" in printed and "through a role it is a member of" in printed
    assert reader_state() == before
    with connect() as admin:
        kept = admin.execute(
            "SELECT has_table_privilege(%s, 'shop.orders', 'SELECT')", (analysts,)
        ).fetchone()[0]
    assert kept


@pytest.mark.parametrize("attribute", ["SUPERUSER", "CREATEDB", "CREATEROLE", "REPLICATION",
                                       "BYPASSRLS"])
def test_an_elevated_attribute_stops_setup_and_is_left_for_the_owner(
    modules, reader, capsys, attribute
):
    _, setup_reader = modules
    admin_run(f"ALTER ROLE mcp_reader {attribute}")
    before = reader_state()
    capsys.readouterr()

    printed = refused(setup_reader, capsys)

    assert f"ALTER ROLE mcp_reader NO{attribute};" in printed
    assert reader_state() == before


def test_a_grant_to_public_on_a_base_table_stops_a_clean_install(
    modules, owned_reader_role, seed_lab4, capsys
):
    seed, setup_reader = modules
    seed_lab4(seed)
    admin_run("GRANT SELECT ON shop.orders TO PUBLIC")
    capsys.readouterr()

    printed = refused(setup_reader, capsys, "first-test-password")

    assert "REVOKE ALL ON TABLE shop.orders FROM PUBLIC;" in printed
    assert reader_state() is None


def test_rights_that_do_not_reach_lab_4_data_do_not_block_setup(
    modules, owned_reader_role, seed_lab4, helper_roles
):
    """A PUBLIC view outside Lab 4's schemas, and an admin who is a member of the reader."""
    seed, setup_reader = modules
    seed_lab4(seed)
    admin_run(
        "CREATE VIEW public.server_facts AS SELECT version() AS version",
        "GRANT SELECT ON public.server_facts TO PUBLIC",
    )
    run_setup(setup_reader, "first-test-password")
    owner = helper_roles("owner")
    admin_run(f"GRANT mcp_reader TO {owner} WITH ADMIN OPTION")

    run_setup(setup_reader, "second-test-password")

    with reader_connection("second-test-password") as again:
        assert again.execute("SELECT count(*) FROM analytics.orders").fetchone()[0] > 5000


def test_reseeding_checks_the_reader_before_it_changes_anything(modules, reader, helper_roles):
    seed, _ = modules
    analysts = helper_roles("analysts")
    admin_run(f"GRANT {analysts} TO mcp_reader")

    with connect() as admin:
        _, rights = seed.check_prerequisites(admin, "pgvector-lake-123456789012")

    assert any(f"REVOKE {analysts} FROM mcp_reader;" in problem for problem in rights)


def test_a_reseed_stopped_by_the_readers_rights_says_how_to_remove_them_and_what_next(
    modules, reader, monkeypatch, capsys
):
    seed, setup_reader = modules
    monkeypatch.setenv("LAKE_BUCKET", "pgvector-lake-123456789012")
    monkeypatch.setenv("DB_CLUSTER_ARN", "arn:aws:rds:us-west-2:123456789012:cluster:apg")
    admin_run("GRANT SELECT ON shop.customers TO mcp_reader")
    capsys.readouterr()

    with pytest.raises(SystemExit) as stop:
        seed.main()

    printed = capsys.readouterr().out.splitlines()
    assert stop.value.code == 1
    assert printed[0] == "Nothing was changed. Fix this first:"
    assert any("REVOKE ALL ON TABLE shop.customers FROM mcp_reader;" in line for line in printed)
    assert printed[-1] == setup_reader.REMOVE_AND_RERUN.format(rerun="this script again")


def test_a_second_grantor_of_a_lab_grant_is_not_an_extra_right(modules, reader, helper_roles):
    """Two grants of SELECT on a lab view are one right; revoking only one would loop."""
    _, setup_reader = modules
    other = helper_roles("grantor")
    admin_run(
        f"GRANT USAGE ON SCHEMA analytics TO {other}",
        f"GRANT SELECT ON analytics.orders TO {other} WITH GRANT OPTION",
    )
    with connect() as admin:
        admin.execute(f"SET ROLE {other}")
        admin.execute("GRANT SELECT ON analytics.orders TO mcp_reader")
        admin.execute("RESET ROLE")
        problems = setup_reader.reader_rights_problems(admin)

    assert problems == []


def test_regranting_an_unsafe_reader_after_a_reseed_stops_with_the_fix(
    modules, reader, seed_lab4, capsys
):
    seed, _ = modules
    seed_lab4(seed)
    admin_run("GRANT SELECT ON shop.customers TO mcp_reader")
    capsys.readouterr()

    with pytest.raises(SystemExit) as stop, connect() as admin:
        seed.regrant_reader(admin)

    printed = capsys.readouterr().out
    assert stop.value.code == 1
    assert "REVOKE ALL ON TABLE shop.customers FROM mcp_reader;" in printed


def run_as_admin(*statements: str) -> None:
    """Run each statement on a new connection from the PG* settings, as a participant would."""
    with connect() as admin:
        superuser = "SELECT rolsuper FROM pg_roles WHERE rolname = current_user"
        assert admin.execute(superuser).fetchone() == (False,)
        for statement in statements:
            admin.execute(statement)


def test_an_aurora_shaped_admin_sets_up_the_reader_runs_it_again_and_after_a_reseed(
    modules, aurora_admin, seed_lab4, capsys
):
    seed, setup_reader = modules
    seed_lab4(seed)

    run_setup(setup_reader, "first-test-password")
    first = capsys.readouterr().out.splitlines()[0]
    run_setup(setup_reader, "second-test-password")
    again = capsys.readouterr().out.splitlines()[0]
    seed_lab4(seed)
    with connect() as admin:
        after_reseed = analytics.seeded_problem(admin)
        regranted = seed.regrant_reader(admin)
        after_regrant = analytics.seeded_problem(admin)
    seed_lab4(seed)
    run_setup(setup_reader, "third-test-password")
    with connect() as admin:
        settled = analytics.seeded_problem(admin)

    options = "LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE, password from the secret"
    assert first == f"Role mcp_reader created: {options}"
    assert again == f"Role mcp_reader updated: {options}"
    assert after_reseed["fix"] == analytics.GRANT_FIX
    assert len(regranted) == 1 + len(VIEWS)
    assert after_regrant is None
    assert settled is None
    with pytest.raises(psycopg.OperationalError):
        reader_connection("second-test-password")
    with reader_connection("third-test-password") as reader:
        assert reader.execute("SELECT count(*) FROM analytics.orders").fetchone()[0] > 5000
        assert reader.execute("SHOW default_transaction_read_only").fetchone()[0] == "on"


RUN_AS = re.compile(r"Run the next line as (a superuser|\S+):$")


def printed_fixes(printed: str) -> list[tuple[str | None, str]]:
    """Return each printed SQL line with the role its bullet says must run it, None for the admin.

    A SQL line stands alone, so pasting it or running it with ``psql -c`` works: it is indented
    under its bullet, ends with ``;`` and holds nothing else.
    """
    fixes, runner = [], None
    for line in printed.splitlines():
        if line.startswith("- "):
            found = RUN_AS.search(line)
            runner = found[1] if found else None
        elif line.startswith("  "):
            assert line.endswith(";"), line
            fixes.append((runner, line.strip()))
    return fixes


def run_printed_fixes(printed: str) -> None:
    """Run each printed SQL line in one call, as ``psql -c`` would, as the role named for it."""
    for runner, statement in printed_fixes(printed):
        if runner is None:
            run_as_admin(statement)
        elif runner == "a superuser":
            run_as_superuser(statement)
        else:
            run_as_superuser(f"SET ROLE {runner}", statement)


def admin_memberships() -> list[tuple]:
    """Return the admin's memberships in roles other than mcp_reader, with their options."""
    with connect() as admin:
        return admin.execute(
            "SELECT r.rolname, pg_get_userbyid(m.grantor), m.admin_option, m.inherit_option, "
            "m.set_option FROM pg_auth_members m JOIN pg_roles r ON r.oid = m.roleid "
            "WHERE m.member = (SELECT oid FROM pg_roles WHERE rolname = current_user) "
            "AND r.rolname <> 'mcp_reader' ORDER BY 1, 2"
        ).fetchall()


ADMIN_MADE_RIGHTS = {
    "table": (("GRANT SELECT ON shop.orders TO mcp_reader",),
              ("REVOKE ALL ON TABLE shop.orders FROM mcp_reader;",)),
    "column": (("GRANT SELECT (customer_id) ON shop.customers TO mcp_reader",),
               ("REVOKE ALL ON TABLE shop.customers FROM mcp_reader;",)),
    "write on a lab view": (("GRANT INSERT ON analytics.orders TO mcp_reader",),
                            ("REVOKE ALL ON TABLE analytics.orders FROM mcp_reader;",)),
    "schema create": (("GRANT CREATE ON SCHEMA analytics TO mcp_reader",),
                      ("REVOKE ALL ON SCHEMA analytics FROM mcp_reader;",)),
    "other schema": (("GRANT USAGE ON SCHEMA shop TO mcp_reader",),
                     ("REVOKE ALL ON SCHEMA shop FROM mcp_reader;",)),
    "routine": (
        ("CREATE FUNCTION shop.order_count() RETURNS bigint LANGUAGE sql "
         "AS 'SELECT count(*) FROM shop.orders'",
         "GRANT EXECUTE ON FUNCTION shop.order_count() TO mcp_reader"),
        ("REVOKE ALL ON ROUTINE shop.order_count() FROM mcp_reader;",),
    ),
    "type": (
        ("CREATE TYPE shop.mood AS ENUM ('calm')", "GRANT USAGE ON TYPE shop.mood TO mcp_reader"),
        ("REVOKE ALL ON TYPE shop.mood FROM mcp_reader;",),
    ),
    "default privileges": (
        ("ALTER DEFAULT PRIVILEGES IN SCHEMA shop GRANT SELECT ON TABLES TO mcp_reader",),
        (f"ALTER DEFAULT PRIVILEGES FOR ROLE {AURORA_ADMIN} IN SCHEMA shop REVOKE ALL ON TABLES "
         "FROM mcp_reader;",),
    ),
    "membership": (
        (f"CREATE ROLE {AURORA_ADMIN}_analysts", f"GRANT SELECT ON shop.orders TO "
         f"{AURORA_ADMIN}_analysts", f"GRANT {AURORA_ADMIN}_analysts TO mcp_reader"),
        (f"REVOKE {AURORA_ADMIN}_analysts FROM mcp_reader;",),
    ),
    "public": (("GRANT SELECT ON shop.orders TO PUBLIC",),
               ("REVOKE ALL ON TABLE shop.orders FROM PUBLIC;",)),
    "createdb": (("ALTER ROLE mcp_reader CREATEDB",), ("ALTER ROLE mcp_reader NOCREATEDB;",)),
    "createrole": (("ALTER ROLE mcp_reader CREATEROLE",),
                   ("ALTER ROLE mcp_reader NOCREATEROLE;",)),
}


@pytest.mark.parametrize("made", ADMIN_MADE_RIGHTS.values(), ids=ADMIN_MADE_RIGHTS)
def test_an_aurora_shaped_admin_can_run_each_printed_fix_and_then_set_up_again(
    modules, aurora_admin, seed_lab4, capsys, made
):
    seed, setup_reader = modules
    grants, fixes = made
    seed_lab4(seed)
    run_setup(setup_reader, "first-test-password")
    run_as_admin(*grants)
    capsys.readouterr()

    printed = refused(setup_reader, capsys)
    run_printed_fixes(printed)
    run_setup(setup_reader, "second-test-password")

    assert printed_fixes(printed) == [(None, fix) for fix in fixes], printed
    assert "Run each SQL line with psql as the PG* user, in the order shown" in printed
    assert capsys.readouterr().out.startswith("Role mcp_reader updated: ")
    with connect() as admin:
        assert setup_reader.reader_rights_problems(admin) == []
        assert analytics.seeded_problem(admin) is None


def run_as_superuser(*statements: str) -> None:
    """Run the statements on one connection as the superuser the tests started as."""
    with pytest.MonkeyPatch.context() as acting:
        acting.setenv("PGUSER", SUPERUSER)
        acting.setenv("PGPASSWORD", SUPERUSER_PASSWORD)
        admin_run(*statements)


def run_steps(steps: tuple) -> None:
    """Run each ``(who, statements)`` step as the admin or as the superuser."""
    for who, statements in steps:
        (run_as_admin if who == "admin" else run_as_superuser)(*statements)


OTHER = f"{AURORA_ADMIN}_other"
ANALYSTS = f"{AURORA_ADMIN}_analysts"
FIRST, SECOND = f"{AURORA_ADMIN}_first", f"{AURORA_ADMIN}_second"
OWNER_FIX = (
    f"GRANT mcp_reader TO {AURORA_ADMIN}; REASSIGN OWNED BY mcp_reader TO {AURORA_ADMIN}; "
    f"DROP OWNED BY mcp_reader; REVOKE mcp_reader FROM {AURORA_ADMIN};"
)
DROP_READER_FIX = (
    f"GRANT mcp_reader TO {AURORA_ADMIN}; REASSIGN OWNED BY mcp_reader TO {AURORA_ADMIN}; "
    "DROP OWNED BY mcp_reader; DROP ROLE mcp_reader;"
)


def as_role(role: str, *statements: str) -> tuple:
    """Return a step in which the superuser runs the statements as ``role``, its grantor."""
    return ("superuser", (f"SET ROLE {role}", *statements))


def acting_as(role: str, statement: str) -> str:
    """Return the fix that makes the admin a member of ``role`` for one statement."""
    return (
        f"GRANT {role} TO {AURORA_ADMIN}; SET ROLE {role}; {statement} RESET ROLE; "
        f"REVOKE {role} FROM {AURORA_ADMIN};"
    )


SUPERUSER_MAKES_OTHER = ("superuser", (f"CREATE ROLE {OTHER}",))
ADMIN_MAKES_OTHER = ("admin", (f"CREATE ROLE {OTHER}",))
OTHER_MAY_GRANT_ORDERS = ("admin", (f"GRANT USAGE ON SCHEMA shop TO {OTHER}",
                                    f"GRANT SELECT ON shop.orders TO {OTHER} WITH GRANT OPTION"))
OTHER_MAY_GRANT_ANALYSTS = ("admin", (f"CREATE ROLE {ANALYSTS}",
                                      f"GRANT SELECT ON shop.orders TO {ANALYSTS}",
                                      f"GRANT {ANALYSTS} TO {OTHER} WITH ADMIN OPTION"))
CHAIN = ("admin", (f"CREATE ROLE {FIRST}", f"CREATE ROLE {SECOND}",
                   f"GRANT USAGE ON SCHEMA shop TO {FIRST}, {SECOND}",
                   f"GRANT SELECT ON shop.orders TO {FIRST} WITH GRANT OPTION"))
SECOND_MAY_GRANT = as_role(FIRST, f"GRANT SELECT ON shop.orders TO {SECOND} WITH GRANT OPTION")
# Each case: the steps that give mcp_reader the right, then the SQL lines the setup must print,
# which the admin runs as printed, each in one call.
RIGHTS_THE_ADMIN_DID_NOT_GRANT = {
    "grant option on a lab view from a role the admin did not create": (
        (SUPERUSER_MAKES_OTHER,
         ("admin", (f"GRANT USAGE ON SCHEMA analytics TO {OTHER}",
                    f"GRANT SELECT ON analytics.orders TO {OTHER} WITH GRANT OPTION")),
         as_role(OTHER, "GRANT SELECT ON analytics.orders TO mcp_reader WITH GRANT OPTION")),
        (f"REVOKE GRANT OPTION FOR SELECT ON TABLE analytics.orders FROM {OTHER} CASCADE;",),
    ),
    "table from a role the admin did not create": (
        (SUPERUSER_MAKES_OTHER, OTHER_MAY_GRANT_ORDERS,
         as_role(OTHER, "GRANT SELECT ON shop.orders TO mcp_reader")),
        (f"REVOKE GRANT OPTION FOR SELECT ON TABLE shop.orders FROM {OTHER} CASCADE;",),
    ),
    "public grant from a role the admin did not create": (
        (SUPERUSER_MAKES_OTHER, OTHER_MAY_GRANT_ORDERS,
         as_role(OTHER, "GRANT SELECT ON shop.orders TO PUBLIC")),
        (f"REVOKE GRANT OPTION FOR SELECT ON TABLE shop.orders FROM {OTHER} CASCADE;",),
    ),
    "membership from a role the admin did not create": (
        (SUPERUSER_MAKES_OTHER, OTHER_MAY_GRANT_ANALYSTS,
         as_role(OTHER, f"GRANT {ANALYSTS} TO mcp_reader")),
        (f"REVOKE ADMIN OPTION FOR {ANALYSTS} FROM {OTHER} CASCADE;",),
    ),
    "membership from a grantor whose rights the admin has": (
        (ADMIN_MAKES_OTHER, ("admin", (f"GRANT {OTHER} TO {AURORA_ADMIN}",)),
         OTHER_MAY_GRANT_ANALYSTS, as_role(OTHER, f"GRANT {ANALYSTS} TO mcp_reader")),
        (f"REVOKE {ANALYSTS} FROM mcp_reader GRANTED BY {OTHER};",),
    ),
    "table from a role the admin created": (
        (ADMIN_MAKES_OTHER, OTHER_MAY_GRANT_ORDERS,
         as_role(OTHER, "GRANT SELECT ON shop.orders TO mcp_reader")),
        (acting_as(OTHER, "REVOKE SELECT ON TABLE shop.orders FROM mcp_reader;"),),
    ),
    "column from a role the admin created": (
        (ADMIN_MAKES_OTHER,
         ("admin", (f"GRANT USAGE ON SCHEMA shop TO {OTHER}",
                    f"GRANT SELECT (customer_id) ON shop.customers TO {OTHER} WITH GRANT OPTION")),
         as_role(OTHER, "GRANT SELECT (customer_id) ON shop.customers TO mcp_reader")),
        (acting_as(OTHER, "REVOKE SELECT (customer_id) ON TABLE shop.customers FROM mcp_reader;"),),
    ),
    "table from a role the admin created that may grant it through two roles": (
        (ADMIN_MAKES_OTHER, OTHER_MAY_GRANT_ORDERS, CHAIN,
         as_role(FIRST, f"GRANT SELECT ON shop.orders TO {OTHER} WITH GRANT OPTION"),
         as_role(OTHER, "GRANT SELECT ON shop.orders TO mcp_reader")),
        (acting_as(OTHER, "REVOKE SELECT ON TABLE shop.orders FROM mcp_reader;"),),
    ),
    "table from a role the admin already belongs to": (
        (ADMIN_MAKES_OTHER, ("admin", (f"GRANT {OTHER} TO {AURORA_ADMIN}",)),
         OTHER_MAY_GRANT_ORDERS, as_role(OTHER, "GRANT SELECT ON shop.orders TO mcp_reader")),
        (f"SET ROLE {OTHER}; REVOKE SELECT ON TABLE shop.orders FROM mcp_reader; RESET ROLE;",),
    ),
    "table through a chain of roles the admin created": (
        (CHAIN, SECOND_MAY_GRANT, as_role(SECOND, "GRANT SELECT ON shop.orders TO mcp_reader")),
        (acting_as(SECOND, "REVOKE SELECT ON TABLE shop.orders FROM mcp_reader;"),),
    ),
    "public grant through a chain of roles the admin created": (
        (CHAIN, SECOND_MAY_GRANT, as_role(SECOND, "GRANT SELECT ON shop.orders TO PUBLIC")),
        (acting_as(SECOND, "REVOKE SELECT ON TABLE shop.orders FROM PUBLIC;"),),
    ),
    "membership through a chain of roles the admin created": (
        (("admin", (f"CREATE ROLE {FIRST}", f"CREATE ROLE {SECOND}", f"CREATE ROLE {ANALYSTS}",
                    f"GRANT SELECT ON shop.orders TO {ANALYSTS}",
                    f"GRANT {ANALYSTS} TO {FIRST} WITH ADMIN OPTION")),
         as_role(FIRST, f"GRANT {ANALYSTS} TO {SECOND} WITH ADMIN OPTION"),
         as_role(SECOND, f"GRANT {ANALYSTS} TO mcp_reader")),
        (acting_as(SECOND, f"REVOKE {ANALYSTS} FROM mcp_reader;"),),
    ),
    "owned table": (
        (("superuser", ("CREATE TABLE shop.reader_notes (note text)",
                        "ALTER TABLE shop.reader_notes OWNER TO mcp_reader")),),
        (OWNER_FIX,),
    ),
    "owned default privileges": (
        (("superuser", ("ALTER DEFAULT PRIVILEGES FOR ROLE mcp_reader IN SCHEMA shop "
                        "GRANT SELECT ON TABLES TO PUBLIC",)),),
        (OWNER_FIX,),
    ),
    "replication": ((("superuser", ("ALTER ROLE mcp_reader REPLICATION",)),), (DROP_READER_FIX,)),
    "bypassrls": ((("superuser", ("ALTER ROLE mcp_reader BYPASSRLS",)),), (DROP_READER_FIX,)),
    "replication, an owned table and a chain grant": (
        (CHAIN, SECOND_MAY_GRANT,
         ("superuser", ("ALTER ROLE mcp_reader REPLICATION",
                        "CREATE TABLE shop.reader_notes (note text)",
                        "ALTER TABLE shop.reader_notes OWNER TO mcp_reader")),
         as_role(SECOND, "GRANT SELECT ON shop.orders TO mcp_reader")),
        (OWNER_FIX, acting_as(SECOND, "REVOKE SELECT ON TABLE shop.orders FROM mcp_reader;"),
         DROP_READER_FIX),
    ),
}


@pytest.mark.parametrize(
    "case", RIGHTS_THE_ADMIN_DID_NOT_GRANT.values(), ids=RIGHTS_THE_ADMIN_DID_NOT_GRANT
)
def test_an_aurora_shaped_admin_runs_the_printed_fix_for_a_right_it_did_not_grant(
    modules, aurora_admin, seed_lab4, capsys, case
):
    """Each printed line works for the admin in one round, so the check cannot loop."""
    seed, setup_reader = modules
    steps, fixes = case
    seed_lab4(seed)
    run_setup(setup_reader, "first-test-password")
    run_steps(steps)
    memberships = admin_memberships()
    capsys.readouterr()

    printed = refused(setup_reader, capsys)
    run_printed_fixes(printed)
    run_setup(setup_reader, "second-test-password")

    assert printed_fixes(printed) == [(None, fix) for fix in fixes], printed
    assert capsys.readouterr().out.startswith("Role mcp_reader ")
    assert admin_memberships() == memberships
    with connect() as admin:
        assert setup_reader.reader_rights_problems(admin) == []
        assert analytics.seeded_problem(admin) is None


def superuser_rows(sql: str) -> list[tuple]:
    """Return the rows of ``sql``, read on its own connection as the test superuser."""
    with pytest.MonkeyPatch.context() as acting:
        acting.setenv("PGUSER", SUPERUSER)
        acting.setenv("PGPASSWORD", SUPERUSER_PASSWORD)
        with connect() as db:
            return db.execute(sql).fetchall()


READER_SETTINGS_SQL = (
    "SELECT setdatabase, setconfig FROM pg_db_role_setting "
    "WHERE setrole = 'mcp_reader'::regrole ORDER BY 1"
)
ADMIN_IN_READER_SQL = (
    "SELECT pg_get_userbyid(grantor), admin_option, inherit_option, set_option "
    "FROM pg_auth_members WHERE roleid = 'mcp_reader'::regrole "
    f"AND member = '{AURORA_ADMIN}'::regrole ORDER BY 1"
)
READER_LEFTOVERS_SQL = """
    SELECT (SELECT count(*) FROM pg_default_acl WHERE defaclrole = 'mcp_reader'::regrole),
        (SELECT count(*) FROM pg_shdepend
         WHERE refobjid = 'mcp_reader'::regrole AND deptype = 'o')
"""
LAB_GRANTS_SQL = (
    "SELECT has_schema_privilege('mcp_reader', 'analytics', 'USAGE'), "
    "array_agg(has_table_privilege('mcp_reader', 'analytics.' || view, 'SELECT')) "
    "FROM unnest(%s::text[]) AS view"
)
NOTES = (
    "CREATE TABLE shop.reader_notes (note text)",
    "INSERT INTO shop.reader_notes VALUES ('keep me'), ('and me')",
    "ALTER TABLE shop.reader_notes OWNER TO mcp_reader",
)
NOTES_KEPT = (
    "SELECT pg_get_userbyid(relowner), (SELECT array_agg(note ORDER BY note) "
    "FROM shop.reader_notes) FROM pg_class WHERE oid = 'shop.reader_notes'::regclass",
    [(AURORA_ADMIN, ["and me", "keep me"])],
)
OLD_OWNER_FIX = (
    f"GRANT mcp_reader TO {AURORA_ADMIN}; REASSIGN OWNED BY mcp_reader TO {AURORA_ADMIN}; "
    f"REVOKE mcp_reader FROM {AURORA_ADMIN};"
)
STOPPED_OWNER_FIX = (
    f"GRANT mcp_reader TO {AURORA_ADMIN}; REASSIGN OWNED BY mcp_reader TO {AURORA_ADMIN};"
)


def reader_defaults(clause: str) -> tuple:
    """Return the steps that give mcp_reader a default-privileges entry of its own."""
    return (
        ("admin", (f"CREATE ROLE {ANALYSTS}",)),
        ("superuser", (f"ALTER DEFAULT PRIVILEGES FOR ROLE mcp_reader {clause}",)),
    )


# Each case: the steps that leave mcp_reader owning something, and a query with the rows it must
# return once the printed line has run, or None. A default privilege that only repeats the
# built-in one has no pg_default_acl row, so most of these grant to another role.
WHAT_THE_READER_OWNS = {
    "a table with rows": ((("superuser", NOTES),), NOTES_KEPT),
    "default privileges on tables, in no schema": (
        reader_defaults("GRANT SELECT ON TABLES TO PUBLIC"), None
    ),
    "default privileges on sequences, in a schema": (
        reader_defaults(f"IN SCHEMA shop GRANT USAGE ON SEQUENCES TO {ANALYSTS}"), None
    ),
    "default privileges on functions": (
        reader_defaults(f"GRANT EXECUTE ON FUNCTIONS TO {ANALYSTS}"), None
    ),
    "default privileges on types": (reader_defaults(f"GRANT USAGE ON TYPES TO {ANALYSTS}"), None),
    "default privileges on schemas": (
        reader_defaults(f"GRANT USAGE ON SCHEMAS TO {ANALYSTS}"), None
    ),
    "default privileges for the reader itself": (
        reader_defaults("IN SCHEMA shop GRANT SELECT ON TABLES TO mcp_reader"), None
    ),
    "a table and default privileges, after the old fix that kept the default privileges": (
        (("superuser", NOTES), *reader_defaults("GRANT SELECT ON TABLES TO PUBLIC"),
         ("admin", (OLD_OWNER_FIX,))),
        NOTES_KEPT,
    ),
    "a table and default privileges, after a fix that stopped before DROP OWNED": (
        (("superuser", NOTES), *reader_defaults("GRANT SELECT ON TABLES TO PUBLIC"),
         ("admin", (STOPPED_OWNER_FIX,))),
        NOTES_KEPT,
    ),
}


@pytest.mark.parametrize("case", WHAT_THE_READER_OWNS.values(), ids=WHAT_THE_READER_OWNS)
def test_the_owner_fix_keeps_the_objects_their_rows_and_the_role_settings(
    modules, aurora_admin, seed_lab4, capsys, case
):
    """The printed line moves what the reader owns to the admin and drops only its rights.

    What the participant keeps is read after the printed line runs and before the setup runs
    again, since the setup writes the role's settings and the lab grants itself.
    """
    seed, setup_reader = modules
    steps, kept = case
    seed_lab4(seed)
    run_setup(setup_reader, "first-test-password")
    settings = superuser_rows(READER_SETTINGS_SQL)
    membership = superuser_rows(ADMIN_IN_READER_SQL)
    run_steps(steps)
    capsys.readouterr()

    printed = refused(setup_reader, capsys)
    run_printed_fixes(printed)

    assert printed_fixes(printed) == [(None, OWNER_FIX)], printed
    assert "statement_timeout=10s" in str(settings)
    assert superuser_rows(READER_SETTINGS_SQL) == settings
    assert superuser_rows(ADMIN_IN_READER_SQL) == membership
    assert superuser_rows(READER_LEFTOVERS_SQL) == [(0, 0)]
    if kept:
        assert superuser_rows(kept[0]) == kept[1]
    run_setup(setup_reader, "second-test-password")
    with connect() as admin:
        lab_grants = admin.execute(LAB_GRANTS_SQL, (VIEWS,)).fetchone()
        assert lab_grants == (True, [True] * len(VIEWS))
        assert setup_reader.reader_rights_problems(admin) == []
        assert analytics.seeded_problem(admin) is None


# Rights only another role can remove: the steps that make them, the sentence that says who can,
# and the SQL lines printed with the role that must run each.
RIGHTS_ONLY_ANOTHER_ROLE_REMOVES = {
    "superuser attribute": (
        (("superuser", ("ALTER ROLE mcp_reader SUPERUSER",)),),
        "Only a superuser can remove it",
        (("a superuser", "ALTER ROLE mcp_reader NOSUPERUSER;"),),
    ),
    "database grant from its owner": (
        (("superuser", (f"GRANT CREATE ON DATABASE {CATALOG_DATABASE} TO mcp_reader",)),),
        f"Only {SUPERUSER} can revoke it.",
        ((SUPERUSER, f"REVOKE CREATE ON DATABASE {CATALOG_DATABASE} FROM mcp_reader;"),),
    ),
    "language grant from its owner": (
        (("superuser", ("GRANT USAGE ON LANGUAGE plpgsql TO mcp_reader",)),),
        f"Only {SUPERUSER} can revoke it.",
        ((SUPERUSER, "REVOKE USAGE ON LANGUAGE plpgsql FROM mcp_reader;"),),
    ),
    "membership from a superuser": (
        (("admin", (f"CREATE ROLE {ANALYSTS}",)),
         ("superuser", (f"GRANT {ANALYSTS} TO mcp_reader",))),
        f"Only {SUPERUSER} can revoke it.",
        ((SUPERUSER, f"REVOKE {ANALYSTS} FROM mcp_reader;"),),
    ),
    "public grant through a chain to a role the admin did not create": (
        (("admin", (f"CREATE ROLE {FIRST}",)), ("superuser", (f"CREATE ROLE {SECOND}",)),
         ("admin", (f"GRANT USAGE ON SCHEMA shop TO {FIRST}, {SECOND}",
                    f"GRANT SELECT ON shop.orders TO {FIRST} WITH GRANT OPTION")),
         SECOND_MAY_GRANT, as_role(SECOND, "GRANT SELECT ON shop.orders TO PUBLIC")),
        f"Only {SECOND} can revoke it.",
        ((SECOND, "REVOKE SELECT ON TABLE shop.orders FROM PUBLIC;"),),
    ),
    "table from a role the admin did not create that may grant it through two roles": (
        (SUPERUSER_MAKES_OTHER, OTHER_MAY_GRANT_ORDERS,
         ("admin", (f"CREATE ROLE {FIRST}", f"GRANT USAGE ON SCHEMA shop TO {FIRST}",
                    f"GRANT SELECT ON shop.orders TO {FIRST} WITH GRANT OPTION")),
         as_role(FIRST, f"GRANT SELECT ON shop.orders TO {OTHER} WITH GRANT OPTION"),
         as_role(OTHER, "GRANT SELECT ON shop.orders TO mcp_reader")),
        f"Only {OTHER} can revoke it.",
        ((OTHER, "REVOKE SELECT ON TABLE shop.orders FROM mcp_reader;"),),
    ),
    "membership from a role the admin did not create that may grant it through two roles": (
        (SUPERUSER_MAKES_OTHER, OTHER_MAY_GRANT_ANALYSTS,
         ("admin", (f"CREATE ROLE {FIRST}", f"GRANT {ANALYSTS} TO {FIRST} WITH ADMIN OPTION")),
         as_role(FIRST, f"GRANT {ANALYSTS} TO {OTHER} WITH ADMIN OPTION"),
         as_role(OTHER, f"GRANT {ANALYSTS} TO mcp_reader")),
        f"Only {OTHER} can revoke it.",
        ((OTHER, f"REVOKE {ANALYSTS} FROM mcp_reader;"),),
    ),
}


@pytest.mark.parametrize(
    "case", RIGHTS_ONLY_ANOTHER_ROLE_REMOVES.values(), ids=RIGHTS_ONLY_ANOTHER_ROLE_REMOVES
)
def test_a_right_the_admin_cannot_remove_names_who_can_and_their_fix_works(
    modules, aurora_admin, seed_lab4, capsys, case
):
    """The line names who must run it, and no take-back is offered that would not remove it."""
    seed, setup_reader = modules
    steps, who, fixes = case
    seed_lab4(seed)
    run_setup(setup_reader, "first-test-password")
    run_steps(steps)
    capsys.readouterr()

    printed = refused(setup_reader, capsys)
    run_printed_fixes(printed)
    run_setup(setup_reader, "second-test-password")

    assert who in printed, printed
    assert printed_fixes(printed) == list(fixes), printed
    assert "GRANT OPTION FOR" not in printed and "ADMIN OPTION FOR" not in printed
    assert 'says "Run the next line as" another role, that role runs its line instead' in printed
    assert capsys.readouterr().out.startswith("Role mcp_reader updated: ")
    with connect() as admin:
        assert setup_reader.reader_rights_problems(admin) == []
