"""Tests for ``python -m workshop_common.check <lab>``: one line per prerequisite, exit 0 or 1.

The workshop pages quote the all-pass output, so these tests pin it line by line.
"""

import os
import re
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import boto3
import psycopg
import pytest
from botocore.exceptions import EndpointConnectionError, NoCredentialsError
from botocore.stub import Stubber

from workshop_common import check, lake, valkey_connection
from workshop_common.bedrock import BUSY_FIX, CREDENTIALS_FIX, NETWORK_FIX, NO_REGION_FIX
from workshop_common.db import connect
from workshop_common.tools import analytics, kb

PASS, FAIL, WARN, WAIT = "\u2705", "\u274c", "\u26a0\ufe0f", "\u23f3"
DATABASE = f"{PASS} Database: the settings are loaded and the database answers."
REGION = f"{PASS} AWS Region: us-west-2."
PRODUCTS = f"{PASS} Lab 1 products table: loaded, with embeddings and the full-text column."
DOCUMENTS = f"{PASS} Lab 2 documents in rag.documents: loaded."
KNOWLEDGE_BASE = f"{PASS} Lab 2 Knowledge Base: KB_ID is set."
MCP = f"{PASS} Lab 4 MCP server settings: DB_CLUSTER_ARN and MCP_READER_SECRET_ARN are set."
LAKE = f"{PASS} Lab 4 lake bucket: LAKE_BUCKET is set."
ORDERS_FOUND = (
    "the six views exist, mcp_reader can read them with no extra rights, and the history view "
    "returns rows"
)
ORDERS = f"{PASS} Lab 4 orders and reader role: {ORDERS_FOUND}."
VALKEY = f"{PASS} Lab 5 Valkey cache: VALKEY_HOST is set and the cache answers."
ALL_PASS = {
    1: [DATABASE, REGION, "Ready for Lab 1."],
    2: [DATABASE, REGION, DOCUMENTS, KNOWLEDGE_BASE, "Ready for Lab 2."],
    3: [DATABASE, REGION, "Ready for Lab 3."],
    4: [DATABASE, REGION, PRODUCTS, MCP, LAKE, ORDERS, "Ready for Lab 4."],
    5: [DATABASE, REGION, VALKEY, "Ready for Lab 5."],
    6: [
        DATABASE,
        REGION,
        PRODUCTS,
        f"{PASS} Lab 2 documents in rag.documents (optional): loaded.",
        f"{PASS} Lab 2 Knowledge Base (optional): KB_ID is set.",
        f"{PASS} Lab 4 MCP server settings (optional): DB_CLUSTER_ARN and MCP_READER_SECRET_ARN "
        "are set.",
        f"{PASS} Lab 4 orders and reader role (optional): {ORDERS_FOUND}.",
        f"{PASS} Lab 5 Valkey cache (optional): VALKEY_HOST is set and the cache answers.",
        "Ready for Lab 6.",
    ],
}


def waiting(lab: int, label: str, task: int) -> str:
    return f"{WAIT} {label}: not created yet. You create this in Lab {lab}, task {task}."


def ready_waiting(lab: int) -> str:
    return (
        f"Ready for Lab {lab}. A {WAIT} line names what you create during Lab {lab}, so start "
        "without it."
    )


# What each check prints at the start of its lab, with every earlier lab done. The pages quote it.
AT_START = {
    1: ALL_PASS[1],
    2: [
        DATABASE,
        REGION,
        waiting(2, "Lab 2 documents in rag.documents", 1),
        waiting(2, "Lab 2 Knowledge Base", 3),
        ready_waiting(2),
    ],
    3: ALL_PASS[3],
    4: [
        DATABASE,
        REGION,
        PRODUCTS,
        MCP,
        LAKE,
        waiting(4, "Lab 4 orders and reader role", 1),
        ready_waiting(4),
    ],
    5: [DATABASE, REGION, waiting(5, "Lab 5 Valkey cache", 1), ready_waiting(5)],
    6: ALL_PASS[6],
}
NAMES_A_FIX = re.compile(r"Fix: .*(Lab \d, task \d|`[^`]+`)")
WORKSHOP_ENV = {
    "AWS_REGION": "us-west-2",
    "KB_ID": "KBTEST1234",
    "DB_CLUSTER_ARN": "arn:aws:rds:us-west-2:123456789012:cluster:apg-pgvector",
    "MCP_READER_SECRET_ARN": "arn:aws:secretsmanager:us-west-2:123456789012:secret:mcp-AbCdEf",
    "LAKE_BUCKET": "pgvector-lake-123456789012",
    "VALKEY_HOST": "cache.example",
}


REAL_VALKEY_CLIENT = valkey_connection.valkey_client
REAL_AGENT_CLIENT = kb.agent_client
# The Valkey the tests run against (CI's container), plain text, before a test changes the setting.
LOCAL_VALKEY = (os.environ.get("VALKEY_HOST"), os.environ.get("VALKEY_PORT", "6379"))


class AnsweringCache:
    """The cluster client of a cache that answers every PING."""

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        """Nothing to close."""


@pytest.fixture
def answering_cache(monkeypatch):
    """Answer the check's PING to ``VALKEY_HOST`` without a network call."""
    monkeypatch.setattr(valkey_connection, "valkey_client", lambda **_: AnsweringCache())


@pytest.fixture
def workshop_env(monkeypatch, answering_cache):
    """Set every value ``pg-env.sh`` and the labs' tasks export, with a cache that answers."""
    for name, value in WORKSHOP_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("VALKEY_PORT", raising=False)


@pytest.fixture
def no_outside_calls(monkeypatch):
    """Fail the test if the check calls Bedrock or starts the MCP server."""
    from workshop_common import bedrock
    from workshop_common.tools import analytics

    monkeypatch.setattr(bedrock, "embed", lambda *_: pytest.fail("called Bedrock"))
    monkeypatch.setattr(analytics, "launch_client", lambda *_: pytest.fail("started MCP"))


@pytest.fixture(autouse=True)
def no_knowledge_base_lookup(monkeypatch):
    """Fail a test whose check lists the Knowledge Bases, unless it set up ``knowledge_bases``."""
    monkeypatch.setattr(kb, "agent_client", lambda: pytest.fail("listed the Knowledge Bases"))


def knowledge_base_summary(name: str) -> dict:
    return {
        "knowledgeBaseId": "KB00000001",
        "name": name,
        "status": "ACTIVE",
        "updatedAt": datetime(2026, 12, 11, tzinfo=UTC),
    }


REFUSED_MESSAGE = "User is not authorized to perform: bedrock:ListKnowledgeBases"


@pytest.fixture
def knowledge_bases(monkeypatch):
    """Return a function that answers the check's ListKnowledgeBases call without AWS.

    Each argument is one page of Knowledge Base names, and no argument is one empty page. With
    ``refused``, AWS refuses the call with that error code and ``message`` instead. The client
    is a real bedrock-agent client whose Stubber checks each request and response.
    """
    client = boto3.client("bedrock-agent", region_name="us-west-2")
    stubber = Stubber(client)
    monkeypatch.setattr(kb, "agent_client", lambda: client)

    def listed(*pages: list[str], refused: str = "", message: str = "") -> Stubber:
        if refused:
            stubber.add_client_error(
                "list_knowledge_bases", refused, message, http_status_code=403
            )
            pages = ()
        elif not pages:
            pages = ([],)
        for number, names in enumerate(pages):
            response = {"knowledgeBaseSummaries": [knowledge_base_summary(n) for n in names]}
            if number + 1 < len(pages):
                response["nextToken"] = f"page-{number + 1}"
            expected = {"nextToken": f"page-{number}"} if number else {}
            stubber.add_response("list_knowledge_bases", response, expected)
        stubber.activate()
        return stubber

    yield listed
    stubber.deactivate()


def create_lab_4_views(db) -> None:
    """Create the six analytics views Lab 4, task 1 leaves, each returning one row."""
    db.execute("CREATE SCHEMA analytics")
    for view in lake.ANALYTICS_VIEWS:
        db.execute(f"CREATE VIEW analytics.{view} AS SELECT 1 AS order_id")


def grant_lab_4_views(db) -> None:
    """Give mcp_reader exactly what setup_reader.py grants: the schema and the six views."""
    db.execute("GRANT USAGE ON SCHEMA analytics TO mcp_reader")
    for view in lake.ANALYTICS_VIEWS:
        db.execute(f"GRANT SELECT ON analytics.{view} TO mcp_reader")


@pytest.fixture
def every_lab_done(reader_role, workshop_env, no_outside_calls):
    """Give the scratch database what Labs 1, 2 and 4 leave behind."""
    with connect() as db:
        db.execute("CREATE SCHEMA rag")
        db.execute("CREATE TABLE rag.documents (id bigint)")
        db.execute("INSERT INTO rag.documents VALUES (1)")
        create_lab_4_views(db)
        grant_lab_4_views(db)


@pytest.fixture
def labs_done_before(catalog_db, workshop_env, no_outside_calls, monkeypatch, request):
    """Return a function that leaves what the labs before ``lab`` create, and no later lab."""

    def prepare(lab: int) -> None:
        if lab > 4:
            request.getfixturevalue("reader_role")
        with connect() as db:
            if lab > 2:
                db.execute("CREATE SCHEMA rag")
                db.execute("CREATE TABLE rag.documents (id bigint)")
                db.execute("INSERT INTO rag.documents VALUES (1)")
            if lab > 4:
                create_lab_4_views(db)
                grant_lab_4_views(db)
        if lab <= 2:
            monkeypatch.delenv("KB_ID")
        if lab <= 5:
            monkeypatch.delenv("VALKEY_HOST")

    return prepare


def run(lab: str, capsys) -> tuple[int, list[str]]:
    code = check.main([lab])
    return code, capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("lab", sorted(ALL_PASS))
def test_every_lab_prints_one_check_mark_per_prerequisite_and_exits_0(
    every_lab_done, capsys, lab
):
    assert run(str(lab), capsys) == (0, ALL_PASS[lab])


KB_WARNING = (
    f"{WARN} Lab 2 Knowledge Base (optional): KB_ID is not set, so no Knowledge Base is "
    "selected. Fix: In Lab 2, task 3, create the Knowledge Base aurora-pg-demo-kb in us-west-2. "
    "Then, in the terminal that started this command or app, stop it, run `export KB_ID=$(aws "
    "bedrock-agent list-knowledge-bases --output text --query "
    "\"knowledgeBaseSummaries[?name=='aurora-pg-demo-kb'].knowledgeBaseId | [0]\")`, then "
    "start it again. The lookup sets KB_ID to None when us-west-2 has no Knowledge Base of that "
    "name."
)


@pytest.mark.parametrize(("lab", "shown"), [
    ("2", waiting(2, "Lab 2 Knowledge Base", 3)),
    ("6", KB_WARNING),
])
@pytest.mark.usefixtures("every_lab_done")
def test_a_kb_id_of_none_from_the_lookup_counts_as_not_set(
    monkeypatch, capsys, knowledge_bases, lab, shown
):
    monkeypatch.setenv("KB_ID", "None")
    knowledge_bases()

    _, lines = run(lab, capsys)

    assert shown in lines


NOT_READY_FOR_LAB_2 = f"Not ready for Lab 2. Fix each {FAIL} line, then run this check again."
KB_FOUND = (
    "Lab 2 Knowledge Base{suffix}: the Knowledge Base aurora-pg-demo-kb exists in us-west-2, but "
    "KB_ID is not set in this terminal. Fix: Set it as Lab 2, task 3, section 4 (Set `KB_ID` in a "
    "new terminal) shows: in the terminal that started this command or app, stop it, run "
    "`export KB_ID=$(aws bedrock-agent list-knowledge-bases --output text --query "
    "\"knowledgeBaseSummaries[?name=='aurora-pg-demo-kb'].knowledgeBaseId | [0]\")`, then start "
    "it again."
)
READY_WITH_KB_ID_TO_SET = (
    f"Ready for Lab 2. A {WARN} line names a setting this terminal does not have: its fix sets it."
)
READY_FOR_LAB_6_WITHOUT_OPTIONAL_PARTS = (
    f"Ready for Lab 6. What a {WARN} line names is optional: Lab 6 runs without it."
)


@pytest.mark.parametrize("pages", [
    [["aurora-pg-demo-kb"]],
    [["another-kb"], ["aurora-pg-demo-kb"]],
], ids=["first page", "second page"])
@pytest.mark.usefixtures("every_lab_done")
def test_a_knowledge_base_without_kb_id_in_this_terminal_is_one_warning_in_checks_2_and_6(
    monkeypatch, capsys, knowledge_bases, pages
):
    """KB_ID lives in one terminal; the Knowledge Base is still there in a new one.

    Check 2 runs at the end of Lab 2, which uses the Knowledge Base, so its line and last line
    do not call it optional. Lab 6 runs without it.
    """
    monkeypatch.delenv("KB_ID")
    stubber = knowledge_bases(*pages)

    code, lines = run("2", capsys)

    assert code == 0
    assert lines[3] == f"{WARN} " + KB_FOUND.format(suffix="")
    assert lines[-1] == READY_WITH_KB_ID_TO_SET
    assert not any("optional" in line or "create" in line for line in lines)
    knowledge_bases(*pages)
    code, lines = run("6", capsys)
    assert code == 0
    assert lines[4] == f"{WARN} " + KB_FOUND.format(suffix=" (optional)")
    assert lines[-1] == READY_FOR_LAB_6_WITHOUT_OPTIONAL_PARTS
    stubber.assert_no_pending_responses()


@pytest.mark.usefixtures("every_lab_done")
def test_no_knowledge_base_of_that_name_is_still_waiting_for_task_3(
    monkeypatch, capsys, knowledge_bases
):
    monkeypatch.delenv("KB_ID")
    stubber = knowledge_bases(["another-kb"], [])

    code, lines = run("2", capsys)

    stubber.assert_no_pending_responses()
    assert code == 0
    assert lines[3] == waiting(2, "Lab 2 Knowledge Base", 3)
    assert lines[-1] == ready_waiting(2)


LISTING_FAILED = (
    "Lab 2 Knowledge Base{suffix}: KB_ID is not set, and listing the Knowledge Bases in us-west-2 "
    "to find aurora-pg-demo-kb failed ({detail}). Fix: {fix}"
)


REFUSALS = {
    "permission": ("AccessDeniedException", REFUSED_MESSAGE, kb.LISTING_PERMISSION_FIX),
    "credentials": (
        "ExpiredTokenException",
        "The security token included in the request is expired",
        CREDENTIALS_FIX,
    ),
    "throttled": ("ThrottlingException", "Rate exceeded", BUSY_FIX),
}


@pytest.mark.parametrize("refusal", REFUSALS.values(), ids=REFUSALS)
@pytest.mark.usefixtures("every_lab_done")
def test_a_refused_lookup_gives_the_aws_error_and_its_fix_not_the_create_fix(
    monkeypatch, capsys, knowledge_bases, refusal
):
    """Lab 2 cannot be ready without knowing; Lab 6 runs without the Knowledge Base."""
    monkeypatch.delenv("KB_ID")
    code, message, fix = refusal
    detail = f"{code}: {message}"
    stubber = knowledge_bases(refused=code, message=message)

    status, lines = run("2", capsys)

    assert (status, lines[-1]) == (1, NOT_READY_FOR_LAB_2)
    assert lines[3] == f"{FAIL} " + LISTING_FAILED.format(suffix="", detail=detail, fix=fix)
    knowledge_bases(refused=code, message=message)
    status, lines = run("6", capsys)
    assert status == 0
    assert lines[4] == f"{WARN} " + LISTING_FAILED.format(
        suffix=" (optional)", detail=detail, fix=fix
    )
    assert "create" not in lines[4]
    stubber.assert_no_pending_responses()


@pytest.mark.parametrize(("error", "detail", "fix"), [
    (NoCredentialsError(), "NoCredentialsError: Unable to locate credentials", CREDENTIALS_FIX),
    (
        EndpointConnectionError(endpoint_url="https://bedrock-agent.us-west-2.amazonaws.com/"),
        "EndpointConnectionError: Could not connect to the endpoint URL: "
        '"https://bedrock-agent.us-west-2.amazonaws.com/"',
        NETWORK_FIX,
    ),
], ids=["no credentials", "no network"])
@pytest.mark.usefixtures("every_lab_done")
def test_a_lookup_that_cannot_reach_aws_gives_the_credentials_or_network_fix(
    monkeypatch, capsys, error, detail, fix
):
    """Botocore raises these before AWS answers, so the client itself stands in for AWS."""
    monkeypatch.delenv("KB_ID")
    client = MagicMock()
    client.get_paginator.return_value.paginate.side_effect = error
    monkeypatch.setattr(kb, "agent_client", lambda: client)

    status, lines = run("2", capsys)

    assert status == 1
    assert lines[3] == f"{FAIL} " + LISTING_FAILED.format(suffix="", detail=detail, fix=fix)


@pytest.mark.usefixtures("every_lab_done")
def test_without_a_region_the_lookup_cannot_run_and_the_line_gives_the_region_fix(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.delenv("KB_ID")
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setattr(kb, "agent_client", REAL_AGENT_CLIENT)
    REAL_AGENT_CLIENT.cache_clear()

    code, lines = run("2", capsys)

    assert code == 1
    assert lines[1].startswith(f"{FAIL} AWS Region: No AWS Region is set")
    assert lines[3] == (
        f"{FAIL} Lab 2 Knowledge Base: KB_ID is not set, and the Knowledge Bases cannot be listed "
        f"without an AWS Region. Fix: {NO_REGION_FIX}"
    )


def test_lab_6_runs_without_its_optional_parts_and_says_so(
    catalog_db, workshop_env, knowledge_bases, monkeypatch, capsys
):
    for name in ("KB_ID", "DB_CLUSTER_ARN", "MCP_READER_SECRET_ARN", "VALKEY_HOST"):
        monkeypatch.delenv(name)
    knowledge_bases(["another-kb"])

    code, lines = run("6", capsys)

    assert code == 0
    assert lines[:3] == ALL_PASS[6][:3]
    assert [line.split(":")[0] for line in lines[3:8]] == [
        f"{WARN} Lab 2 documents in rag.documents (optional)",
        f"{WARN} Lab 2 Knowledge Base (optional)",
        f"{WARN} Lab 4 MCP server settings (optional)",
        f"{WARN} Lab 4 orders and reader role (optional)",
        f"{WARN} Lab 5 Valkey cache (optional)",
    ]
    assert all(NAMES_A_FIX.search(line) for line in lines[3:8]), lines
    assert lines[4] == KB_WARNING
    assert lines[8] == (
        f"Ready for Lab 6. What a {WARN} line names is optional: Lab 6 runs without it."
    )


def test_a_missing_required_prerequisite_is_a_cross_with_its_fix_and_exits_1(
    catalog_db, workshop_env, capsys
):
    with connect() as db:
        db.execute("ALTER TABLE products DROP COLUMN search_vector")

    code, lines = run("6", capsys)

    assert code == 1
    assert lines[2] == (
        f"{FAIL} Lab 1 products table: the products table has no search_vector column. Fix: "
        "Run `uv run python 01-pgvector-fundamentals/load_products.py` from the repository "
        "root, or run the Lab 1 notebook to the end (Lab 1, task 3)."
    )
    assert lines[-1] == f"Not ready for Lab 6. Fix each {FAIL} line, then run this check again."


@pytest.mark.parametrize(
    ("setup", "error"),
    [
        ("DROP TABLE products", "the products table does not exist"),
        ("TRUNCATE products", "the products table is empty"),
        (
            "ALTER TABLE products ALTER COLUMN embedding DROP NOT NULL; "
            "UPDATE products SET embedding = NULL WHERE id = 'P003'",
            "1 of the 24 rows in products has no embedding",
        ),
        (
            "ALTER TABLE products ALTER COLUMN embedding DROP NOT NULL; "
            "UPDATE products SET embedding = NULL",
            "24 of the 24 rows in products have no embedding",
        ),
    ],
)
def test_the_products_line_says_what_is_missing(catalog_db, workshop_env, capsys, setup, error):
    with connect() as db:
        db.execute(setup)

    code, lines = run("4", capsys)

    assert code == 1
    assert lines[2].startswith(f"{FAIL} Lab 1 products table: {error}. Fix: Run `uv run python")
    assert "`uv run python 01-pgvector-fundamentals/load_products.py`" in lines[2]


@pytest.mark.parametrize(("lab", "mark", "line"), [("2", FAIL, 2), ("6", WARN, 3)])
@pytest.mark.usefixtures("every_lab_done")
def test_an_empty_documents_table_is_not_loaded_and_names_ingest(capsys, lab, mark, line):
    with connect() as db:
        db.execute("TRUNCATE rag.documents")

    code, lines = run(lab, capsys)

    assert code == (1 if mark == FAIL else 0)
    suffix = " (optional)" if mark == WARN else ""
    assert lines[line] == (
        f"{mark} Lab 2 documents in rag.documents{suffix}: the rag.documents table is empty. "
        "Fix: Load the documents in Lab 2, task 1: run `uv run python 02-agentic-rag/ingest.py` "
        "from the repository root."
    )


@pytest.mark.usefixtures("catalog_db", "workshop_env", "no_outside_calls")
def test_a_products_table_lab_1_did_not_build_says_to_rename_or_drop_it(capsys):
    with connect() as db:
        db.execute("ALTER TABLE products DROP COLUMN embedding")

    code, lines = run("4", capsys)

    assert code == 1
    assert lines[2] == (
        f"{FAIL} Lab 1 products table: the products table has no embedding column. Fix: It "
        "is not the table Lab 1 builds, so the Lab 1 load stops without changing it. Rename "
        "or drop that table first. Run `uv run python 01-pgvector-fundamentals/load_products.py` "
        "from the repository root, or run the Lab 1 notebook to the end (Lab 1, task 3)."
    )


def test_lab_4_without_its_lake_bucket_names_the_command(
    catalog_db, workshop_env, monkeypatch, capsys
):
    monkeypatch.delenv("LAKE_BUCKET")

    code, lines = run("4", capsys)

    assert code == 1
    assert lines[4] == (
        f"{FAIL} Lab 4 lake bucket: LAKE_BUCKET is not set. Fix: In the terminal that started "
        "this command or app, stop it, run `source ~/.workshop/pg-env.sh`, then start it again. "
        "`workshop-refresh-env` writes LAKE_BUCKET, the name of the workshop's lake bucket, to "
        "that file."
    )


@pytest.mark.parametrize("lab", sorted(AT_START))
def test_each_lab_at_its_start_waits_for_what_its_own_tasks_create(
    labs_done_before, knowledge_bases, capsys, lab
):
    labs_done_before(lab)
    knowledge_bases(["another-kb"])

    assert run(str(lab), capsys) == (0, AT_START[lab])


def test_a_waiting_line_without_the_database_says_it_was_not_checked(
    workshop_env, no_outside_calls, knowledge_bases, monkeypatch, capsys
):
    monkeypatch.delenv("PGHOST", raising=False)
    monkeypatch.delenv("KB_ID")
    knowledge_bases()

    code, lines = run("2", capsys)

    assert code == 1
    assert lines[2] == (
        f"{WAIT} Lab 2 documents in rag.documents: not checked, because the database line failed."
    )
    assert lines[3] == waiting(2, "Lab 2 Knowledge Base", 3)
    assert lines[-1] == f"Not ready for Lab 2. Fix each {FAIL} line, then run this check again."


@pytest.mark.usefixtures("catalog_db", "workshop_env", "no_outside_calls")
def test_each_item_a_lab_creates_returns_exactly_its_absent_error_while_it_is_absent(
    monkeypatch, knowledge_bases
):
    monkeypatch.delenv("KB_ID")
    knowledge_bases()
    monkeypatch.delenv("VALKEY_HOST")
    waiting = {(item, role) for needs in check.NEEDS.values() for item, role in needs if role.task}

    with connect() as conn:
        found = {item: item.check(check.Connection(conn, None)) for item, _ in waiting}

    assert waiting
    assert all(item.absent_error for item, _ in waiting)
    assert {item.label: check.sentence(found[item]["error"]) for item, _ in waiting} == {
        item.label: check.sentence(item.absent_error) for item, _ in waiting
    }
    assert all(check.shown_role(item, role, found[item]) is role for item, role in waiting)


@pytest.mark.parametrize("port", ["abc", "6379o", "70000"])
@pytest.mark.usefixtures("workshop_env", "no_outside_calls")
def test_a_cache_with_a_port_that_is_not_a_port_is_a_cross_with_the_port_fix(
    monkeypatch, capsys, port
):
    monkeypatch.setenv("VALKEY_PORT", port)

    code, lines = run("5", capsys)

    assert code == 1
    assert lines[2] == (
        f"{FAIL} Lab 5 Valkey cache: VALKEY_PORT is '{port}', which is not a port number. "
        "Fix: Set it to the cache's port: in the terminal that started this command or app, "
        "stop it, run `export VALKEY_PORT=6379`, then start it again."
    )
    assert lines[-1] == f"Not ready for Lab 5. Fix each {FAIL} line, then run this check again."


WAIT_FOR_A_NEW_CACHE = (
    "A new cache can refuse connections for up to four minutes after it reports available. If "
    "the check or the app reports a timeout, wait a minute and try again."
)


@pytest.fixture
def cache_at(monkeypatch):
    """Return a function that points the check's real TLS client at ``host:port``."""

    def point(host: str, port: int | str) -> None:
        monkeypatch.setattr(valkey_connection, "valkey_client", REAL_VALKEY_CLIENT)
        monkeypatch.setenv("VALKEY_HOST", host)
        monkeypatch.setenv("VALKEY_PORT", str(port))

    return point


@pytest.mark.parametrize(("lab", "shown"), [("5", (FAIL, 2, 1)), ("6", (WARN, 7, 0))])
@pytest.mark.usefixtures("every_lab_done")
def test_a_cache_that_refuses_connections_is_a_cross_in_lab_5_and_a_warning_in_lab_6(
    cache_at, capsys, lab, shown
):
    mark, index, code = shown
    cache_at("127.0.0.1", 1)

    returned, lines = run(lab, capsys)

    suffix = " (optional)" if mark == WARN else ""
    assert returned == code
    assert lines[index].startswith(
        f"{mark} Lab 5 Valkey cache{suffix}: Could not reach Valkey at 127.0.0.1:1: "
    )
    assert "Connection refused. Fix: " in lines[index]
    assert lines[index].endswith(f"Fix: {valkey_connection.NETWORK_HINT}")
    assert valkey_connection.NETWORK_HINT.endswith(f" {WAIT_FOR_A_NEW_CACHE}")


@pytest.fixture
def silent_port():
    """Yield the port of a local listener that takes connections and never sends a byte.

    The kernel completes the TCP handshake from the listen backlog, so the client connects and
    then waits for the TLS handshake, as with a plain-text server or a cache that is not ready.
    """
    with socket.create_server(("127.0.0.1", 0)) as listener:
        yield listener.getsockname()[1]


@pytest.mark.usefixtures("workshop_env")
def test_a_cache_that_never_answers_is_a_cross_within_the_ping_timeout(
    cache_at, silent_port, capsys
):
    cache_at("127.0.0.1", silent_port)

    started = time.monotonic()
    code, lines = run("5", capsys)
    elapsed = time.monotonic() - started

    assert code == 1
    assert lines[2].startswith(
        f"{FAIL} Lab 5 Valkey cache: Could not reach Valkey at 127.0.0.1:{silent_port}: Timeout "
    )
    assert elapsed < 7, elapsed


@pytest.mark.usefixtures("workshop_env")
def test_each_connect_and_the_handshake_wait_at_most_the_ping_timeout(
    cache_at, silent_port, monkeypatch, capsys
):
    """PING_TIMEOUT_SECONDS is the one limit: the connect to each address and every read."""
    monkeypatch.setattr(valkey_connection, "PING_TIMEOUT_SECONDS", 1.5)
    connect_timeouts = []
    real_connect = socket.socket.connect

    def connect(sock, address):
        connect_timeouts.append(sock.gettimeout())
        return real_connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    cache_at("127.0.0.1", silent_port)

    started = time.monotonic()
    code, lines = run("5", capsys)
    elapsed = time.monotonic() - started

    assert code == 1
    assert ": Timeout " in lines[2]
    assert connect_timeouts
    assert set(connect_timeouts) == {1.5}
    assert elapsed < 2.5, elapsed


DROPPED = ("10.0.0.1", "10.0.0.2")


@pytest.fixture
def three_addresses(monkeypatch, silent_port):
    """Return a function that resolves ``cache.example`` to three addresses, as the cache did.

    A dropped address never completes TCP: its connect waits the full timeout and fails, as a
    dropped SYN does. ``silent`` makes the third address the local listener that accepts the
    connection and never sends a byte; otherwise it is dropped too.
    """
    real_connect = socket.socket.connect

    def connect(sock, address):
        if address[0] in DROPPED or address[0] == "10.0.0.3":
            time.sleep(sock.gettimeout())
            raise TimeoutError("timed out")
        return real_connect(sock, address)

    def resolve(silent: bool) -> None:
        third = ("127.0.0.1", silent_port) if silent else ("10.0.0.3", 6379)
        found = [*((host, 6379) for host in DROPPED), third]
        answer = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", address) for address in found]
        monkeypatch.setattr(socket, "getaddrinfo", lambda *_args, **_kwargs: answer)
        monkeypatch.setattr(socket.socket, "connect", connect)
        monkeypatch.setenv("VALKEY_HOST", "cache.example")
        monkeypatch.setenv("VALKEY_PORT", "6379")

    return resolve


@pytest.mark.parametrize("silent", [False, True], ids=["none accepts", "the last is silent"])
@pytest.mark.parametrize("options", [{"timeout": 0.3}, {}], ids=["check 5", "Lab 6 memory"])
def test_a_silent_cache_waits_once_per_address_then_once_for_a_reply(
    three_addresses, monkeypatch, options, silent
):
    """The bound the READMEs state: each address's connect in turn, then one reply, no retry.

    The margin is smaller than any wrong timeout or one more attempt would add.
    """
    monkeypatch.setattr(valkey_connection, "CONNECT_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(valkey_connection, "READ_TIMEOUT_SECONDS", 1.0)
    connect = options.get("timeout", 0.3)
    reply = options.get("timeout", 1.0)
    three_addresses(silent)

    started = time.monotonic()
    with pytest.raises(valkey_connection.VALKEY_ERRORS):
        valkey_connection.valkey_client(**options)
    elapsed = time.monotonic() - started

    expected = 2 * connect + reply if silent else 3 * connect
    assert expected <= elapsed < expected + 0.5, elapsed


def test_the_lab_5_readme_states_the_ping_timeout():
    readme = (Path(__file__).resolve().parent.parent / "05-valkey-cache-memory" / "README.md")
    text = " ".join(readme.read_text(encoding="utf-8").split())

    assert (
        "Connecting to each address the endpoint resolves to, the TLS handshake and the reply are "
        f"each limited to {valkey_connection.PING_TIMEOUT_SECONDS} seconds."
    ) in text


@pytest.mark.usefixtures("every_lab_done")
def test_a_cache_that_answers_the_ping_is_a_check_mark(monkeypatch, cache_at, capsys):
    host, port = LOCAL_VALKEY
    if not host:
        pytest.skip("needs Valkey: set VALKEY_HOST")
    cache_at(host, port)
    monkeypatch.setattr(
        valkey_connection,
        "valkey_client",
        lambda **options: REAL_VALKEY_CLIENT(tls=False, **options),
    )

    assert run("5", capsys) == (0, ALL_PASS[5])


@pytest.mark.usefixtures("absent_reader_role", "workshop_env", "no_outside_calls")
def test_orders_seeded_without_the_reader_role_is_a_cross_that_names_the_role(capsys):
    with connect() as db:
        create_lab_4_views(db)

    code, lines = run("4", capsys)

    assert code == 1
    assert lines[5] == (
        f"{FAIL} Lab 4 orders and reader role: the mcp_reader role does not exist. Fix: Finish "
        "Lab 4, task 1: run `uv run python 04-mcp-data-agent/seed_orders.py`, then "
        "`uv run python 04-mcp-data-agent/setup_reader.py`."
    )
    assert lines[-1] == f"Not ready for Lab 4. Fix each {FAIL} line, then run this check again."


def test_lab_6_says_what_a_waiting_and_an_optional_line_mean_together():
    roles = [check.OPTIONAL, check.created_in("Lab 6, task 1")]

    assert check.summary(6, roles) == (
        f"Ready for Lab 6. A {WAIT} line names what you create during Lab 6, so start without "
        f"it. What a {WARN} line names is optional: Lab 6 runs without it."
    )


CONNECT_FIX = (
    "On the workshop box, check that the Aurora cluster is available, and reload the database "
    "settings: in the terminal that started this command or app, stop it, run "
    "`workshop-refresh-env`, then start it again. On a laptop, set PGHOST, PGPORT, PGUSER and "
    "PGPASSWORD for your database, as Set up once in the repository's README.md shows, then "
    "start it again the same way."
)


def test_an_unreachable_database_keeps_every_line_and_gives_the_connection_fix(
    workshop_env, no_outside_calls, monkeypatch, capsys
):
    monkeypatch.setenv("PGHOST", "127.0.0.1")
    monkeypatch.setenv("PGPORT", "1")
    monkeypatch.setenv("PGSSLMODE", "disable")

    code, lines = run("6", capsys)

    assert code == 1
    labels = [line.split(":")[0].split(" ", 1)[1] for line in ALL_PASS[6][:-1]]
    assert [line.split(":")[0].split(" ", 1)[1] for line in lines[:-1]] == labels
    for index in (0, 2, 3, 6):
        assert "could not connect to the database" in lines[index]
        assert lines[index].endswith(f"Fix: {CONNECT_FIX}")
    assert lines[0].startswith(FAIL) and lines[2].startswith(FAIL) and lines[3].startswith(WARN)


def test_a_multi_line_driver_error_still_prints_one_line_per_prerequisite(
    workshop_env, no_outside_calls, monkeypatch, capsys
):
    """libpq ends a socket error with a tab and a question on a second line."""
    monkeypatch.setenv("PGHOST", "/nonexistent-socket-dir")
    monkeypatch.setenv("PGPORT", "1")

    code, lines = run("1", capsys)

    assert code == 1
    assert len(lines) == len(ALL_PASS[1])
    assert lines[0].startswith(f"{FAIL} Database: could not connect to the database: ")
    assert "\t" not in lines[0]
    assert "?. Fix:" not in lines[0]
    assert ". Is the server" in lines[0]
    assert lines[0].endswith(f"? Fix: {CONNECT_FIX}")


def test_no_pghost_and_no_region_are_crosses_with_commands(
    workshop_env, no_outside_calls, monkeypatch, tmp_path, capsys
):
    monkeypatch.delenv("PGHOST", raising=False)
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))

    code, lines = run("1", capsys)

    assert code == 1
    assert lines[0] == (
        f"{FAIL} Database: PGHOST is not set, so the database settings are missing. Fix: In "
        "the terminal that started this command or app, stop it, run "
        "`source ~/.workshop/pg-env.sh`, then start it again."
    )
    assert lines[1].startswith(f"{FAIL} AWS Region: No AWS Region is set")
    assert all(NAMES_A_FIX.search(line) for line in lines[:2])


@pytest.mark.parametrize("lab", sorted(ALL_PASS))
@pytest.mark.usefixtures("workshop_env", "no_outside_calls")
def test_every_lab_says_to_restart_from_the_terminal_that_started_it(monkeypatch, capsys, lab):
    monkeypatch.delenv("PGHOST", raising=False)

    _, lines = run(str(lab), capsys)

    assert lines[0].endswith(
        "Fix: In the terminal that started this command or app, stop it, run "
        "`source ~/.workshop/pg-env.sh`, then start it again."
    )


SETTINGS_FIX = (
    "Fix: The workshop stack creates the cluster and the read-only reader secret, and "
    "`workshop-refresh-env` writes their ARNs to ~/.workshop/pg-env.sh. In the terminal that "
    "started this command or app, stop it, run `workshop-refresh-env` and "
    "`source ~/.workshop/pg-env.sh`, then start it again."
)


@pytest.mark.parametrize(("unset", "error"), [
    (
        ["DB_CLUSTER_ARN", "MCP_READER_SECRET_ARN"],
        "DB_CLUSTER_ARN and MCP_READER_SECRET_ARN are not set",
    ),
    (["DB_CLUSTER_ARN"], "DB_CLUSTER_ARN is not set"),
    (["MCP_READER_SECRET_ARN"], "MCP_READER_SECRET_ARN is not set"),
])
@pytest.mark.usefixtures("catalog_db", "workshop_env", "no_outside_calls")
def test_the_lab_4_settings_line_says_where_the_arns_come_from(
    monkeypatch, capsys, unset, error
):
    for name in unset:
        monkeypatch.delenv(name)

    code, lines = run("4", capsys)

    assert code == 1
    assert lines[3] == (
        f"{FAIL} Lab 4 MCP server settings: {error}, so the MCP server has no cluster to use. "
        f"{SETTINGS_FIX}"
    )


@pytest.mark.parametrize("argv", [[], ["7"], ["one"]])
def test_an_unknown_lab_is_a_usage_error(argv, capsys):
    with pytest.raises(SystemExit) as stop:
        check.main(argv)

    assert stop.value.code == 2
    assert "1, 2, 3, 4, 5, 6" in capsys.readouterr().err


def test_the_module_runs_as_a_command():
    done = subprocess.run(
        [sys.executable, "-m", "workshop_common.check", "9"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 2
    assert "1, 2, 3, 4, 5, 6" in done.stderr


def test_the_checks_open_one_connection(every_lab_done, monkeypatch, capsys):
    opened = []
    real = psycopg.connect

    def counting(*args, **kwargs):
        opened.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(psycopg, "connect", counting)

    run("6", capsys)

    assert len(opened) == 1


ORDERS_LABEL = "Lab 4 orders and reader role"


@pytest.mark.usefixtures("reader_role", "workshop_env", "no_outside_calls")
def test_the_orders_view_and_the_role_alone_are_an_unfinished_seed_not_a_pass(capsys):
    """The review's case: analytics.orders and mcp_reader, with no other view, grant or history."""
    with connect() as db:
        db.execute("CREATE SCHEMA analytics")
        db.execute("CREATE VIEW analytics.orders AS SELECT 1 AS order_id")

    code, lines = run("4", capsys)

    assert code == 1
    assert lines[5] == (
        f"{FAIL} {ORDERS_LABEL}: the seed did not finish: analytics.customers, "
        "analytics.order_items, analytics.products, analytics.order_lines, "
        "analytics.order_lines_history not created. Fix: Run `uv run python "
        "04-mcp-data-agent/seed_orders.py` again and wait until it prints both counts, then run "
        "`uv run python 04-mcp-data-agent/setup_reader.py`."
    )


PARTIAL_STATES = {
    "history not attached": (
        "DROP VIEW analytics.order_lines_history",
        "the seed did not finish: analytics.order_lines_history not created",
        analytics.RESEED_FIX,
    ),
    "grants dropped by a reseed": (
        "REVOKE SELECT ON analytics.orders, analytics.order_lines FROM mcp_reader",
        "mcp_reader cannot read analytics.orders, analytics.order_lines",
        analytics.GRANT_FIX,
    ),
    "no schema usage": (
        "REVOKE USAGE ON SCHEMA analytics FROM mcp_reader",
        "mcp_reader cannot read " + ", ".join(f"analytics.{v}" for v in lake.ANALYTICS_VIEWS),
        analytics.GRANT_FIX,
    ),
    "an extra right": (
        "GRANT SELECT ON products TO mcp_reader",
        "mcp_reader has 1 right that Lab 4 does not give it",
        analytics.RIGHTS_FIX,
    ),
    "unreadable history": (
        "CREATE FUNCTION fail_like_s3() RETURNS SETOF int LANGUAGE plpgsql AS $$ BEGIN "
        "RAISE EXCEPTION 'could not read s3://lake/order_lines_2025q1.parquet'; END $$; "
        "CREATE OR REPLACE VIEW analytics.order_lines_history AS "
        "SELECT fail_like_s3() AS order_id",
        "analytics.order_lines_history cannot be read: could not read "
        "s3://lake/order_lines_2025q1.parquet",
        analytics.HISTORY_FIX,
    ),
    "empty history": (
        "CREATE OR REPLACE VIEW analytics.order_lines_history AS SELECT 1 AS order_id WHERE false",
        "analytics.order_lines_history returns no rows",
        analytics.HISTORY_FIX,
    ),
}


@pytest.mark.parametrize("state", PARTIAL_STATES.values(), ids=PARTIAL_STATES)
@pytest.mark.usefixtures("every_lab_done")
def test_each_partial_lab_4_state_is_a_cross_in_lab_4_and_a_warning_in_lab_6(capsys, state):
    change, error, fix = state
    with connect() as db:
        db.execute(change)

    code, lines = run("4", capsys)
    assert code == 1
    assert lines[5] == f"{FAIL} {ORDERS_LABEL}: {error}. Fix: {fix}"

    code, lines = run("6", capsys)
    assert code == 0
    assert lines[6] == f"{WARN} {ORDERS_LABEL} (optional): {error}. Fix: {fix}"
    assert lines[-1].startswith("Ready for Lab 6.")


@pytest.mark.usefixtures("every_lab_done")
def test_a_history_read_that_hangs_is_cut_off_at_the_timeout(monkeypatch, capsys):
    with connect() as db:
        db.execute(
            "CREATE OR REPLACE VIEW analytics.order_lines_history AS "
            "SELECT 1 AS order_id FROM pg_sleep(30)"
        )
    monkeypatch.setattr(analytics, "HISTORY_TIMEOUT", "300ms")

    started = time.monotonic()
    code, lines = run("4", capsys)

    assert time.monotonic() - started < 10
    assert code == 1
    assert lines[5] == (
        f"{FAIL} {ORDERS_LABEL}: reading one row of analytics.order_lines_history took longer "
        f"than 300ms. Fix: {analytics.HISTORY_TIMEOUT_FIX}"
    )
    assert analytics.HISTORY_TIMEOUT_FIX.startswith("Run this check again.")
    assert "seed_orders.py" in analytics.HISTORY_TIMEOUT_FIX.split(". ", 1)[1]


def test_the_history_read_is_bounded_by_a_short_timeout():
    assert analytics.HISTORY_TIMEOUT == "5s"
    assert analytics.HISTORY_READ_SQL.endswith("LIMIT 1")
