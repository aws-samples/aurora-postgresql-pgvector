"""Test the locked PostgreSQL MCP server: it starts offline and the filter leaves two tools.

The server connects to the database at startup only when it is given ``--db_type``. This test
starts it with no connection arguments, so no AWS call happens. It needs ``uv`` and, the first
time, the network: CI runs ``uv sync --locked --project 04-mcp-data-agent/mcp-server`` first.
"""

import shutil

import pytest

from workshop_common.tools.analytics import ALLOWED_TOOLS, SERVER_DIR, launch_client

pytestmark = pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv on PATH")


def test_the_server_project_is_locked_where_the_launch_command_expects_it():
    assert (SERVER_DIR / "pyproject.toml").is_file()
    assert (SERVER_DIR / "uv.lock").is_file()


def test_the_filter_leaves_exactly_run_query_and_get_table_schema():
    client = launch_client([])

    with client:
        names = {tool.tool_name for tool in client.list_tools_sync()}

    assert names == {"run_query", "get_table_schema"}
    assert names == set(ALLOWED_TOOLS)


def test_the_filtered_tools_describe_how_to_address_the_cluster():
    with launch_client([]) as client:
        specs = {tool.tool_name: tool.tool_spec for tool in client.list_tools_sync()}

    properties = specs["run_query"]["inputSchema"]["json"]["properties"]
    assert {"sql", "connection_method", "cluster_identifier", "db_endpoint", "database"} <= set(
        properties
    )


def test_a_call_through_a_strands_agent_reaches_the_server_and_its_error_row_is_parsed():
    from strands import Agent

    from workshop_common.agent_events import describe_rows, parse_rows
    from workshop_common.bedrock import agent_model

    agent = Agent(model=agent_model(), tools=[launch_client([])], callback_handler=None)
    cluster = {
        "connection_method": "rdsapi",
        "cluster_identifier": "no-such-cluster",
        "db_endpoint": "no-such-endpoint",
        "database": "postgres",
    }

    try:
        result = agent.tool.run_query(
            sql="SELECT 1", record_direct_tool_call=False, **cluster
        )
    finally:
        agent.cleanup()

    parsed = parse_rows(result)
    assert agent.tool_names == ["run_query", "get_table_schema"]
    assert describe_rows(parsed).startswith("error: No database connection available")


GUARD_CHECK = """
import sys
from awslabs.postgres_mcp_server.sql_guard import SqlPolicyError, assert_executable
for statement in sys.argv[1:]:
    try:
        assert_executable(statement, allow_write_query=False)
        print("allowed")
    except SqlPolicyError as error:
        print(f"rejected: {error}")
"""


def test_the_locked_servers_read_only_guard_rejects_writes_and_stacked_statements():
    import subprocess

    statements = [
        "SELECT category FROM analytics.products",
        "DELETE FROM analytics.orders WHERE status = 'cancelled'",
        "SELECT 1; DROP TABLE shop.orders",
    ]
    command = ["uv", "run", "--project", str(SERVER_DIR), "--locked", "--quiet"]
    command += ["python", "-c", GUARD_CHECK, *statements]

    done = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)

    verdicts = done.stdout.splitlines()
    assert verdicts[0] == "allowed"
    assert verdicts[1].startswith("rejected") and "DeleteStmt" in verdicts[1]
    assert verdicts[2].startswith("rejected") and "one SQL statement" in verdicts[2]


def test_the_locked_servers_guard_rejects_dynamic_sql_executors():
    import subprocess

    statement = "SELECT query_to_xml('SELECT 1', true, true, '')"
    command = ["uv", "run", "--project", str(SERVER_DIR), "--locked", "--quiet"]
    command += ["python", "-c", GUARD_CHECK, statement]

    done = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)

    assert done.stdout.strip().startswith("rejected")


START_AGAINST_A_DEAD_ENDPOINT = """
from workshop_common.tools.analytics import launch_client, server_arguments

arguments = server_arguments(
    "arn:aws:rds:us-east-2:123456789012:cluster:apg-pgvector",
    "arn:aws:secretsmanager:us-east-2:123456789012:secret:apgpg-mcp-reader-AbCdEf",
    "us-east-2",
)
try:
    with launch_client(arguments) as client:
        client.list_tools_sync()
except Exception as error:
    print(f"start failed: {type(error).__name__}")
"""


def test_the_server_keeps_botocore_info_lines_out_and_still_prints_its_errors(monkeypatch):
    """Start the real server against a dead local endpoint, so its first AWS call fails at once.

    Botocore logs at INFO when it finds credentials and an endpoint; the server's own ERROR
    about the failed call goes through loguru, as its "Refusing to start" line does. No request
    leaves this machine. The server writes to the same stderr pipe, so reading it to the end
    waits for the server to exit too.
    """
    import subprocess
    import sys

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("AWS_MAX_ATTEMPTS", "1")
    monkeypatch.setenv("PYTHONPATH", str(SERVER_DIR.parents[1]))

    done = subprocess.run(
        [sys.executable, "-c", START_AGAINST_A_DEAD_ENDPOINT],
        capture_output=True, text=True, check=False, timeout=180,
    )  # fmt: skip

    assert done.stdout.startswith("start failed: "), done.stdout + done.stderr
    assert "| ERROR    | awslabs.postgres_mcp_server" in done.stderr, done.stderr
    assert "Found credentials" not in done.stderr, done.stderr
    assert "Found endpoint" not in done.stderr, done.stderr
