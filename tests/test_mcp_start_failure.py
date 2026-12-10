"""A PostgreSQL MCP server that does not start: one clear message, no traceback (lab 4)."""

import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from strands.types.exceptions import ToolProviderException

from workshop_common.tools import analytics

ROOT = Path(__file__).resolve().parent.parent
LAB_DIR = ROOT / "04-mcp-data-agent"
CLUSTER_ARN = "arn:aws:rds:us-east-2:123456789012:cluster:apgpg-cluster"
CONNECTION = {
    "connection_method": "rdsapi",
    "cluster_identifier": "apgpg-cluster",
    "db_endpoint": "apgpg-cluster.cluster-x.us-east-2.rds.amazonaws.com",
    "database": "postgres",
}
REJECTED_SECRET = "=arn:aws:secretsmanager:us-east-2:123456789012:secret:x"

RUN_THE_CLI = """
CONNECTION = %r
import runpy
import sys

from workshop_common.tools import analytics

analytics.connection_details = lambda rds_client=None: CONNECTION
sys.argv = ["agent.py", "How many orders are there?"]
runpy.run_path(sys.argv_path, run_name="__main__")
"""


def test_the_message_names_the_server_the_log_line_and_the_three_usual_causes():
    problem = analytics.server_start_problem()

    assert "PostgreSQL MCP server did not start" in problem["error"]
    assert problem["error"].endswith("gives the reason.")
    assert "error line in the terminal" in problem["error"]
    for cause in ("MCP_READER_SECRET_ARN", "rds_superuser", "mcp_reader", "McpReaderSecretArn"):
        assert cause in problem["fix"]
    assert "DB_CLUSTER_ARN" in problem["fix"] and "secret cannot be read" in problem["fix"]
    assert "—" not in problem["error"] + problem["fix"]


def test_the_message_names_the_startup_timeout_as_a_cause_with_no_error_line():
    fix = analytics.server_start_problem()["fix"]

    assert f"did not answer within {analytics.STARTUP_TIMEOUT_SECONDS} seconds" in fix
    assert "run the command again" in fix


def test_a_client_timeout_at_startup_is_reported_as_a_failed_start():
    def time_out():
        raise ToolProviderException("Failed to start MCP client: client initialization timed out")

    with pytest.raises(analytics.McpServerNotStarted) as raised:
        with analytics.reporting_a_failed_start():
            time_out()

    assert isinstance(raised.value.__cause__, ToolProviderException)


def test_a_failed_server_start_raises_one_named_exception():
    def refuse():
        raise ToolProviderException("Failed to start MCP client: the client initialization failed")

    with pytest.raises(analytics.McpServerNotStarted):
        with analytics.reporting_a_failed_start():
            refuse()


def test_other_errors_are_not_turned_into_a_start_failure():
    with pytest.raises(ValueError):
        with analytics.reporting_a_failed_start():
            raise ValueError("a bug")


def test_start_agent_returns_the_problem_when_the_server_does_not_start(
    load_lab_module, monkeypatch
):
    monkeypatch.syspath_prepend(str(LAB_DIR))
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", REJECTED_SECRET)
    agent = load_lab_module("04-mcp-data-agent", "agent")
    monkeypatch.setattr(agent, "mcp_client", lambda: MagicMock())
    monkeypatch.setattr(agent, "connection_details", lambda: CONNECTION)

    def refuse(*_arguments, **_keywords):
        raise ToolProviderException("Failed to start MCP client")

    monkeypatch.setattr(agent, "Agent", refuse)

    assert agent.start_agent() == analytics.server_start_problem()


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv on PATH")
def test_the_cli_exits_1_with_one_message_and_no_traceback_when_the_server_will_not_start(
    tmp_path, monkeypatch
):
    runner = tmp_path / "run_agent.py"
    script = (RUN_THE_CLI % CONNECTION).replace("sys.argv_path", repr(str(LAB_DIR / "agent.py")))
    runner.write_text(script)
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", REJECTED_SECRET)
    monkeypatch.setenv("PYTHONPATH", f"{ROOT}:{LAB_DIR}")

    result = subprocess.run(
        [sys.executable, str(runner)],
        capture_output=True,
        text=True,
        timeout=180,
        cwd=ROOT,
        check=False,
    )

    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "PostgreSQL MCP server did not start" in output
    assert "Invalid --secret_arn value" in output
    for noise in ("Traceback", "ExceptionGroup", "McpError", "RuntimeWarning", "DEBUG"):
        assert noise not in output, output
    assert output.count("PostgreSQL MCP server did not start") == 1
