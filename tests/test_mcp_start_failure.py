"""A PostgreSQL MCP server that does not start: one clear message, no traceback (lab 4).

The command-line tests run the lab in a subprocess, as a participant does. Strands cleans up a
failed start on two threads that race, so the tests also force each order: the event loop ends
before ``MCPClient.stop`` runs (what GitHub's Ubuntu runner showed), or the leftovers of the
other order are garbage collected at once instead of at some later point.
"""

import os
import re
import shutil
import signal
import subprocess
import sys
import time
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
READER_SECRET = "arn:aws:secretsmanager:us-east-2:123456789012:secret:apgpg-mcp-reader-AbCdEf"
SILENT_START_SECONDS = 15
SILENT_SERVER = (
    "import os, sys, time; open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(3600)"
)

ORDERS = ["as it happens", "loop ends before stop", "garbage collected at once"]
NOISE = (
    "Traceback",
    "ExceptionGroup",
    "McpError",
    "RuntimeWarning",
    "was never awaited",
    "Task was destroyed",
    "DEBUG",
)

FORCE_THE_ORDER = """
import gc
import logging
import sys

from workshop_common.tools import analytics

ORDER = sys.argv[1]
CONNECTION = %(connection)r
clients = []
launch = analytics.launch_client


def recording_launch(arguments):
    clients.append(launch(arguments))
    return clients[-1]


class ForceTheOrder(logging.Filter):
    def filter(self, record):
        message = record.getMessage()
        if ORDER == "loop ends before stop" and message == "client failed to initialize":
            clients[-1]._background_thread.join()
            print(f"forced: {ORDER}")
        if ORDER == "garbage collected at once" and "failed to start MCP client" in message:
            gc.collect()
            print(f"forced: {ORDER}")
        return True


analytics.launch_client = recording_launch
analytics.connection_details = lambda rds_client=None: CONNECTION
logging.getLogger("strands.tools.mcp.mcp_client").addFilter(ForceTheOrder())
"""

RUN_THE_CLI = FORCE_THE_ORDER + """
import runpy

sys.argv = ["agent.py", "How many orders are there?"]
runpy.run_path(%(agent)r, run_name="__main__")
"""

RERUN_THE_APP = FORCE_THE_ORDER + """
import types

import app

shown = []
app.st = types.SimpleNamespace(session_state={}, error=shown.append)
agents = [app.current_agent(), app.current_agent()]
gc.collect()
print(f"agents built: {agents}, errors shown: {len(shown)}")
"""

WAIT_FOR_A_SILENT_SERVER = """
import sys
import time

from workshop_common.tools import analytics

SERVER = [sys.executable, "-c", %(server)r, %(pidfile)r]
analytics.server_command = lambda arguments: SERVER
analytics.STARTUP_TIMEOUT_SECONDS = 2
analytics.connection_details = lambda rds_client=None: %(connection)r

import agent

began = time.monotonic()
problem = agent.start_agent()
print(f"start_agent returned after {time.monotonic() - began:.1f} s")
print(problem["error"])
print(problem["fix"])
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


def test_the_message_names_both_causes_of_a_silent_start_and_the_check_for_each():
    fix = analytics.server_start_problem()["fix"]

    assert f"did not answer within {analytics.STARTUP_TIMEOUT_SECONDS} seconds" in fix
    assert "installing its packages" in fix
    assert "uv sync --locked --project 04-mcp-data-agent/mcp-server" in fix
    for step in ("Secrets Manager", "looks up the cluster", "RDS Data API"):
        assert step in fix
    assert "will not help" in fix and "`workshop-refresh-env`" in fix
    assert "run the command again" not in fix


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


def run_with_a_rejected_secret(tmp_path, monkeypatch, script: str, order: str):
    """Run ``script`` in a subprocess with a secret ARN the server refuses, forcing ``order``."""
    runner = tmp_path / "runner.py"
    runner.write_text(script % {"connection": CONNECTION, "agent": str(LAB_DIR / "agent.py")})
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", REJECTED_SECRET)
    monkeypatch.setenv("PYTHONPATH", f"{ROOT}:{LAB_DIR}")
    result = subprocess.run(
        [sys.executable, str(runner), order],
        capture_output=True,
        text=True,
        timeout=180,
        cwd=ROOT,
        check=False,
    )
    return result, result.stdout + result.stderr


needs_uv = pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv on PATH")


@needs_uv
@pytest.mark.parametrize("order", ORDERS)
def test_the_cli_exits_1_with_one_message_and_no_traceback_when_the_server_will_not_start(
    tmp_path, monkeypatch, order
):
    result, output = run_with_a_rejected_secret(tmp_path, monkeypatch, RUN_THE_CLI, order)

    assert result.returncode == 1, output
    assert ("forced: " in output) == (order != "as it happens"), output
    assert "PostgreSQL MCP server did not start" in output
    assert "Invalid --secret_arn value" in output
    for noise in NOISE:
        assert noise not in output, output
    assert output.count("PostgreSQL MCP server did not start") == 1


@needs_uv
def test_each_app_rerun_after_a_refused_start_shows_the_message_again_and_nothing_else(
    tmp_path, monkeypatch
):
    result, output = run_with_a_rejected_secret(
        tmp_path, monkeypatch, RERUN_THE_APP, "loop ends before stop"
    )

    assert result.returncode == 0, output
    assert output.count("forced: loop ends before stop") == 2, output
    assert "agents built: [None, None], errors shown: 2" in output
    assert output.count("Invalid --secret_arn value") == 2
    for noise in NOISE:
        assert noise not in output, output


def kill_if_running(pidfile: Path) -> bool:
    """Return whether the server whose pid is in ``pidfile`` is still running, and kill it if so.

    A killed child counts as running until it is reaped, so this waits up to two seconds.
    """
    if not pidfile.exists():
        return False
    pid = int(pidfile.read_text())
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    return True


def test_a_server_that_never_answers_or_exits_is_ended_at_the_startup_timeout(
    tmp_path, monkeypatch
):
    pidfile = tmp_path / "server.pid"
    runner = tmp_path / "runner.py"
    runner.write_text(
        WAIT_FOR_A_SILENT_SERVER
        % {"server": SILENT_SERVER, "pidfile": str(pidfile), "connection": CONNECTION}
    )
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", READER_SECRET)
    monkeypatch.setenv("PYTHONPATH", f"{ROOT}:{LAB_DIR}")

    try:
        result = subprocess.run(
            [sys.executable, str(runner)],
            capture_output=True,
            text=True,
            timeout=SILENT_START_SECONDS * 2,
            cwd=ROOT,
            check=False,
        )
    finally:
        survived = kill_if_running(pidfile)

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert pidfile.exists() and not survived, output
    took = float(re.search(r"start_agent returned after ([\d.]+) s", output)[1])
    assert took < SILENT_START_SECONDS, output
    assert "The PostgreSQL MCP server did not start." in output
    assert "did not answer within 2 seconds" in output
    for noise in NOISE:
        assert noise not in output, output
