"""A PostgreSQL MCP server that does not start, or a Ctrl-C: one clear line, no traceback (lab 4).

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

CTRL_C_SECONDS = 10
CTRL_C_PHASES = ["while the server starts", "while the model answers", "during a tool call"]
ANSWERING_SERVER = '''
import json
import os
import sys

import anyio
from mcp.server.fastmcp import FastMCP

open(sys.argv[1], "w").write(str(os.getpid()))
server = FastMCP("stand-in", log_level="WARNING")


@server.tool()
async def run_query(sql: str) -> str:
    """Return one row, or create the file named after "sleep " and wait."""
    if sql.startswith("sleep "):
        open(sql.removeprefix("sleep "), "w").close()
        await anyio.sleep(3600)
    return json.dumps([{"orders": 42}])


@server.tool()
def get_table_schema(table_name: str) -> str:
    """Return no columns."""
    return json.dumps([])


server.run()
'''

ASK_AND_WAIT_FOR_CTRL_C = """
import asyncio
import json
import runpy
import sys
import time

from strands.models import Model

from workshop_common import bedrock
from workshop_common.tools import analytics

PHASE, PIDFILE, MARKER = sys.argv[1:4]


class BlockingStreamModel(Model):
    '''Streams as BedrockModel does: a blocking reader on a worker thread feeds a queue.

    The first turn waits, or calls run_query with a statement that makes the server wait; later
    turns answer in text.
    '''

    turns = 0

    def update_config(self, **model_config):
        return None

    def get_config(self):
        return {}

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        raise NotImplementedError
        yield

    def read(self, put):
        put({"messageStart": {"role": "assistant"}})
        if self.turns > 1:
            put({"contentBlockDelta": {"delta": {"text": "The query did not finish."}}})
            put({"contentBlockStop": {}})
            put({"messageStop": {"stopReason": "end_turn"}})
        elif PHASE == "while the model answers":
            open(MARKER, "w").close()
            time.sleep(3600)
        else:
            tool_use = {"toolUseId": "t1", "name": "run_query"}
            put({"contentBlockStart": {"start": {"toolUse": tool_use}}})
            sql = json.dumps({"sql": f"sleep {MARKER}"})
            put({"contentBlockDelta": {"delta": {"toolUse": {"input": sql}}}})
            put({"contentBlockStop": {}})
            put({"messageStop": {"stopReason": "tool_use"}})
        put(None)

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.turns += 1
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        put = lambda event: loop.call_soon_threadsafe(queue.put_nowait, event)
        reader = asyncio.create_task(asyncio.to_thread(self.read, put))
        while (event := await queue.get()) is not None:
            yield event
        await reader


SERVER = %(silent)r if PHASE == "while the server starts" else %(answering)r
analytics.server_command = lambda arguments: [sys.executable, "-c", SERVER, PIDFILE]
analytics.connection_details = lambda rds_client=None: %(connection)r
bedrock.agent_model = BlockingStreamModel
sys.argv = ["agent.py", "How many orders are there?"]
runpy.run_path(%(agent)r, run_name="__main__")
"""

REFUSED_AFTER_THE_SERVER_STARTS = """
import runpy
import sys

from botocore.exceptions import ClientError
from strands.models import Model

from workshop_common import bedrock
from workshop_common.tools import analytics


class RefusedModel(Model):
    '''Refuses every call, as Amazon Bedrock does for a model the account cannot use.'''

    def update_config(self, **model_config):
        return None

    def get_config(self):
        return {}

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        raise NotImplementedError
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        error = {"Code": "AccessDeniedException", "Message": "No access to the model."}
        raise ClientError({"Error": error}, "ConverseStream")
        yield


PIDFILE = sys.argv[1]
analytics.server_command = lambda arguments: [sys.executable, "-c", %(server)r, PIDFILE]
analytics.connection_details = lambda rds_client=None: %(connection)r
bedrock.agent_model = RefusedModel
sys.argv = ["agent.py", "How many orders are there?"]
runpy.run_path(%(agent)r, run_name="__main__")
"""

CTRL_C_INSIDE_STOP = ["during its join", "while it closes the loop", "during Strands' own stop"]
STOP_AND_PRESS_CTRL_C_INSIDE = """
import os
import signal
import sys

from workshop_common.tools import analytics

PLACE, PIDFILE = sys.argv[1:3]
PRESS_AT = {("during its join", 1), ("during Strands' own stop", 2)}
analytics.server_command = lambda arguments: [sys.executable, "-c", %(server)r, PIDFILE]
client = analytics.launch_client([])
client.start()
thread, loop = client._background_thread, client._background_thread_event_loop
join, close = thread.join, loop.close
joins = []


def join_then_maybe_press_ctrl_c(timeout=None):
    '''stop joins the thread first, then Strands' stop does.'''
    joins.append(timeout)
    if (PLACE, len(joins)) in PRESS_AT:
        os.kill(os.getpid(), signal.SIGINT)
    join(timeout)


def close_then_maybe_press_ctrl_c():
    close()
    if PLACE == "while it closes the loop":
        os.kill(os.getpid(), signal.SIGINT)


thread.join, loop.close = join_then_maybe_press_ctrl_c, close_then_maybe_press_ctrl_c
with analytics.stopping_on_ctrl_c():
    client.stop(None, None, None)
print("stop returned and the Ctrl-C handler never ran")
"""
CTRL_C_WITH_A_BROKEN_STDERR = """
import os
import signal
import sys
import threading
import time

from workshop_common.tools import analytics

PIDFILE = sys.argv[1]
analytics.server_command = lambda arguments: [sys.executable, "-c", %(server)r, PIDFILE]
client = analytics.launch_client([])
threading.Thread(target=client.start, daemon=True).start()
while not os.path.exists(PIDFILE):
    time.sleep(0.05)
reader, writer = os.pipe()
os.close(reader)
os.dup2(writer, sys.stderr.fileno())
with analytics.stopping_on_ctrl_c():
    os.kill(os.getpid(), signal.SIGINT)
    time.sleep(%(seconds)d)
print("the Ctrl-C handler returned")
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
    assert "may not help" in fix and "will not help" not in fix
    assert "`workshop-refresh-env`" in fix and "run the command again" not in fix
    assert "so look at the next cause" in fix and "there the cause" not in fix
    assert "If it reports nothing wrong" in fix and "execute-statement" in fix
    for outcome in (
        '`"longValue": 1`',
        "An error says what failed, such as a missing permission",
        '"Connect timeout on endpoint URL" or "Read timeout on endpoint URL"',
    ):
        assert outcome in fix


SERVER_START_FIX = (
    "The usual causes:\n"
    "- MCP_READER_SECRET_ARN points at an admin secret: the server refuses roles in "
    "rds_superuser, so use the mcp_reader secret (the McpReaderSecretArn output).\n"
    "- The secret cannot be read: check MCP_READER_SECRET_ARN and your Secrets Manager "
    "permissions.\n"
    "- DB_CLUSTER_ARN is wrong: check it in ~/.workshop/pg-env.sh.\n"
    "- The server was still installing its packages on a first start, so it did not answer "
    "within 120 seconds and printed no error line: run `uv sync --locked --project "
    "04-mcp-data-agent/mcp-server`, then start the agent again. On the workshop's Code Editor, "
    "setup already ran that command, so look at the next cause.\n"
    "- The server's AWS calls had not finished by then. Before it answers, it reads the reader "
    "secret from Secrets Manager, looks up the cluster and runs a query through the RDS Data "
    "API, so starting the agent again may not help. Run `workshop-refresh-env`: it calls Amazon "
    "RDS and Secrets Manager from this terminal and says which call failed and why. It does not "
    "read the reader secret or use the Data API. If it reports nothing wrong, run a query the "
    'way the server does: `aws rds-data execute-statement --resource-arn "$DB_CLUSTER_ARN" '
    '--secret-arn "$MCP_READER_SECRET_ARN" --database postgres --sql "SELECT 1" --region '
    '"$(echo "$DB_CLUSTER_ARN" | cut -d: -f4)" --cli-connect-timeout 10 --cli-read-timeout '
    '30`. When the query works, it prints JSON with `"longValue": 1`. An error says what failed, '
    'such as a missing permission or a secret it cannot read. "Connect timeout on endpoint URL" '
    'or "Read timeout on endpoint URL" means the Data API did not answer this host in time. Fix '
    "what either command reports. In the terminal that started this command or app, stop it, "
    "run `workshop-refresh-env` and `source ~/.workshop/pg-env.sh`, then start it again."
)


def test_the_whole_fix_ends_with_the_restart_wording_of_every_settings_fix():
    assert analytics.server_start_problem()["fix"] == SERVER_START_FIX


def data_api_check(fix: str) -> str:
    """Return the ``aws rds-data execute-statement`` command in ``fix``, without its backticks."""
    found = re.search(r"`(aws rds-data execute-statement [^`]*)`", fix)
    assert found, fix
    return found[1]


def arguments_for_aws(command: str) -> list[str]:
    """Return what bash passes to ``aws`` for ``command``, with ``aws`` stubbed to print them."""
    stub = "aws() { printf '%s\\n' \"$@\"; }\n"
    environment = {
        name: os.environ[name]
        for name in ("PATH", "DB_CLUSTER_ARN", "MCP_READER_SECRET_ARN", "AWS_REGION")
        if name in os.environ
    }
    shell = subprocess.run(
        ["bash", "-c", stub + command],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    return shell.stdout.splitlines()


@pytest.mark.parametrize("aws_region", ["us-west-1", None], ids=["other AWS_REGION", "unset"])
def test_the_data_api_check_uses_the_cluster_secret_database_and_region_the_server_gets(
    monkeypatch, aws_region
):
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", READER_SECRET)
    if aws_region is None:
        monkeypatch.delenv("AWS_REGION", raising=False)
    else:
        monkeypatch.setenv("AWS_REGION", aws_region)
    launched = []
    monkeypatch.setattr(analytics, "launch_client", launched.append)
    analytics.mcp_client()
    server = dict(zip(launched[0][::2], launched[0][1::2], strict=True))

    check = arguments_for_aws(data_api_check(analytics.server_start_problem()["fix"]))

    assert server["--region"] == analytics.cluster_region(CLUSTER_ARN) == "us-east-2"
    assert check[:2] == ["rds-data", "execute-statement"]
    assert dict(zip(check[2::2], check[3::2], strict=True)) == {
        "--resource-arn": server["--db_cluster_arn"],
        "--secret-arn": server["--secret_arn"],
        "--database": server["--database"],
        "--sql": "SELECT 1",
        "--region": server["--region"],
        "--cli-connect-timeout": "10",
        "--cli-read-timeout": "30",
    }


def test_every_dollar_sign_in_the_message_is_inside_a_code_span():
    problem = analytics.server_start_problem()
    text = f"{problem['error']}\n\n{problem['fix']}"

    assert "$" in text
    assert "$" not in re.sub(r"`[^`\n]*`", "", text)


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


def wait_for(path: Path, process: subprocess.Popen, seconds: float) -> None:
    """Wait until ``path`` exists, failing if ``process`` exits first or ``seconds`` pass."""
    deadline = time.monotonic() + seconds
    while not path.exists():
        assert process.poll() is None, process.communicate()[0]
        assert time.monotonic() < deadline, f"no {path.name} after {seconds} seconds"
        time.sleep(0.05)


@pytest.mark.parametrize("phase", CTRL_C_PHASES)
def test_ctrl_c_pressed_twice_stops_the_server_and_exits_130_with_one_line_and_no_traceback(
    tmp_path, monkeypatch, phase
):
    pidfile, marker, runner = tmp_path / "server.pid", tmp_path / "marker", tmp_path / "cli.py"
    runner.write_text(
        ASK_AND_WAIT_FOR_CTRL_C
        % {
            "silent": SILENT_SERVER,
            "answering": ANSWERING_SERVER,
            "connection": CONNECTION,
            "agent": str(LAB_DIR / "agent.py"),
        }
    )
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", READER_SECRET)
    monkeypatch.setenv("PYTHONPATH", f"{ROOT}:{LAB_DIR}")
    process = subprocess.Popen(
        [sys.executable, str(runner), phase, str(pidfile), str(marker)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=ROOT,
    )
    try:
        wait_for(pidfile if phase == "while the server starts" else marker, process, 30)
        process.send_signal(signal.SIGINT)
        sent = time.monotonic()
        time.sleep(0.2)
        process.send_signal(signal.SIGINT)
        output, _ = process.communicate(timeout=CTRL_C_SECONDS * 2)
        took = time.monotonic() - sent
    except subprocess.TimeoutExpired:
        process.kill()
        kill_if_running(pidfile)  # The server shares the CLI's stderr pipe and holds it open.
        pytest.fail(f"still running after Ctrl-C:\n{process.communicate()[0]}")
    finally:
        survived = kill_if_running(pidfile)

    assert process.returncode == 130, output
    assert not survived, output
    assert took < CTRL_C_SECONDS, output
    assert output.count(analytics.CTRL_C_LINE) == 1, output
    for noise in NOISE:
        assert noise not in output, output


@pytest.mark.parametrize("place", CTRL_C_INSIDE_STOP)
def test_ctrl_c_while_the_main_thread_is_inside_stop_still_stops_the_server_and_exits_130(
    tmp_path, monkeypatch, place
):
    pidfile, runner = tmp_path / "server.pid", tmp_path / "stop.py"
    runner.write_text(STOP_AND_PRESS_CTRL_C_INSIDE % {"server": ANSWERING_SERVER})
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    process = subprocess.Popen(
        [sys.executable, str(runner), place, str(pidfile)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=ROOT,
    )
    try:
        output, _ = process.communicate(timeout=CTRL_C_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        kill_if_running(pidfile)
        pytest.fail(f"still running {CTRL_C_SECONDS} s after Ctrl-C:\n{process.communicate()[0]}")
    finally:
        survived = kill_if_running(pidfile)

    assert process.returncode == 130, output
    assert pidfile.exists() and not survived, output
    assert output.count(analytics.CTRL_C_LINE) == 1, output
    for noise in (*NOISE, "did not stop cleanly", "stop returned"):
        assert noise not in output, output


def test_ctrl_c_with_a_stderr_nobody_reads_still_stops_the_server_and_exits_130(
    tmp_path, monkeypatch
):
    pidfile, runner = tmp_path / "server.pid", tmp_path / "cli.py"
    runner.write_text(
        CTRL_C_WITH_A_BROKEN_STDERR % {"server": SILENT_SERVER, "seconds": CTRL_C_SECONDS}
    )
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    process = subprocess.Popen(
        [sys.executable, str(runner), str(pidfile)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=ROOT,
    )
    try:
        output, _ = process.communicate(timeout=CTRL_C_SECONDS * 2)
    except subprocess.TimeoutExpired:
        process.kill()
        kill_if_running(pidfile)  # The server shares the CLI's stdout pipe and holds it open.
        pytest.fail(f"still running after Ctrl-C:\n{process.communicate()[0]}")
    finally:
        survived = kill_if_running(pidfile)

    assert process.returncode == 130, output
    assert pidfile.exists() and not survived, output
    assert "the Ctrl-C handler returned" not in output, output


# A server that outlives the end of its stdin, so only the client's own stop ends it.
OUTLIVING_SERVER = ANSWERING_SERVER.replace(
    "server.run()",
    "import threading, time\nthreading.Thread(target=time.sleep, args=(3600,)).start()\n"
    "server.run()",
)


def test_a_refused_model_call_stops_the_server_and_exits_1_with_the_bedrock_fix(
    tmp_path, monkeypatch
):
    pidfile, runner = tmp_path / "server.pid", tmp_path / "cli.py"
    runner.write_text(
        REFUSED_AFTER_THE_SERVER_STARTS
        % {"server": OUTLIVING_SERVER, "connection": CONNECTION, "agent": str(LAB_DIR / "agent.py")}
    )
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", READER_SECRET)
    monkeypatch.setenv("PYTHONPATH", f"{ROOT}:{LAB_DIR}")
    stdout, stderr = tmp_path / "stdout", tmp_path / "stderr"
    with stdout.open("w") as out, stderr.open("w") as err:
        process = subprocess.Popen(
            [sys.executable, str(runner), str(pidfile)], stdout=out, stderr=err, cwd=ROOT
        )
        try:
            process.wait(timeout=CTRL_C_SECONDS * 2)
        except subprocess.TimeoutExpired:
            process.kill()
            pytest.fail(f"still running after the refused call:\n{stderr.read_text()}")
        finally:
            survived = kill_if_running(pidfile)

    output = stdout.read_text() + stderr.read_text()
    assert process.returncode == 1, output
    assert pidfile.exists() and not survived, output
    refused = "Amazon Bedrock in us-west-2 refused the call to global.anthropic.claude-sonnet-5-5: "
    assert [line for line in stderr.read_text().splitlines() if line.startswith(refused)], output
    for noise in NOISE:
        assert noise not in output, output
