"""Tests for the lab 4 MCP client factory, its stop paths and the cluster lookup."""

import asyncio
import gc
import logging
import os
import signal
import sys
import threading
import time
import warnings
from unittest.mock import MagicMock

import boto3
import pytest
from botocore.stub import Stubber
from mcp import StdioServerParameters, stdio_client
from strands.tools.mcp import MCPClient
from strands.types.exceptions import MCPClientInitializationError

from workshop_common.tools import analytics

CLUSTER_ARN = "arn:aws:rds:us-east-2:123456789012:cluster:apgpg-cluster"
SECRET_ARN = "arn:aws:secretsmanager:us-east-2:123456789012:secret:apgpg-mcp-reader-AbCdEf"
STRANDS_MCP_LOG = "strands.tools.mcp.mcp_client"
STOP_SECONDS = 15
ANSWERED_DEADLINE_SECONDS = 5
CLOSE_COROUTINE_WARNING = "coroutine 'MCPClient.stop.<locals>._set_close_event' was never awaited"
REFUSING_SERVER = "import sys; print('refused', file=sys.stderr); sys.exit(3)"
NOTIFY_THEN_STALL = """
import json
import os
import time

open(%(pidfile)r, "w").write(str(os.getpid()))
log = {"level": "info", "data": "starting"}
print(json.dumps({"jsonrpc": "2.0", "method": "notifications/message", "params": log}))
time.sleep(3600)
"""
FAKE_SERVER = '''
import os
from pathlib import Path

import anyio
from mcp.server.fastmcp import FastMCP

server = FastMCP("fake", log_level="WARNING")


@server.tool()
async def run_query(sql: str) -> str:
    """Return the statement; "exit" ends the server, "sleep <path>" creates path and waits."""
    if sql == "exit":
        os._exit(0)
    if sql.startswith("sleep "):
        Path(sql.removeprefix("sleep ")).touch()
        await anyio.sleep(60)
    return sql


@server.tool()
def get_table_schema(table_name: str) -> str:
    """Return the table name."""
    return table_name


@server.tool()
def server_pid() -> int:
    """Return this server's process id; lab 4's allow-list hides this tool."""
    return os.getpid()


server.run()
'''


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", SECRET_ARN)
    monkeypatch.setenv("AWS_REGION", "us-west-2")


def test_the_server_arguments_are_read_only_and_enforce_least_privilege():
    arguments = analytics.server_arguments(CLUSTER_ARN, SECRET_ARN, "us-east-2")

    assert arguments == [
        "--connection_method", "RDS_API",
        "--db_type", "APG",
        "--db_cluster_arn", CLUSTER_ARN,
        "--secret_arn", SECRET_ARN,
        "--database", "postgres",
        "--region", "us-east-2",
        "--privilege_check", "enforce",
    ]  # fmt: skip
    assert "--allow_write_query" not in arguments


def test_the_launch_command_runs_the_locked_project_and_never_fetches_latest():
    command = analytics.server_command(["--privilege_check", "enforce"])

    assert command[:2] == ["uv", "run"]
    assert "--locked" in command and "--project" in command
    assert str(analytics.SERVER_DIR) in command
    assert command[command.index("--quiet") + 1 :] == [
        "python",
        str(analytics.SERVER_DIR / "start_server.py"),
        "--privilege_check",
        "enforce",
    ]
    assert "uvx" not in command and not any("latest" in part for part in command)


def test_a_client_is_built_from_the_environment(configured):
    client = analytics.mcp_client()

    assert isinstance(client, MCPClient)


@pytest.mark.parametrize("missing", ["DB_CLUSTER_ARN", "MCP_READER_SECRET_ARN"])
def test_a_missing_variable_returns_the_error_dict_naming_the_stack_and_the_refresh(
    configured, monkeypatch, missing
):
    monkeypatch.delenv(missing)

    problem = analytics.mcp_client()

    assert problem["error"].startswith(f"{missing} is not set, ")
    assert problem["fix"].startswith("The workshop stack creates the cluster and the read-only")
    assert "`workshop-refresh-env` writes their ARNs" in problem["fix"]


def test_a_malformed_cluster_arn_returns_the_error_dict(configured, monkeypatch):
    monkeypatch.setenv("DB_CLUSTER_ARN", "apgpg-cluster")

    problem = analytics.mcp_client()

    assert "DB_CLUSTER_ARN" in problem["error"] and "apgpg-cluster" in problem["error"]
    assert "fix" in problem


def test_the_server_region_is_the_clusters_not_the_model_region(configured):
    assert analytics.cluster_region(CLUSTER_ARN) == "us-east-2"
    assert analytics.cluster_region("arn:aws:rds:us-west-2:1:db:x") is None


def clear_aws_variables(monkeypatch):
    for name in [name for name in os.environ if name.startswith("AWS_")]:
        monkeypatch.delenv(name)


def test_only_aws_variables_reach_the_server_process(monkeypatch):
    clear_aws_variables(monkeypatch)
    monkeypatch.setenv("AWS_PROFILE", "workshop")
    monkeypatch.setenv("PGPASSWORD", "do-not-forward")

    forwarded = analytics.server_environment()

    assert forwarded["AWS_PROFILE"] == "workshop"
    assert "PGPASSWORD" not in forwarded


def test_the_server_logs_at_warning_so_the_terminal_shows_only_problems(monkeypatch):
    clear_aws_variables(monkeypatch)
    monkeypatch.setenv("AWS_PROFILE", "workshop")
    monkeypatch.setenv("AWS_REGION", "us-east-2")
    monkeypatch.setenv("PGPASSWORD", "do-not-forward")
    monkeypatch.setenv("LOGURU_LEVEL", "DEBUG")

    forwarded = analytics.server_environment()

    assert forwarded["LOGURU_LEVEL"] == "WARNING"
    assert forwarded["MCP_SERVER_LOG_LEVEL"] == "WARNING"
    assert set(forwarded) == {"AWS_PROFILE", "AWS_REGION", "LOGURU_LEVEL", "MCP_SERVER_LOG_LEVEL"}


def stubbed_rds(response=None, error=None):
    client = boto3.client(
        "rds", region_name="us-east-2", aws_access_key_id="t", aws_secret_access_key="t"
    )
    stubber = Stubber(client)
    expected = {"DBClusterIdentifier": "apgpg-cluster"}
    if error:
        stubber.add_client_error("describe_db_clusters", error, expected_params=expected)
    else:
        stubber.add_response("describe_db_clusters", response, expected)
    stubber.activate()
    return client


def test_the_connection_details_name_the_cluster_endpoint_the_server_keys_on(configured):
    client = stubbed_rds({"DBClusters": [{"Endpoint": "apgpg-cluster.cluster-x.rds.example"}]})

    details = analytics.connection_details(rds_client=client)

    assert details == {
        "connection_method": "rdsapi",
        "cluster_identifier": "apgpg-cluster",
        "db_endpoint": "apgpg-cluster.cluster-x.rds.example",
        "database": "postgres",
    }


def test_a_cluster_that_cannot_be_described_returns_the_error_dict(configured):
    client = stubbed_rds(error="DBClusterNotFoundFault")

    problem = analytics.connection_details(rds_client=client)

    assert "apgpg-cluster" in problem["error"] and "fix" in problem


def test_the_connection_details_need_the_cluster_arn(monkeypatch):
    monkeypatch.delenv("DB_CLUSTER_ARN", raising=False)

    problem = analytics.connection_details()

    assert "DB_CLUSTER_ARN" in problem["error"]
    assert "`workshop-refresh-env` writes their ARNs" in problem["fix"]


@pytest.fixture
def serve(monkeypatch):
    """Return a factory for lab 4's client that runs ``script`` with this Python instead of uv."""

    def launch(script: str) -> MCPClient:
        command = [sys.executable, "-c", script]
        monkeypatch.setattr(analytics, "server_command", lambda arguments: command)
        return analytics.launch_client([])

    return launch


def strands_client(script: str) -> MCPClient:
    """Return Strands' own ``MCPClient`` for a server that runs ``script`` with this Python."""
    parameters = StdioServerParameters(command=sys.executable, args=["-c", script])
    return MCPClient(lambda: stdio_client(parameters))


@pytest.fixture(params=["Strands MCPClient", "lab 4 client"])
def either_client(request, serve):
    """Return a client factory, once for Strands' ``MCPClient`` and once for lab 4's."""
    return serve if request.param == "lab 4 client" else strands_client


def finishes_within(seconds: float, action):
    """Return ``action()``, and fail if it is still running after ``seconds``.

    A lost close signal leaves ``stop`` waiting for the background thread forever; this turns
    that hang into a failure in seconds. An exception from ``action`` is raised again here.
    """
    outcome = {}

    def run() -> None:
        try:
            outcome["value"] = action()
        except BaseException as error:
            outcome["error"] = error

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), f"still waiting after {seconds} seconds"
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def start(client: MCPClient) -> None:
    finishes_within(STOP_SECONDS, client.start)


def stop(client: MCPClient) -> None:
    finishes_within(STOP_SECONDS, lambda: client.stop(None, None, None))


def server_pid(client: MCPClient) -> int:
    return int(client.call_tool_sync("pid", "server_pid", {})["content"][0]["text"])


def is_gone(pid: int, seconds: float = 2.0) -> bool:
    """Return True once no process ``pid`` exists; a killed child lingers until it is reaped."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)


def wait_for(path) -> None:
    while not path.exists():
        time.sleep(0.05)


class JoinBeforeStop(logging.Filter):
    """Wait for the client's background thread to end when Strands logs a failed start.

    Strands logs "client failed to initialize" just before it calls ``stop``, so joining here
    ends the event loop before ``stop`` runs: the order GitHub's Ubuntu runner showed.
    """

    def __init__(self, client: MCPClient) -> None:
        super().__init__()
        self.client = client
        self.joined = False

    def filter(self, record: logging.LogRecord) -> bool:
        if record.getMessage() == "client failed to initialize":
            self.client._background_thread.join()
            self.joined = True
        return True


@pytest.fixture
def loop_ends_before_stop():
    """Return a function that makes a client's failed start end its event loop before ``stop``."""
    strands_log = logging.getLogger(STRANDS_MCP_LOG)
    added = []

    def force(client: MCPClient) -> JoinBeforeStop:
        added.append(JoinBeforeStop(client))
        strands_log.addFilter(added[-1])
        return added[-1]

    yield force
    for joining in added:
        strands_log.removeFilter(joining)


def runtime_warnings(caught) -> list[str]:
    return [str(found.message) for found in caught if issubclass(found.category, RuntimeWarning)]


def test_a_started_strands_client_has_the_state_lab_4s_stop_uses():
    client = strands_client(FAKE_SERVER)
    start(client)
    try:
        assert isinstance(client._background_thread, threading.Thread)
        assert isinstance(client._background_thread_event_loop, asyncio.AbstractEventLoop)
        assert isinstance(client._close_future, asyncio.Future)
    finally:
        stop(client)


@pytest.mark.parametrize("name", analytics.STRANDS_STOP_STATE)
def test_launch_client_fails_at_once_when_strands_lacks_the_state_its_stop_uses(
    monkeypatch, name
):
    build = MCPClient.__init__

    def build_without(self, *arguments, **keywords):
        build(self, *arguments, **keywords)
        delattr(self, name)

    monkeypatch.setattr(MCPClient, "__init__", build_without)

    with pytest.raises(RuntimeError, match=name):
        analytics.launch_client([])


def test_strands_still_leaves_its_close_coroutine_unawaited_so_lab_4_needs_its_own_stop(
    loop_ends_before_stop,
):
    client = strands_client(REFUSING_SERVER)
    joining = loop_ends_before_stop(client)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(MCPClientInitializationError):
            start(client)
        gc.collect()

    assert joining.joined
    assert CLOSE_COROUTINE_WARNING in runtime_warnings(caught), (
        "Strands' MCPClient.stop no longer leaves _set_close_event unawaited: delete "
        "_PlainStopClient from workshop_common/tools/analytics.py and build a plain MCPClient."
    )


@pytest.mark.parametrize(
    "loop_ends_first", [False, True], ids=["as it happens", "loop ends before stop"]
)
def test_a_refused_start_leaves_no_unawaited_coroutine_or_pending_task(
    serve, loop_ends_before_stop, caplog, loop_ends_first
):
    client = serve(REFUSING_SERVER)
    joining = loop_ends_before_stop(client) if loop_ends_first else None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(MCPClientInitializationError):
            start(client)
        gc.collect()

    assert joining is None or joining.joined
    assert runtime_warnings(caught) == []
    assert "Task was destroyed" not in caplog.text


def test_a_normal_stop_closes_the_session_and_ends_its_thread_and_the_server(serve):
    before = set(threading.enumerate())
    client = serve(FAKE_SERVER)

    def use_then_leave():
        with client:
            names = {tool.tool_name for tool in client.list_tools_sync()}
            answer = client.call_tool_sync("call-1", "run_query", {"sql": "SELECT 1"})
            return names, answer, server_pid(client)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        names, answer, pid = finishes_within(STOP_SECONDS, use_then_leave)
        gc.collect()

    assert names == {"run_query", "get_table_schema"}
    assert answer["status"] == "success" and answer["content"][0]["text"] == "SELECT 1"
    assert set(threading.enumerate()) - before == set()
    assert is_gone(pid)
    assert runtime_warnings(caught) == []


def test_a_second_stop_returns_and_the_client_stays_stopped(either_client):
    client = either_client(FAKE_SERVER)
    start(client)
    pid = server_pid(client)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stop(client)
        stop(client)
        gc.collect()

    with pytest.raises(MCPClientInitializationError):
        client.list_tools_sync()
    assert is_gone(pid)
    assert runtime_warnings(caught) == []


def test_a_stop_during_a_tool_call_ends_the_call_with_an_error_and_ends_the_server(
    either_client, tmp_path
):
    client = either_client(FAKE_SERVER)
    start(client)
    pid = server_pid(client)
    sleeping = tmp_path / "sleeping"
    results = []

    def call() -> None:
        results.append(client.call_tool_sync("call-1", "run_query", {"sql": f"sleep {sleeping}"}))

    calling = threading.Thread(target=call, daemon=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calling.start()
        finishes_within(STOP_SECONDS, lambda: wait_for(sleeping))
        stop(client)
        calling.join(STOP_SECONDS)
        gc.collect()

    assert not calling.is_alive()
    assert results[0]["status"] == "error"
    assert "Connection to the MCP server was closed" in results[0]["content"][0]["text"]
    assert is_gone(pid)
    assert runtime_warnings(caught) == []


def test_a_stop_after_the_server_died_mid_session_leaves_no_unawaited_coroutine(serve, caplog):
    client = serve(FAKE_SERVER)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        start(client)
        died = client.call_tool_sync("call-1", "run_query", {"sql": "exit"})
        stop(client)
        gc.collect()

    assert died["status"] == "error"
    assert runtime_warnings(caught) == []
    assert "Task was destroyed" not in caplog.text


def test_a_stop_during_interpreter_exit_leaves_the_session_to_end_with_the_process(
    serve, monkeypatch
):
    client = serve(FAKE_SERVER)
    start(client)
    try:
        with monkeypatch.context() as finalizing:
            finalizing.setattr(sys, "is_finalizing", lambda: True)
            stop(client)
        still_listed = {tool.tool_name for tool in client.list_tools_sync()}
    finally:
        stop(client)

    assert still_listed == {"run_query", "get_table_schema"}


def kill_if_running(pidfile) -> bool:
    """Return whether the server whose pid is in ``pidfile`` is still running, and kill it if so."""
    if not pidfile.exists():
        return False
    pid = int(pidfile.read_text())
    if is_gone(pid):
        return False
    os.kill(pid, signal.SIGKILL)
    return True


def test_a_server_that_only_sends_a_notification_is_ended_at_the_startup_deadline(
    serve, monkeypatch, tmp_path
):
    monkeypatch.setattr(analytics, "STARTUP_TIMEOUT_SECONDS", 2)
    pidfile = tmp_path / "server.pid"
    client = serve(NOTIFY_THEN_STALL % {"pidfile": str(pidfile)})

    try:
        with pytest.raises(MCPClientInitializationError):
            start(client)
    finally:
        survived = kill_if_running(pidfile)

    assert pidfile.exists() and not survived


def test_a_server_that_answered_is_not_cut_off_when_the_startup_deadline_passes(
    serve, monkeypatch
):
    monkeypatch.setattr(analytics, "STARTUP_TIMEOUT_SECONDS", ANSWERED_DEADLINE_SECONDS)
    client = serve(FAKE_SERVER)
    started = time.monotonic()
    start(client)
    try:
        time.sleep(max(0.0, started + ANSWERED_DEADLINE_SECONDS + 0.5 - time.monotonic()))
        answer = client.call_tool_sync("call-1", "run_query", {"sql": "SELECT 1"})
    finally:
        stop(client)

    assert answer["status"] == "success" and answer["content"][0]["text"] == "SELECT 1"


def test_a_stop_while_the_start_waits_for_an_answer_ends_the_start_and_the_server(
    serve, tmp_path
):
    pidfile = tmp_path / "server.pid"
    client = serve(NOTIFY_THEN_STALL % {"pidfile": str(pidfile)})
    failures = []

    def start_and_keep_the_error() -> None:
        try:
            client.start()
        except MCPClientInitializationError as error:
            failures.append(error)

    starting = threading.Thread(target=start_and_keep_the_error, daemon=True)
    starting.start()
    try:
        wait_for(pidfile)
        stop(client)
        starting.join(STOP_SECONDS)
    finally:
        survived = kill_if_running(pidfile)

    assert not starting.is_alive() and len(failures) == 1
    assert not survived


def test_a_stop_before_the_background_loop_exists_still_ends_the_start(
    serve, monkeypatch, tmp_path
):
    pidfile = tmp_path / "server.pid"
    client = serve(NOTIFY_THEN_STALL % {"pidfile": str(pidfile)})
    make_the_loop = client._background_task
    loop_seen_by_stop = []

    def make_the_loop_late() -> None:
        time.sleep(0.5)
        make_the_loop()

    monkeypatch.setattr(client, "_background_task", make_the_loop_late)
    failures = []

    def start_and_keep_the_error() -> None:
        try:
            client.start()
        except MCPClientInitializationError as error:
            failures.append(error)

    starting = threading.Thread(target=start_and_keep_the_error, daemon=True)
    starting.start()
    try:
        while client._background_thread is None or not client._background_thread.is_alive():
            time.sleep(0.01)
        loop_seen_by_stop.append(client._background_thread_event_loop)
        stop(client)
        starting.join(STOP_SECONDS)
    finally:
        survived = kill_if_running(pidfile)

    assert loop_seen_by_stop == [None]
    assert not starting.is_alive() and len(failures) == 1
    assert not pidfile.exists() and not survived


def test_two_stops_at_once_take_turns_and_both_return(serve):
    client = serve(FAKE_SERVER)
    start(client)
    pid = server_pid(client)
    join = client._background_thread.join
    inside, first_in, overlapped, errors = [], threading.Event(), threading.Event(), []

    def join_after_giving_the_other_stop_a_second(timeout=None) -> None:
        inside.append(threading.current_thread().name)
        if len(inside) > 1:
            overlapped.set()
        if not first_in.is_set():
            first_in.set()
            overlapped.wait(1.0)
        try:
            join(timeout)
        finally:
            inside.remove(threading.current_thread().name)

    def stop_and_keep_the_error() -> None:
        try:
            client.stop(None, None, None)
        except BaseException as error:
            errors.append(error)

    client._background_thread.join = join_after_giving_the_other_stop_a_second
    first = threading.Thread(target=stop_and_keep_the_error, name="first", daemon=True)
    second = threading.Thread(target=stop_and_keep_the_error, name="second", daemon=True)
    first.start()
    assert first_in.wait(STOP_SECONDS)
    second.start()
    first.join(STOP_SECONDS)
    second.join(STOP_SECONDS)

    assert not overlapped.is_set()
    assert not first.is_alive() and not second.is_alive() and errors == []
    assert is_gone(pid)


def test_a_stop_whose_join_raises_does_not_make_the_next_start_fail(serve):
    client = serve(FAKE_SERVER)
    client._background_thread = threading.Thread(target=client._background_task, daemon=True)
    with pytest.raises(RuntimeError, match="cannot join thread before it is started"):
        client.stop(None, None, None)

    start(client)
    try:
        answer = client.call_tool_sync("call-1", "run_query", {"sql": "SELECT 1"})
    finally:
        stop(client)

    assert answer["status"] == "success" and answer["content"][0]["text"] == "SELECT 1"


@pytest.fixture
def ctrl_c_handler_undone():
    """Undo what the Ctrl-C handler changes in the process, since its ``os._exit`` is patched."""
    previous = signal.getsignal(signal.SIGINT)
    yield
    signal.signal(signal.SIGINT, previous)
    for name in analytics.STRANDS_START_LOGGERS:
        logging.getLogger(name).removeFilter(analytics._CTRL_C_LOGS)


def test_ctrl_c_stops_every_client_reports_one_that_fails_and_exits_130(
    monkeypatch, capsys, ctrl_c_handler_undone
):
    exits = []
    monkeypatch.setattr(analytics.os, "_exit", exits.append)
    failing, stopping = MagicMock(), MagicMock()
    failing.stop.side_effect = RuntimeError("Connection to the MCP server was closed")
    monkeypatch.setattr(analytics, "_CLIENTS", [failing, stopping])

    analytics._stop_servers_and_exit(signal.SIGINT, None)

    assert exits == [analytics.CTRL_C_EXIT_STATUS] == [130]
    stopping.stop.assert_called_once_with(None, None, None)
    assert capsys.readouterr().err == (
        f"{analytics.CTRL_C_LINE}\n"
        "The MCP client did not stop cleanly: Connection to the MCP server was closed\n"
    )
    assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN


def test_stopping_on_ctrl_c_handles_sigint_only_inside_the_block():
    before = signal.getsignal(signal.SIGINT)

    with analytics.stopping_on_ctrl_c():
        inside = signal.getsignal(signal.SIGINT)

    assert inside is analytics._stop_servers_and_exit
    assert signal.getsignal(signal.SIGINT) is before
