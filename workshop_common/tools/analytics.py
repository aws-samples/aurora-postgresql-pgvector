"""Lab 4: the PostgreSQL MCP server as a read-only tool provider for a Strands agent.

The AWS Labs PostgreSQL MCP server runs as its own process from its own locked project,
``04-mcp-data-agent/mcp-server``. It needs ``mcp`` 2, which the agents' environment (Strands
1.48.0, ``mcp`` 1.30.0) cannot hold, so the two never share an environment. The agent reaches it
over stdio and sees only ``run_query`` and ``get_table_schema``.

Read-only comes in layers: the ``mcp_reader`` database role (``setup_reader.py``), its
``default_transaction_read_only`` setting, a 10 second statement timeout, this tool allow-list,
``--privilege_check enforce`` and no ``--allow_write_query``.
"""

import logging
import math
import os
import re
import signal
import sys
import threading
import weakref
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import FrameType, TracebackType
from typing import Any

import anyio
import boto3
import psycopg
from anyio.abc import ObjectReceiveStream, ObjectSendStream
from botocore.exceptions import BotoCoreError, ClientError
from mcp import StdioServerParameters, stdio_client
from mcp.shared.message import SessionMessage
from mcp.types import JSONRPCError, JSONRPCResponse
from strands.tools.mcp import MCPClient
from strands.types.exceptions import MCPClientInitializationError, ToolProviderException

from workshop_common.restart import restart_with

SERVER_DIR = Path(__file__).resolve().parents[2] / "04-mcp-data-agent" / "mcp-server"
SERVER_LAUNCHER = SERVER_DIR / "start_server.py"
ALLOWED_TOOLS = ("run_query", "get_table_schema")
DATABASE = "postgres"
STARTUP_TIMEOUT_SECONDS = 120
SERVER_LOG_LEVEL = "WARNING"
STRANDS_START_LOGGERS = ("strands.tools.mcp.mcp_client", "strands.tools.registry")
STRANDS_STOP_STATE = ("_background_thread", "_background_thread_event_loop", "_close_future")
STRANDS_START_FAILURES = (
    "client failed to initialize",
    "client initialization timed out",
    "failed to start MCP client",
    "failed to load tool",
)
STRANDS_ENDED_CALL = "tool execution failed"
CTRL_C_LINE = "Ctrl-C: stopping the MCP server and exiting."
CTRL_C_EXIT_STATUS = 130
CLUSTER_ARN = re.compile(
    r"^arn:aws[\w-]*:rds:(?P<region>[a-z0-9-]+):\d{12}:cluster:(?P<id>[\w-]+)$"
)
SETUP_FIX = (
    "The workshop stack creates the cluster and the read-only reader secret, and "
    "`workshop-refresh-env` writes their ARNs to ~/.workshop/pg-env.sh. "
    + restart_with("`workshop-refresh-env` and `source ~/.workshop/pg-env.sh`")
)

READER_ROLE = "mcp_reader"
NOT_SEEDED = "the analytics views do not exist, so the orders are not seeded"
SEED_FIX = (
    "Finish Lab 4, task 1: run `uv run python 04-mcp-data-agent/seed_orders.py`, then "
    "`uv run python 04-mcp-data-agent/setup_reader.py`."
)
SEEDED_SQL = (
    "SELECT to_regclass('analytics.orders') IS NOT NULL, "
    "EXISTS (SELECT 1 FROM pg_roles WHERE rolname = %s)"
)


def cluster_region(cluster_arn: str) -> str | None:
    """Return the Region in an Aurora cluster ARN, or None when it is not a cluster ARN."""
    match = CLUSTER_ARN.match(cluster_arn)
    return match["region"] if match else None


def server_arguments(cluster_arn: str, secret_arn: str, region: str) -> list[str]:
    """Return the server's command-line arguments: Data API, read-only, privilege check on.

    There is no ``--allow_write_query``, so the server refuses any statement that writes, and
    ``--privilege_check enforce`` makes it refuse to start as a superuser.
    """
    return [
        "--connection_method", "RDS_API",
        "--db_type", "APG",
        "--db_cluster_arn", cluster_arn,
        "--secret_arn", secret_arn,
        "--database", DATABASE,
        "--region", region,
        "--privilege_check", "enforce",
    ]  # fmt: skip


def server_command(arguments: list[str]) -> list[str]:
    """Return the launch command: the server from its locked project, never a fetched ``latest``.

    ``SERVER_LAUNCHER`` runs the server's own ``main`` after it sets the Python log level (see
    ``server_environment``).
    """
    return [
        "uv", "run",
        "--project", str(SERVER_DIR),
        "--locked", "--quiet",
        "python", str(SERVER_LAUNCHER), *arguments,
    ]  # fmt: skip


def server_environment() -> dict[str, str]:
    """Return the environment of the server process: the AWS settings and a quiet log level.

    The MCP SDK passes almost nothing to the child process, so the ``AWS_*`` variables are
    copied. The server logs with loguru, which defaults to DEBUG and prints the server
    configuration, the cluster description and every SQL statement; ``LOGURU_LEVEL`` keeps
    warnings and errors, such as the line that says why the server refused to start. Botocore
    and the MCP SDK log through Python's logging, which mcp 2 sets to INFO; ``SERVER_LAUNCHER``
    sets it to ``MCP_SERVER_LOG_LEVEL``, so "Found credentials" and the like stay out.
    """
    environment = {name: value for name, value in os.environ.items() if name.startswith("AWS_")}
    environment["LOGURU_LEVEL"] = SERVER_LOG_LEVEL
    environment["MCP_SERVER_LOG_LEVEL"] = SERVER_LOG_LEVEL
    return environment


class McpServerNotStarted(Exception):
    """The PostgreSQL MCP server process did not start or did not answer its first request."""


class _MessageFilter(logging.Filter):
    """Drop log records whose message contains any of ``texts``."""

    def __init__(self, texts: tuple[str, ...]) -> None:
        super().__init__()
        self.texts = texts

    def filter(self, record: logging.LogRecord) -> bool:
        return not any(text in record.getMessage() for text in self.texts)


_START_FAILURE_LOGS = _MessageFilter(STRANDS_START_FAILURES)
_CTRL_C_LOGS = _MessageFilter((*STRANDS_START_FAILURES, STRANDS_ENDED_CALL))


class _PlainStopClient(MCPClient):
    """An ``MCPClient`` whose ``stop`` never leaves a coroutine that does not run.

    Strands 1.48.0 ``MCPClient.stop`` tells the background thread to close by handing its event
    loop a new ``_set_close_event`` coroutine. ``start`` calls ``stop`` itself when the server
    refuses to start, and by then that loop has ended or is in its last pass, so the coroutine
    never runs. Which of the two depends on how the threads race. If the loop has ended, closing
    the loop drops the coroutine and Python prints "coroutine ... was never awaited" at once, as
    on GitHub's Ubuntu runner. If the loop is in its last pass, the coroutine becomes a pending
    task that garbage collection frees later, with the same warning and "Task was destroyed but
    it is pending", as on macOS. Lab code cannot skip that ``stop`` call, so this ``stop`` sends
    the same signal as a plain function, which nothing warns about when it does not run. It then
    waits for the thread, closes the loop and leaves the rest of the cleanup to Strands.

    The client opens the server's stdio itself, so ``stop`` can also end a start that is still
    waiting for the server's answer, as the start-up deadline would (see ``_AnswerDeadline``).
    ``stop`` runs once at a time: a Ctrl-C stops the client on the main thread while a failed
    start stops it on Strands' worker thread, and only one of them may close the loop. The lock
    is reentrant because a Ctrl-C can also land while the main thread is itself inside
    ``stop``, and the handler then stops the client again on that thread.
    """

    def __init__(self, parameters: StdioServerParameters, seconds: float, **settings: Any) -> None:
        """Build the client and check that Strands still has the state ``stop`` uses.

        Args:
            parameters: The command that starts the server, and its environment.
            seconds: How long the server has to answer ``initialize`` before it is ended.
            **settings: The other ``MCPClient`` settings.

        Raises:
            RuntimeError: This Strands version lacks one of ``STRANDS_STOP_STATE``.
        """
        self._parameters, self._seconds = parameters, seconds
        self._answers: _AnswerDeadline | None = None
        self._stop_requested = False
        self._stopping = threading.RLock()
        super().__init__(self._open_stdio, startup_timeout=seconds, **settings)
        missing = [name for name in STRANDS_STOP_STATE if not hasattr(self, name)]
        if missing:
            raise RuntimeError(
                f"Strands' MCPClient has no {', '.join(missing)}, which _PlainStopClient in "
                "workshop_common/tools/analytics.py needs to stop it. Update _PlainStopClient "
                "for this Strands version, or delete it if MCPClient.stop no longer leaves "
                "_set_close_event unawaited."
            )
        _CLIENTS.add(self)

    @asynccontextmanager
    async def _open_stdio(
        self,
    ) -> AsyncIterator[tuple["_AnswerDeadline", ObjectSendStream[SessionMessage]]]:
        """Start the server over stdio; its messages end if it has not answered in time.

        Raises:
            RuntimeError: ``stop`` came before the server was launched, so it never is.
        """
        if self._stop_requested:
            raise RuntimeError("The MCP client was stopped before its server started.")
        deadline = anyio.current_time() + self._seconds
        async with stdio_client(self._parameters) as (read_stream, write_stream):
            self._answers = _AnswerDeadline(read_stream, deadline)
            if self._stop_requested:
                self._answers.give_up()
            yield self._answers, write_stream

    def stop(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """End a pending start or close the session, end the thread, then reset for reuse.

        Strands skips the cleanup while the interpreter exits, and so does this method. A call
        from another thread waits for one in progress, then finds the client stopped. A call
        from the Ctrl-C handler on the thread that is already stopping finishes the stop itself,
        so the loop is forgotten before it is closed and that call never uses a closed loop.

        Args:
            exc_type: The exception type, when a ``with`` block exits with an exception.
            exc_val: The exception, when a ``with`` block exits with an exception.
            exc_tb: The traceback, when a ``with`` block exits with an exception.

        Raises:
            RuntimeError: The connection to the server failed after it started (from Strands),
                or ``join`` refused a thread that Strands had not started yet. The stop flag
                is reset either way, so the next ``start`` is not ended at once.
        """
        with self._stopping:
            thread = self._background_thread
            if thread is not None and not sys.is_finalizing():
                self._stop_requested = True
                try:
                    self._end_the_thread(thread)
                finally:
                    self._answers, self._stop_requested = None, False
            super().stop(exc_type, exc_val, exc_tb)

    def _end_the_thread(self, thread: threading.Thread) -> None:
        loop = self._background_thread_event_loop
        if loop is not None:
            loop.call_soon_threadsafe(self._end_start_or_session)
        thread.join()
        loop, self._background_thread_event_loop = self._background_thread_event_loop, None
        if loop is not None:
            loop.close()

    def _end_start_or_session(self) -> None:
        """Release the background thread's wait; runs on that thread's event loop.

        A start still waiting for the server's answer ends as at the deadline, and a session
        ends when ``_close_future`` is resolved. If the thread has not opened stdio yet, or has
        not even made its loop when ``stop`` looks, ``_open_stdio`` sees ``_stop_requested``,
        which ``stop`` sets first, and ends the start instead: without launching the server
        if the flag is set by then, and before the server's first answer otherwise.
        """
        if self._answers is not None:
            self._answers.give_up()
        if self._close_future is not None and not self._close_future.done():
            self._close_future.set_result(None)


def _caused_by_failed_start(error: BaseException) -> bool:
    """Return True when ``error`` or a cause is the exception Strands raises for a failed start.

    ``Agent`` wraps it in a ``ValueError("Failed to load tool ...")``.
    """
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, (ToolProviderException, MCPClientInitializationError)):
            return True
        current = current.__cause__
    return False


def server_start_problem() -> dict[str, str]:
    """Return the ``{"error", "fix"}`` message shown when the MCP server does not start."""
    return _problem(
        "The PostgreSQL MCP server did not start. The server's error line in the terminal, if "
        "there is one, gives the reason.",
        "The usual causes:\n"
        "- MCP_READER_SECRET_ARN points at an admin secret: the server refuses roles in "
        "rds_superuser, so use the mcp_reader secret (the McpReaderSecretArn output).\n"
        "- The secret cannot be read: check MCP_READER_SECRET_ARN and your Secrets Manager "
        "permissions.\n"
        "- DB_CLUSTER_ARN is wrong: check it in ~/.workshop/pg-env.sh.\n"
        "- The server was still installing its packages on a first start, so it did not answer "
        f"within {STARTUP_TIMEOUT_SECONDS} seconds and printed no error line: run `uv sync "
        "--locked --project 04-mcp-data-agent/mcp-server`, then start the agent again. On the "
        "workshop's Code Editor, setup already ran that command, so look at the next cause.\n"
        "- The server's AWS calls had not finished by then. Before it answers, it reads the "
        "reader secret from Secrets Manager, looks up the cluster and runs a query through the "
        "RDS Data API, so starting the agent again may not help. Run `workshop-refresh-env`: "
        "it calls Amazon RDS and Secrets Manager from this terminal and says which call failed "
        "and why. It does not read the reader secret or use the Data API. If it reports nothing "
        "wrong, run a query the way the server does: `aws rds-data execute-statement "
        '--resource-arn "$DB_CLUSTER_ARN" --secret-arn "$MCP_READER_SECRET_ARN" '
        f'--database {DATABASE} --sql "SELECT 1" '
        '--region "$(echo "$DB_CLUSTER_ARN" | cut -d: -f4)" '
        "--cli-connect-timeout 10 --cli-read-timeout 30`. When the query works, it prints JSON "
        'with `"longValue": 1`. An error says what failed, such as a missing permission or a '
        'secret it cannot read. "Connect timeout on endpoint URL" or "Read timeout on endpoint '
        'URL" means the Data API did not answer this host in time. Fix what either command '
        "reports, then start the agent again. If you use the app, stop it and "
        "start it again from a terminal where you ran `workshop-refresh-env`, because the "
        "running app keeps the environment it started with.",
    )


@contextmanager
def reporting_a_failed_start() -> Iterator[None]:
    """Raise ``McpServerNotStarted`` for a failed MCP server start, and drop Strands' logs of it.

    Wrap the code that starts the client (building the ``Agent`` starts it). When the server
    exits at startup, the MCP SDK raises an exception group from its background thread and
    Strands logs it twice with ``logger.exception``, then raises ``ToolProviderException``.
    This block raises ``McpServerNotStarted`` from that exception, which keeps the original as
    its cause; the callers catch it and show ``server_start_problem`` instead of a traceback.
    Only the start-failure log records, which would print the traceback, are dropped, and only
    inside this block; the server's own stderr line and every other log record still reach the
    terminal. Any other exception leaves the block unchanged.
    """
    loggers = [logging.getLogger(name) for name in STRANDS_START_LOGGERS]
    for logger in loggers:
        logger.addFilter(_START_FAILURE_LOGS)
    try:
        yield
    except Exception as error:
        if not _caused_by_failed_start(error):
            raise
        raise McpServerNotStarted(str(error)) from error
    finally:
        for logger in loggers:
            logger.removeFilter(_START_FAILURE_LOGS)


class _AnswerDeadline(ObjectReceiveStream[SessionMessage | Exception]):
    """The server's messages, ended at ``deadline`` unless the server has answered by then.

    Strands builds its ``ClientSession`` without a read timeout and ``MCPClient`` has no setting
    for one. So after Strands' own start-up timeout its background thread keeps waiting in
    ``session.initialize()`` until the server answers or exits, and ``stop`` waits for that
    thread. Ending this stream at the deadline is what the MCP SDK sees when a server exits:
    the pending request fails with "Connection closed", Strands reports a failed start, and
    ``stdio_client`` closes the server's stdin and then ends its process group. The first
    JSON-RPC response, the answer to ``initialize``, removes the deadline; a notification does
    not. One case outlives the start: under ``uv run``, a server that answers during the 2
    seconds the MCP SDK waits after closing its stdin, and ignores that close, keeps running,
    because ``uv`` then exits and the SDK ends nothing more; the real server exits when its
    stdin closes.
    """

    def __init__(
        self, stream: ObjectReceiveStream[SessionMessage | Exception], deadline: float
    ) -> None:
        self._stream = stream
        self._deadline: float | None = deadline
        self._scope: anyio.CancelScope | None = None

    async def receive(self) -> SessionMessage | Exception:
        """Return the server's next message, or end the stream once the deadline has passed."""
        if self._deadline is None:
            return await self._stream.receive()
        with anyio.CancelScope(deadline=self._deadline) as self._scope:
            message = await self._stream.receive()
            if _is_answer(message):
                self._deadline = None
            return message
        raise anyio.EndOfStream

    def give_up(self) -> None:
        """End the wait for an answer now, as the deadline would; call it on the loop's thread."""
        if self._deadline is not None:
            self._deadline = -math.inf
            if self._scope is not None:
                self._scope.cancel()

    async def aclose(self) -> None:
        await self._stream.aclose()


def _is_answer(message: SessionMessage | Exception) -> bool:
    return isinstance(message, SessionMessage) and isinstance(
        message.message.root, (JSONRPCResponse, JSONRPCError)
    )


_CLIENTS: weakref.WeakSet[_PlainStopClient] = weakref.WeakSet()


@contextmanager
def stopping_on_ctrl_c() -> Iterator[None]:
    """While the block runs, Ctrl-C stops lab 4's MCP servers, prints one line and exits 130.

    A ``KeyboardInterrupt`` would wait for the rest of the question: Strands runs each question
    and each client start on a worker thread, ``BedrockModel`` reads its stream on another, and
    Python joins both before it exits. So the handler prints ``CTRL_C_LINE``, stops every client
    through ``stop``, which ends a pending start or an in-flight tool call and then the server's
    process, and exits with ``os._exit`` without waiting for the model's current response. A
    second Ctrl-C is ignored while the servers stop, which takes a few seconds at most.
    """
    previous = signal.signal(signal.SIGINT, _stop_servers_and_exit)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _stop_servers_and_exit(signum: int, frame: FrameType | None) -> None:
    """Print ``CTRL_C_LINE``, stop every client and exit, even if printing fails.

    A print raises when nobody reads stderr (``BrokenPipeError``) or when the signal landed
    while the main thread was writing to the same stream. Nothing can report that, so the
    clients still stop and the process still exits with ``CTRL_C_EXIT_STATUS``.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        print(CTRL_C_LINE, file=sys.stderr, flush=True)
    finally:
        try:
            _stop_clients()
        finally:
            os._exit(CTRL_C_EXIT_STATUS)


def _stop_clients() -> None:
    for name in STRANDS_START_LOGGERS:
        logging.getLogger(name).addFilter(_CTRL_C_LOGS)
    failures = []
    for client in list(_CLIENTS):
        try:
            client.stop(None, None, None)
        except Exception as error:
            failures.append(error)
    for error in failures:
        print(f"The MCP client did not stop cleanly: {error}", file=sys.stderr, flush=True)
    sys.stdout.flush()


def launch_client(arguments: list[str]) -> MCPClient:
    """Return an MCP client that starts the server with ``arguments`` and keeps two tools.

    The server also offers ``create_cluster`` and ``connect_to_database``; the allow-list hides
    them from the agent. With no ``--db_type`` among the arguments the server starts without
    connecting to a database, which is how the tests list its tools offline. The client's
    ``stop`` leaves nothing behind that Python warns about (see ``_PlainStopClient``). A server
    that has not answered within ``STARTUP_TIMEOUT_SECONDS`` is ended, so a start that fails
    returns by then plus the MCP SDK's few seconds of shutdown (see ``_AnswerDeadline``).
    """
    command = server_command(arguments)
    parameters = StdioServerParameters(
        command=command[0], args=command[1:], env=server_environment()
    )
    return _PlainStopClient(
        parameters, STARTUP_TIMEOUT_SECONDS, tool_filters={"allowed": list(ALLOWED_TOOLS)}
    )


def _missing_variables() -> list[str]:
    names = ("DB_CLUSTER_ARN", "MCP_READER_SECRET_ARN")
    return [name for name in names if not os.environ.get(name)]


def _problem(error: str, fix: str = SETUP_FIX) -> dict[str, str]:
    """Return ``{"error", "fix"}`` with the error ending in a full stop, whoever prints it."""
    return {"error": error if error.endswith(".") else f"{error}.", "fix": fix}


def settings_problem() -> dict[str, str] | None:
    """Return the ``{"error", "fix"}`` when the MCP server's settings are missing, else None.

    The settings are ``DB_CLUSTER_ARN``, which must be an Aurora cluster ARN, and
    ``MCP_READER_SECRET_ARN``.
    """
    missing = _missing_variables()
    if missing:
        verb = "is" if len(missing) == 1 else "are"
        return _problem(
            f"{' and '.join(missing)} {verb} not set, so the MCP server has no cluster to use"
        )
    cluster_arn = os.environ["DB_CLUSTER_ARN"]
    if cluster_region(cluster_arn) is None:
        return _problem(
            f"DB_CLUSTER_ARN is not an Aurora cluster ARN: {cluster_arn!r}",
            "Check DB_CLUSTER_ARN in ~/.workshop/pg-env.sh. " + SETUP_FIX,
        )
    return None


def seeded_problem(conn: psycopg.Connection) -> dict[str, str] | None:
    """Return the ``{"error", "fix"}`` when Lab 4, task 1 has not run on this database, else None.

    That task seeds the orders, which creates the ``analytics`` views, and creates the
    read-only ``mcp_reader`` role.
    """
    seeded, reader = conn.execute(SEEDED_SQL, (READER_ROLE,)).fetchone()
    if not seeded:
        return _problem(NOT_SEEDED, SEED_FIX)
    if not reader:
        return _problem(f"the {READER_ROLE} role does not exist", SEED_FIX)
    return None


def mcp_client() -> MCPClient | dict[str, str]:
    """Return the MCP client for the workshop cluster, built from the environment.

    The server's Region is the cluster's own, read from ``DB_CLUSTER_ARN``, not the Region of
    the Bedrock model.

    Returns:
        An ``MCPClient``, or ``{"error", "fix"}`` when ``DB_CLUSTER_ARN`` or
        ``MCP_READER_SECRET_ARN`` is unset or ``DB_CLUSTER_ARN`` is not an Aurora cluster ARN.
    """
    problem = settings_problem()
    if problem:
        return problem
    cluster_arn = os.environ["DB_CLUSTER_ARN"]
    region = cluster_region(cluster_arn)
    arguments = server_arguments(cluster_arn, os.environ["MCP_READER_SECRET_ARN"], region)
    return launch_client(arguments)


def connection_details(rds_client: Any = None) -> dict[str, str]:
    """Return the values every ``run_query`` and ``get_table_schema`` call must carry.

    The server keys its connection on the cluster's writer endpoint, which it reads from
    Amazon RDS at startup, so the agent has to repeat that endpoint in each call.

    Args:
        rds_client: An Amazon RDS client; built for the cluster's Region when omitted.

    Returns:
        ``connection_method``, ``cluster_identifier``, ``db_endpoint`` and ``database``, or
        ``{"error", "fix"}`` when the cluster ARN is missing or malformed or the cluster cannot
        be described.
    """
    cluster_arn = os.environ.get("DB_CLUSTER_ARN", "")
    match = CLUSTER_ARN.match(cluster_arn)
    if not match:
        return _problem(f"DB_CLUSTER_ARN is not set to an Aurora cluster ARN: {cluster_arn!r}")
    identifier = match["id"]
    client = rds_client or boto3.client("rds", region_name=match["region"])
    try:
        clusters = client.describe_db_clusters(DBClusterIdentifier=identifier)["DBClusters"]
    except (BotoCoreError, ClientError) as error:
        return _problem(
            f"could not describe the cluster {identifier}: {error}",
            "Check that DB_CLUSTER_ARN names this workshop's cluster and that your role has "
            "rds:DescribeDBClusters on it.",
        )
    return {
        "connection_method": "rdsapi",
        "cluster_identifier": identifier,
        "db_endpoint": clusters[0]["Endpoint"],
        "database": DATABASE,
    }
