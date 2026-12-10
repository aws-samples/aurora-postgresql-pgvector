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
import os
import re
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from mcp import StdioServerParameters, stdio_client
from strands.tools.mcp import MCPClient
from strands.types.exceptions import MCPClientInitializationError, ToolProviderException

SERVER_DIR = Path(__file__).resolve().parents[2] / "04-mcp-data-agent" / "mcp-server"
SERVER_PROGRAM = "awslabs.postgres-mcp-server"
ALLOWED_TOOLS = ("run_query", "get_table_schema")
DATABASE = "postgres"
STARTUP_TIMEOUT_SECONDS = 120
SERVER_LOG_LEVEL = "WARNING"
STRANDS_START_LOGGERS = ("strands.tools.mcp.mcp_client", "strands.tools.registry")
CLOSE_COROUTINE = "MCPClient.stop.<locals>._set_close_event"
STRANDS_START_FAILURES = (
    "client failed to initialize",
    "client initialization timed out",
    "failed to start MCP client",
    "failed to load tool",
)
CLUSTER_ARN = re.compile(
    r"^arn:aws[\w-]*:rds:(?P<region>[a-z0-9-]+):\d{12}:cluster:(?P<id>[\w-]+)$"
)
SETUP_FIX = (
    "Finish module 5, task 1: it creates the read-only reader secret and puts DB_CLUSTER_ARN and "
    "MCP_READER_SECRET_ARN in ~/.workshop/pg-env.sh. Then run `source ~/.workshop/pg-env.sh` "
    "in the terminal that starts this agent."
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
    """Return the launch command: the server from its locked project, never a fetched ``latest``."""
    return [
        "uv", "run",
        "--project", str(SERVER_DIR),
        "--locked", "--quiet",
        SERVER_PROGRAM, *arguments,
    ]  # fmt: skip


def server_environment() -> dict[str, str]:
    """Return the environment of the server process: the AWS settings and a quiet log level.

    The MCP SDK passes almost nothing to the child process, so the ``AWS_*`` variables are
    copied. The server logs with loguru, which defaults to DEBUG and prints the server
    configuration, the cluster description and every SQL statement; ``LOGURU_LEVEL`` keeps
    warnings and errors, such as the line that says why the server refused to start.
    """
    environment = {name: value for name, value in os.environ.items() if name.startswith("AWS_")}
    environment["LOGURU_LEVEL"] = SERVER_LOG_LEVEL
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
_ABANDONED_CLOSE_LOGS = _MessageFilter((CLOSE_COROUTINE,))


def _hush_abandoned_close() -> None:
    """Silence the leftover of Strands' failed-start cleanup, which would print at exit.

    ``MCPClient.stop`` schedules a small coroutine on the background thread's event loop after
    that loop has already ended, so Python later warns that it "was never awaited" and asyncio
    logs "Task was destroyed but it is pending". Both name ``_set_close_event`` and are harmless.
    """
    warnings.filterwarnings(
        "ignore", message=f".*{re.escape(CLOSE_COROUTINE)}.*", category=RuntimeWarning
    )
    logging.getLogger("asyncio").addFilter(_ABANDONED_CLOSE_LOGS)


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
        f"- The server did not answer within {STARTUP_TIMEOUT_SECONDS} seconds and printed no "
        "error line: the first run may still be installing the server's packages, so run the "
        "command again.",
    )


@contextmanager
def reporting_a_failed_start() -> Iterator[None]:
    """Turn a failed MCP server start into ``McpServerNotStarted`` and keep the traceback out.

    Wrap the code that starts the client (building the ``Agent`` starts it). When the server
    exits at startup, the MCP SDK raises an exception group from its background thread and
    Strands logs it twice with ``logger.exception``, then raises ``ToolProviderException``.
    Only those start-failure log records are dropped, and only inside this block; the server's
    own stderr line and every other log record still reach the terminal. After a failed start it
    also silences the cleanup leftover described in ``_hush_abandoned_close``.
    """
    loggers = [logging.getLogger(name) for name in STRANDS_START_LOGGERS]
    for logger in loggers:
        logger.addFilter(_START_FAILURE_LOGS)
    try:
        yield
    except Exception as error:
        if not _caused_by_failed_start(error):
            raise
        _hush_abandoned_close()
        raise McpServerNotStarted(str(error)) from error
    finally:
        for logger in loggers:
            logger.removeFilter(_START_FAILURE_LOGS)


def launch_client(arguments: list[str]) -> MCPClient:
    """Return an MCP client that starts the server with ``arguments`` and keeps two tools.

    The server also offers ``create_cluster`` and ``connect_to_database``; the allow-list hides
    them from the agent. With no ``--db_type`` among the arguments the server starts without
    connecting to a database, which is how the tests list its tools offline.
    """
    command = server_command(arguments)
    parameters = StdioServerParameters(
        command=command[0], args=command[1:], env=server_environment()
    )
    return MCPClient(
        lambda: stdio_client(parameters),
        startup_timeout=STARTUP_TIMEOUT_SECONDS,
        tool_filters={"allowed": list(ALLOWED_TOOLS)},
    )


def _missing_variables() -> list[str]:
    names = ("DB_CLUSTER_ARN", "MCP_READER_SECRET_ARN")
    return [name for name in names if not os.environ.get(name)]


def _problem(error: str, fix: str = SETUP_FIX) -> dict[str, str]:
    """Return ``{"error", "fix"}`` with the error ending in a full stop, whoever prints it."""
    return {"error": error if error.endswith(".") else f"{error}.", "fix": fix}


def mcp_client() -> MCPClient | dict[str, str]:
    """Return the MCP client for the workshop cluster, built from the environment.

    The server's Region is the cluster's own, read from ``DB_CLUSTER_ARN``, not the Region of
    the Bedrock model.

    Returns:
        An ``MCPClient``, or ``{"error", "fix"}`` when ``DB_CLUSTER_ARN`` or
        ``MCP_READER_SECRET_ARN`` is unset or ``DB_CLUSTER_ARN`` is not an Aurora cluster ARN.
    """
    missing = _missing_variables()
    if missing:
        return _problem(f"{' and '.join(missing)} not set, so the MCP server has no cluster to use")
    cluster_arn = os.environ["DB_CLUSTER_ARN"]
    region = cluster_region(cluster_arn)
    if region is None:
        return _problem(
            f"DB_CLUSTER_ARN is not an Aurora cluster ARN: {cluster_arn!r}",
            "Check DB_CLUSTER_ARN in ~/.workshop/pg-env.sh. " + SETUP_FIX,
        )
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
