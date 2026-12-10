"""The Valkey connection of labs 5 and 6: settings, client, and the errors worth explaining.

``VALKEY_HOST`` and ``VALKEY_PORT`` name the cache. The functions here build the cluster client
and turn the errors a participant can fix into one plain message with the endpoint and what to
check, and into the exit code the command-line entry points use.

Exit codes: 2 when a setting is wrong, 3 when Valkey cannot be reached or returns an error, 4
when the saved conversation cannot be loaded.
"""

import os

from strands.types.exceptions import SessionException
from valkey.cluster import ValkeyCluster
from valkey.exceptions import ResponseError, ValkeyClusterException, ValkeyError

DEFAULT_PORT = 6379
CONNECT_TIMEOUT_SECONDS = 5
READ_TIMEOUT_SECONDS = 10
# ValkeyCluster raises ValkeyClusterException, which is not a ValkeyError, when a lost connection
# leaves it no startup node to rediscover the cluster from.
VALKEY_ERRORS = (ValkeyError, ValkeyClusterException)
# ValkeyCluster says this, then the last socket error or "None", when no node answers.
LOST_NODE = "Please provide at least one reachable node"
# argparse already exits with 2 on a usage error, so a missing setting shares its code.
EXIT_SETTINGS = 2
EXIT_VALKEY = 3
EXIT_SESSION = 4
NETWORK_HINT = (
    "Check VALKEY_HOST and VALKEY_PORT, run the lab from a host inside the cache's VPC (the cache "
    "has no public endpoint and requires TLS), and check that the cache's security group allows "
    "TCP 6379 and 6380 from that host."
)



class ValkeySettingError(RuntimeError):
    """``VALKEY_HOST`` is not set or ``VALKEY_PORT`` is not a port number."""


def valkey_port() -> int:
    """Return ``VALKEY_PORT`` as a port number, or ``DEFAULT_PORT`` when it is not set.

    Raises:
        ValkeySettingError: If ``VALKEY_PORT`` is not a number from 1 to 65535.
    """
    text = os.environ.get("VALKEY_PORT", str(DEFAULT_PORT))
    try:
        port = int(text)
    except ValueError:
        port = None
    if port is None or not 1 <= port <= 65535:
        raise ValkeySettingError(
            f"VALKEY_PORT is '{text}', which is not a port number. Set it to the cache's port: "
            f"export VALKEY_PORT={DEFAULT_PORT}."
        )
    return port


def valkey_client(*, tls: bool = True) -> ValkeyCluster:
    """Connect to Valkey with ``VALKEY_HOST`` and ``VALKEY_PORT`` through the cluster client.

    ElastiCache Serverless always runs in cluster mode and always requires TLS, so this uses
    ``ValkeyCluster`` with TLS on. Both timeouts keep a stalled connection or read from hanging
    the app. Only the tests pass ``tls=False``, for a local container without TLS.

    Args:
        tls: Connect over TLS.

    Raises:
        ValkeySettingError: If ``VALKEY_HOST`` is not set or ``VALKEY_PORT`` is not a port number.
    """
    host = os.environ.get("VALKEY_HOST")
    if not host:
        raise ValkeySettingError(
            "VALKEY_HOST is not set. Set it to the cache endpoint from module 6, "
            "step 'Create the cache', for example: export VALKEY_HOST=<endpoint>."
        )
    return ValkeyCluster(
        host=host,
        port=valkey_port(),
        ssl=tls,
        socket_connect_timeout=CONNECT_TIMEOUT_SECONDS,
        socket_timeout=READ_TIMEOUT_SECONDS,
    )


def endpoint() -> str:
    """Return ``host:port`` of the Valkey endpoint the lab was told to use."""
    port = os.environ.get("VALKEY_PORT", DEFAULT_PORT)
    return f"{os.environ.get('VALKEY_HOST', '<unset>')}:{port}"


def valkey_reason(error: Exception) -> str:
    """Return what went wrong with Valkey, in the words of the socket error when there is one.

    When no node answers, ``ValkeyCluster`` raises ``ValkeyClusterException`` with ``LOST_NODE``,
    which ends in "None" after a lost connection. The socket error is that exception's cause
    (when the client is created) or its context (after a lost connection).
    """
    if not (isinstance(error, ValkeyClusterException) and LOST_NODE in str(error)):
        return str(error).rstrip(".")
    socket_error = error.__cause__ or error.__context__
    if socket_error is None:
        return "no node answered"
    return str(socket_error).rstrip(".")


def valkey_problem(error: Exception) -> str:
    """Return the message for a Valkey error: the endpoint, the error and what to check."""
    detail = valkey_reason(error)
    if isinstance(error, ResponseError):
        return f"Valkey at {endpoint()} returned an error: {detail}. {NETWORK_HINT}"
    return f"Could not reach Valkey at {endpoint()}: {detail}. {NETWORK_HINT}"


def valkey_cause(error: BaseException | None) -> Exception | None:
    """Return the Valkey error behind ``error``, or None.

    Strands wraps an error raised while it saves the agent's reply in ``EventLoopException``
    (``raise ... from``), so the Valkey error can be a cause rather than the error itself.
    """
    while error is not None:
        if isinstance(error, VALKEY_ERRORS):
            return error
        error = error.__cause__
    return None


def command_line_failure(error: Exception) -> tuple[str, int] | None:
    """Return the message and exit code for an error the participant can fix, else None.

    A Valkey error behind a session error is reported as a Valkey failure, because a new session
    would fail the same way.
    """
    if isinstance(error, ValkeySettingError):
        return str(error), EXIT_SETTINGS
    cause = valkey_cause(error)
    if cause is not None:
        return valkey_problem(cause), EXIT_VALKEY
    if isinstance(error, SessionException):
        detail = str(error).rstrip(".")
        return (
            f"The saved conversation cannot be loaded: {detail}. Run the command with another "
            "--session to start a new conversation.",
            EXIT_SESSION,
        )
    return None
