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
NO_HOST = "VALKEY_HOST is not set"
HOST_FIX = (
    "Set it to the cache endpoint from Lab 5, task 1, for example: "
    "export VALKEY_HOST=<endpoint>."
)
PORT_FIX = f"Set it to the cache's port: export VALKEY_PORT={DEFAULT_PORT}."


class ValkeySettingError(RuntimeError):
    """``VALKEY_HOST`` is not set or ``VALKEY_PORT`` is not a port number."""


def port_number(text: str) -> int | None:
    """Return ``text`` as a port number from 1 to 65535, or None when it is not one."""
    try:
        port = int(text)
    except ValueError:
        return None
    return port if 1 <= port <= 65535 else None


def settings_problem() -> dict[str, str] | None:
    """Return the ``{"error", "fix"}`` when ``VALKEY_HOST`` or ``VALKEY_PORT`` is wrong, else None.

    ``VALKEY_HOST`` must be set. ``VALKEY_PORT`` may be unset (``DEFAULT_PORT``) but not a value
    that is not a port number.
    """
    if not os.environ.get("VALKEY_HOST"):
        return {"error": NO_HOST, "fix": HOST_FIX}
    text = os.environ.get("VALKEY_PORT", str(DEFAULT_PORT))
    if port_number(text) is None:
        return {"error": f"VALKEY_PORT is '{text}', which is not a port number", "fix": PORT_FIX}
    return None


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
    problem = settings_problem()
    if problem:
        raise ValkeySettingError(f"{problem['error']}. {problem['fix']}")
    return ValkeyCluster(
        host=os.environ["VALKEY_HOST"],
        port=port_number(os.environ.get("VALKEY_PORT", str(DEFAULT_PORT))),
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
