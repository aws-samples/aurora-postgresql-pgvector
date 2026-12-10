"""A travel agent that remembers the conversation in Valkey.

Run from the repository root, after `source ~/.workshop/pg-env.sh`, setting VALKEY_HOST and
loading the knowledge base:

    uv run python 05-valkey-cache-memory/agent.py --session trip "What is Sydney known for?"
    uv run python 05-valkey-cache-memory/agent.py --session trip "And how do I get around?"

The second run uses the same session ID, so the agent sees the first question and answer.
When Valkey does not answer, the command stops with a message that names the endpoint; the
conversation stays in Valkey, so a later run with the same session ID continues it.

Exit codes: 0 when the agent answered; 2 when the command or its settings are wrong (argparse's
usage error, VALKEY_HOST not set, or VALKEY_PORT not a port number); 3 when Valkey cannot be
reached or returns an error; 4 when the saved conversation cannot be loaded; 1 for any other
error, with Python's traceback.
"""

import argparse
import json
import os
import sys

from strands import Agent
from strands.agent.conversation_manager import SlidingWindowConversationManager
from strands.session import RepositorySessionManager
from strands.types.exceptions import EventLoopException, SessionException
from valkey.cluster import ValkeyCluster
from valkey.exceptions import ResponseError, ValkeyClusterException, ValkeyError

from memory import ValkeySessionRepository
from workshop_common.agent_events import describe_result, parse_result, tool_results, tool_uses
from workshop_common.bedrock import agent_model
from workshop_common.pins import CLAUDE_HAIKU
from workshop_common.tools.travel import search_travel_knowledge

AGENT_ID = "travel-agent"
WINDOW_SIZE = 20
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

SYSTEM_PROMPT = """You are the AZFlights travel assistant. You answer questions about
destinations, food, history, transportation and travel tips.

- Use search_travel_knowledge to find facts, and answer only from the sentences it returns. Do
  not use outside knowledge about places.
- Search again with different words when the results do not answer the question. Make at most
  two reformulated searches per question; after that, answer from what you have.
- When nothing relevant is found, say so plainly. Do not guess.
- You remember the earlier turns of this conversation. Use them to resolve words such as "there"
  or "that city".
- When a tool returns an `error` and a `fix`, tell the user both."""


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


def build_agent(session_id: str, *, client: ValkeyCluster | None = None) -> Agent:
    """Build the lab 5 agent with its conversation stored in Valkey under ``session_id``.

    Building another agent with the same ``session_id`` restores the earlier messages.

    Args:
        session_id: The conversation to continue, or a new one to start.
        client: The Valkey client; by default one made from ``VALKEY_HOST``.
    """
    repository = ValkeySessionRepository(client or valkey_client())
    return Agent(
        agent_id=AGENT_ID,
        model=agent_model(CLAUDE_HAIKU),
        tools=[search_travel_knowledge],
        system_prompt=SYSTEM_PROMPT,
        conversation_manager=SlidingWindowConversationManager(window_size=WINDOW_SIZE),
        session_manager=RepositorySessionManager(
            session_id=session_id, session_repository=repository
        ),
        callback_handler=None,
    )


def ask_once(session_id: str, question: str) -> None:
    """Ask one question in a session and print the remembered turns, tool calls and answer."""
    agent = build_agent(session_id)
    print(f"session {session_id}: {len(agent.messages)} earlier messages restored")
    first_new = len(agent.messages)
    result = agent(question)
    results_by_id = {
        found["toolUseId"]: found
        for message in agent.messages[first_new:]
        for found in tool_results(message)
    }
    for message in agent.messages[first_new:]:
        for use in tool_uses(message):
            answered = results_by_id.get(use["toolUseId"])
            outcome = describe_result(parse_result(answered)) if answered else "no result"
            print(f"tool: {use['name']}({json.dumps(use['input'])}) -> {outcome}")
    print()
    print(result)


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


def main() -> None:
    """Run ``ask_once`` from the command line.

    An error the participant can fix ends the command with a plain message on standard error and
    its own exit code (see the module docstring); any other error keeps its traceback.
    """
    parser = argparse.ArgumentParser(description="Ask the lab 5 travel agent one question.")
    parser.add_argument("question")
    parser.add_argument("--session", default="travel-demo", help="the conversation to continue")
    arguments = parser.parse_args()
    try:
        ask_once(arguments.session, arguments.question)
    except (ValkeySettingError, SessionException, *VALKEY_ERRORS, EventLoopException) as error:
        failure = command_line_failure(error)
        if failure is None:
            raise
        message, code = failure
        print(message, file=sys.stderr)
        raise SystemExit(code) from error


if __name__ == "__main__":
    main()
