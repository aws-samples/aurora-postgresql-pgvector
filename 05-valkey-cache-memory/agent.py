"""A travel agent that remembers the conversation in Valkey.

Run from the repository root, after `source ~/.workshop/pg-env.sh`, setting VALKEY_HOST and
loading the knowledge base:

    uv run python 05-valkey-cache-memory/agent.py --session trip "What is Sydney known for?"
    uv run python 05-valkey-cache-memory/agent.py --session trip "And how do I get around?"

The second run uses the same session ID, so the agent sees the first question and answer.
"""

import argparse
import json
import os

from strands import Agent
from strands.agent.conversation_manager import SlidingWindowConversationManager
from strands.session import RepositorySessionManager
from valkey.cluster import ValkeyCluster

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


def valkey_client(*, tls: bool = True) -> ValkeyCluster:
    """Connect to Valkey with ``VALKEY_HOST`` and ``VALKEY_PORT`` through the cluster client.

    ElastiCache Serverless always runs in cluster mode and always requires TLS, so this uses
    ``ValkeyCluster`` with TLS on. Both timeouts keep a stalled connection or read from hanging
    the app. Only the tests pass ``tls=False``, for a local container without TLS.

    Args:
        tls: Connect over TLS.

    Raises:
        RuntimeError: If ``VALKEY_HOST`` is not set.
    """
    host = os.environ.get("VALKEY_HOST")
    if not host:
        raise RuntimeError(
            "VALKEY_HOST is not set. Set it to the cache endpoint from module 6, "
            "step 'Create the cache', for example: export VALKEY_HOST=<endpoint>."
        )
    return ValkeyCluster(
        host=host,
        port=int(os.environ.get("VALKEY_PORT", DEFAULT_PORT)),
        ssl=tls,
        socket_connect_timeout=CONNECT_TIMEOUT_SECONDS,
        socket_timeout=READ_TIMEOUT_SECONDS,
    )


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


def main() -> None:
    """Ask one question in a session and print the remembered turns, tool calls and answer."""
    parser = argparse.ArgumentParser(description="Ask the lab 5 travel agent one question.")
    parser.add_argument("question")
    parser.add_argument("--session", default="travel-demo", help="the conversation to continue")
    arguments = parser.parse_args()
    agent = build_agent(arguments.session)
    print(f"session {arguments.session}: {len(agent.messages)} earlier messages restored")
    first_new = len(agent.messages)
    result = agent(arguments.question)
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


if __name__ == "__main__":
    main()
