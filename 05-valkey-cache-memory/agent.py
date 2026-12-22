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
reached or returns an error; 4 when the saved conversation cannot be loaded; 1 when no AWS Region
is set, with the one-line Region fix; 1 when Amazon Bedrock or AWS refuses the model call, with a
message that names the fix, or for any other error, with Python's traceback.
"""

import argparse
import json
import sys

from strands import Agent
from strands.agent.conversation_manager import SlidingWindowConversationManager
from strands.session import RepositorySessionManager
from strands.types.exceptions import EventLoopException, SessionException
from valkey.cluster import ValkeyCluster

from workshop_common.agent_events import (
    describe_result,
    parse_result,
    print_answer,
    tool_results,
    tool_uses,
)
from workshop_common.bedrock import agent_model, region_or_exit, stopping_on_bedrock_failure
from workshop_common.pins import CLAUDE_HAIKU
from workshop_common.tools.travel import search_travel_knowledge
from workshop_common.valkey_connection import (
    VALKEY_ERRORS,
    ValkeySettingError,
    command_line_failure,
    valkey_client,
)
from workshop_common.valkey_memory import ValkeySessionRepository

AGENT_ID = "travel-agent"
WINDOW_SIZE = 20
SYSTEM_PROMPT = """You are the AZFlights travel assistant. You answer questions about
destinations, food, history, transportation and travel tips.

- Use search_travel_knowledge to find facts, and answer only from the sentences it returns. Do
  not use outside knowledge about places.
- Search again with different words when the results do not answer the question. Make at most
  two reformulated searches per question; after that, answer from what you have.
- When nothing relevant is found, say so plainly. Do not guess.
- You remember the earlier turns of this conversation. Use them to resolve words such as "there"
  or "that city".
- Write each answer so that it makes sense on its own. Do not refer to your earlier answers with
  words such as "again" or "as I said", unless the traveler asks about the conversation.
- When a tool returns an `error` and a `fix`, tell the user both."""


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
    """Ask one question in a session and print the answer as it streams, then its tool calls."""
    agent = build_agent(session_id)
    print(f"session {session_id}: {len(agent.messages)} earlier messages restored")
    first_new = len(agent.messages)
    print_answer(agent, question)
    results_by_id = {
        found["toolUseId"]: found
        for message in agent.messages[first_new:]
        for found in tool_results(message)
    }
    print()
    for message in agent.messages[first_new:]:
        for use in tool_uses(message):
            answered = results_by_id.get(use["toolUseId"])
            outcome = describe_result(parse_result(answered)) if answered else "no result"
            print(f"tool: {use['name']}({json.dumps(use['input'])}) -> {outcome}")


def main() -> None:
    """Run ``ask_once`` from the command line.

    An error the participant can fix ends the command with a plain message on standard error and
    its own exit code (see the module docstring). Valkey and session errors are matched first,
    then Amazon Bedrock and AWS errors; any other error keeps its traceback.
    """
    parser = argparse.ArgumentParser(description="Ask the lab 5 travel agent one question.")
    parser.add_argument("question")
    parser.add_argument("--session", default="travel-demo", help="the conversation to continue")
    arguments = parser.parse_args()
    region_or_exit()
    with stopping_on_bedrock_failure(CLAUDE_HAIKU):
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
