"""The orchestrator: Claude Sonnet 5.5 with three specialists as tools and lab 5's memory.

Run from the repository root, after `source ~/.workshop/pg-env.sh`:

    uv run python 06-capstone-multi-agent/orchestrator.py --session demo "Which robot kits do you
    sell, and which suits a beginner who wants to learn to code?"

The orchestrator decides which of ``ask_catalog``, ``ask_knowledge`` and ``ask_analytics`` a
question needs, calls them, and combines their answers. It keeps the conversation in Valkey
(lab 5's ``ValkeySessionRepository``) under the session ID. When Valkey cannot be used, the
conversation stays in this process and the output says so.

Exit codes: 0 when the agent answered; 2 when the command is wrong (argparse's usage error);
3 when Valkey fails during the question; 4 when the saved conversation cannot be loaded; 130 for
Ctrl-C; 1 when no AWS Region is set, with the one-line Region fix; 1 when Amazon Bedrock or AWS
refuses the orchestrator's model call, with a message that names the fix, or for any other
error, with Python's traceback. A specialist's refused call
reaches the orchestrator as that tool's error result instead.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Any

from specialists import (
    ask_analytics,
    ask_catalog,
    ask_knowledge,
    stop_analytics,
    tool_calls_from,
)
from strands import Agent
from strands.agent.conversation_manager import SlidingWindowConversationManager
from strands.session import RepositorySessionManager
from strands.telemetry.metrics import EventLoopMetrics
from strands.types.exceptions import EventLoopException, SessionException

from workshop_common.agent_events import print_answer
from workshop_common.bedrock import agent_model, region_or_exit, stopping_on_bedrock_failure
from workshop_common.pins import CLAUDE_SONNET
from workshop_common.tools.analytics import stopping_on_ctrl_c
from workshop_common.valkey_connection import (
    VALKEY_ERRORS,
    ValkeySettingError,
    command_line_failure,
    endpoint,
    valkey_client,
    valkey_problem,
)
from workshop_common.valkey_memory import ValkeySessionRepository

AGENT_ID = "capstone-orchestrator"
WINDOW_SIZE = 20
VALKEY_MEMORY = "valkey"
PROCESS_MEMORY = "process"
CHECKING_VALKEY = "Checking Valkey…"

SYSTEM_PROMPT = """You are the assistant of an online store. You answer by asking three
specialists and combining what they return.

- ask_catalog: the products the store sells: what exists, categories, prices, descriptions.
- ask_knowledge: the documentation about Amazon Aurora, Amazon Bedrock and PostgreSQL.
- ask_analytics: numbers from the store's orders: revenue, order counts, top categories,
  customer segments, comparisons over time.

How to work:
- Decide which specialists the question needs. Call only those, and call independent
  specialists in the same step. A specialist does not see this conversation, so write each
  question in full, with the product, the period and any detail from earlier turns.
- Combine the answers into one answer. Use only what the specialists returned. Do not add
  facts about products, documents or numbers from your own knowledge.
- Cite the sources of every claim from each specialist's `cited` list, the way it returned them,
  and say which specialist each fact came from. `cited` lists what the specialist's answer names:
  product IDs, passages and the SQL it showed. `candidates` lists the top results of each search,
  up to five per search; a candidate that is not cited does not support a claim. The views a
  query names in its SQL are a hint about the data it read, not proof.
- When a specialist returns `error` and `fix`, that part of the question could not be answered.
  Tell the participant what is missing, give the `fix` as the instruction to follow, and answer
  the parts the other specialists could answer.
- When no specialist fits the question, say what you can answer instead."""


@dataclass(frozen=True)
class Memory:
    """Where the orchestrator keeps the conversation.

    Attributes:
        kind: ``VALKEY_MEMORY`` or ``PROCESS_MEMORY``.
        description: One plain sentence for the participant: which memory is in use and why.
        session_manager: The Strands session manager for Valkey, or None for the process.
    """

    kind: str
    description: str
    session_manager: RepositorySessionManager | None


def open_memory(session_id: str, *, client: Any = None) -> Memory:
    """Return the session's memory in Valkey, or in this process when Valkey cannot be used.

    Valkey cannot be used when ``VALKEY_HOST`` or ``VALKEY_PORT`` is wrong or Valkey does not
    answer. The description says which, in lab 5's words. A saved conversation that cannot be
    loaded is not "Valkey cannot be used": it raises ``SessionException`` when the agent is built.

    Args:
        session_id: The conversation to continue, or a new one to start.
        client: The Valkey client; by default one made from ``VALKEY_HOST``.
    """
    try:
        client = client or valkey_client()
        manager = RepositorySessionManager(
            session_id=session_id, session_repository=ValkeySessionRepository(client)
        )
    except ValkeySettingError as error:
        reason = str(error)
    except VALKEY_ERRORS as error:
        reason = valkey_problem(error)
    else:
        return Memory(
            VALKEY_MEMORY,
            f"Memory: Valkey at {endpoint()}, kept for 24 hours after the last message. "
            "Running orchestrator.py with this session's ID as --session continues the "
            "conversation.",
            manager,
        )
    return Memory(
        PROCESS_MEMORY,
        "Memory: this process only, so no later run can continue the conversation. "
        f"Valkey is not used. {reason}",
        None,
    )


def build_orchestrator(session_id: str, *, memory: Memory | None = None) -> Agent:
    """Build the orchestrator for a conversation.

    Args:
        session_id: The conversation to continue, or a new one to start.
        memory: Where to keep it; by default ``open_memory(session_id)``.

    Raises:
        SessionException: If the saved conversation in Valkey cannot be loaded.
    """
    memory = memory or open_memory(session_id)
    return Agent(
        agent_id=AGENT_ID,
        model=agent_model(),
        tools=[ask_catalog, ask_knowledge, ask_analytics],
        system_prompt=SYSTEM_PROMPT,
        conversation_manager=SlidingWindowConversationManager(window_size=WINDOW_SIZE),
        session_manager=memory.session_manager,
        callback_handler=None,
    )


def describe_specialist(payload: dict[str, Any]) -> str:
    """Return ``error: ...`` or ``<n> tool calls, <c> cited, <m> candidates`` for a result."""
    if "error" in payload:
        return f"error: {payload['error']}"
    calls = len(payload.get("tool_calls", []))
    cited = len(payload.get("cited", []))
    candidates = len(payload.get("candidates", []))
    call_noun = "tool call" if calls == 1 else "tool calls"
    candidate_noun = "candidate" if candidates == 1 else "candidates"
    return f"{calls} {call_noun}, {cited} cited, {candidates} {candidate_noun}"


def uncited(payload: dict[str, Any]) -> list[str]:
    """Return the candidates a specialist found that its answer does not cite."""
    cited = payload.get("cited", [])
    return [label for label in payload.get("candidates", []) if label not in cited]


def specialist_calls(messages: list[dict]) -> list[dict]:
    """Return the orchestrator's calls to its specialists in ``messages``.

    Each call has ``name``, ``input`` (the question), ``result`` (the specialist's dict, or
    ``error`` and ``fix``) and ``outcome``.
    """
    calls = tool_calls_from(messages)
    for call in calls:
        call["outcome"] = describe_specialist(call["result"])
    return calls


@dataclass(frozen=True)
class TurnMetrics:
    """What the orchestrator's last question cost, from ``AgentResult.metrics``.

    These count the orchestrator's own Sonnet calls. Each specialist's Haiku calls are not in
    them.

    Attributes:
        seconds: The time of the question's event loop cycles, which includes the specialists.
        cycles: The orchestrator's model calls for the question.
        input_tokens: Tokens sent to the model, not counting the cached ones.
        cached_tokens: Tokens the model read from or wrote to its prompt cache.
        output_tokens: Tokens the model generated.
        total_tokens: Input and output together.
    """

    seconds: float
    cycles: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    total_tokens: int

    def describe(self) -> str:
        """Return one line: the time with the specialists, the model calls and the tokens."""
        calls = "call" if self.cycles == 1 else "calls"
        cached = f", {self.cached_tokens:,} cached" if self.cached_tokens else ""
        return (
            f"{self.seconds:.1f} s including the specialists, {self.cycles} orchestrator model "
            f"{calls}, orchestrator tokens: {self.input_tokens:,} input{cached}, "
            f"{self.output_tokens:,} output"
        )


def turn_metrics(metrics: EventLoopMetrics) -> TurnMetrics:
    """Return the cost of the last question from an agent's metrics.

    ``accumulated_usage`` and ``cycle_durations`` grow across the conversation, so the last
    question is the agent's latest invocation: its usage, and the durations of its cycles.
    """
    invocation = metrics.latest_agent_invocation
    if invocation is None:
        return TurnMetrics(0.0, 0, 0, 0, 0, 0)
    cycles = len(invocation.cycles)
    usage = invocation.usage
    return TurnMetrics(
        seconds=sum(metrics.cycle_durations[-cycles:]) if cycles else 0.0,
        cycles=cycles,
        input_tokens=usage["inputTokens"],
        cached_tokens=usage.get("cacheReadInputTokens", 0) + usage.get("cacheWriteInputTokens", 0),
        output_tokens=usage["outputTokens"],
        total_tokens=usage["totalTokens"],
    )


def print_turn(agent: Agent, first_new: int) -> None:
    """Print the turn's specialist calls with their tool calls, what each cites, then the cost.

    Under each specialist, ``cited:`` lines are the results its answer names, and ``retrieved,
    not cited:`` lines are the other candidates its tools found.
    """
    print()
    for call in specialist_calls(agent.messages[first_new:]):
        print(f"specialist: {call['name']}({json.dumps(call['input'])}) -> {call['outcome']}")
        result = call["result"]
        for inner in result.get("tool_calls", []):
            print(f"  tool: {inner['name']}({json.dumps(inner['input'])}) -> {inner['outcome']}")
        for label in result.get("cited", []):
            print(f"  cited: {label}")
        for label in uncited(result):
            print(f"  retrieved, not cited: {label}")
    print(f"turn: {turn_metrics(agent.event_loop_metrics).describe()}")


def ask_once(session_id: str, question: str) -> None:
    """Ask one question in a session; print the memory, the answer as it streams, the trace."""
    print(CHECKING_VALKEY)
    memory = open_memory(session_id)
    print(memory.description)
    agent = build_orchestrator(session_id, memory=memory)
    print(f"session {session_id}: {len(agent.messages)} earlier messages restored")
    first_new = len(agent.messages)
    print_answer(agent, question)
    print_turn(agent, first_new)


def main() -> None:
    """Run ``ask_once`` from the command line.

    Ctrl-C stops the MCP server and exits with status 130. An error the participant can fix
    ends the command with a plain message on standard error and its own exit code (see the
    module docstring). Valkey and session errors are matched first, then Amazon Bedrock and AWS
    errors; any other error keeps its traceback.
    """
    parser = argparse.ArgumentParser(description="Ask the lab 6 orchestrator one question.")
    parser.add_argument("question")
    parser.add_argument("--session", default="capstone-demo", help="the conversation to continue")
    arguments = parser.parse_args()
    region_or_exit()
    with stopping_on_bedrock_failure(CLAUDE_SONNET):
        try:
            with stopping_on_ctrl_c():
                ask_once(arguments.session, arguments.question)
        except (SessionException, *VALKEY_ERRORS, EventLoopException) as error:
            failure = command_line_failure(error)
            if failure is None:
                raise
            message, code = failure
            print(message, file=sys.stderr)
            raise SystemExit(code) from error
        finally:
            stop_analytics()


if __name__ == "__main__":
    main()
