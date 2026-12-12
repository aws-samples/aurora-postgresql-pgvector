"""One Strands agent with two retrievers: pgvector chunks in Aurora and a Knowledge Base.

Run from the repository root:

    uv run python 02-agentic-rag/agent.py "What is Amazon Aurora?"
    uv run python 02-agentic-rag/agent.py --kb "Which VACUUM options are new in PostgreSQL 16?"

The second needs ``KB_ID``: the PostgreSQL 16 release notes are only in the Knowledge Base.

``--kb`` adds the Knowledge Base tool next to ``search_documents``.
"""

import argparse
import json

from strands import Agent
from strands.agent.conversation_manager import SlidingWindowConversationManager

from workshop_common.agent_events import (
    describe_result,
    parse_result,
    print_answer,
    tool_results,
    tool_uses,
)
from workshop_common.bedrock import (
    agent_model,
    region_or_exit,
    stopping_on_bedrock_failure,
)
from workshop_common.pins import CLAUDE_SONNET
from workshop_common.tools.kb import retrieve_from_knowledge_base
from workshop_common.tools.rag import search_documents

WINDOW_SIZE = 20

SYSTEM_PROMPT = """You answer questions from documents by searching them with your tools.

- Answer only from the passages your tools return. Do not use outside knowledge.
- Cite the source of every claim. For search_documents results write [source, chunk N] using the
  result's `source` and `chunk_no`. For retrieve_from_knowledge_base results write [source_uri].
- When the results are weak or off topic, search again with a reformulated query before you
  answer. Make at most two reformulated searches per question; after that, answer from what you
  have.
- When nothing relevant is found after those searches, say so plainly. Do not guess.
- When a tool returns an `error` and a `fix`, tell the user both."""

TWO_TOOLS_PROMPT = """

You have two retrievers. search_documents searches PDF chunks stored in Aurora PostgreSQL.
retrieve_from_knowledge_base searches an Amazon Bedrock Knowledge Base, which holds different
documents. Use the one whose results answer the question, or use both."""


def build_agent(*, with_kb: bool) -> Agent:
    """Build the lab 2 agent.

    Args:
        with_kb: Also give the agent the Knowledge Base tool.
    """
    tools = [search_documents]
    prompt = SYSTEM_PROMPT
    if with_kb:
        tools.append(retrieve_from_knowledge_base)
        prompt += TWO_TOOLS_PROMPT
    return Agent(
        model=agent_model(),
        tools=tools,
        system_prompt=prompt,
        conversation_manager=SlidingWindowConversationManager(window_size=WINDOW_SIZE),
        callback_handler=None,
    )


def main() -> None:
    """Ask one question, print the cited answer as it streams, then the tool calls.

    With no AWS Region set it exits with status 1 and the one-line fix, before building
    anything.
    """
    parser = argparse.ArgumentParser(description="Ask the lab 2 agent one question.")
    parser.add_argument("question")
    parser.add_argument("--kb", action="store_true", help="also use the Knowledge Base (KB_ID)")
    arguments = parser.parse_args()
    region_or_exit()
    agent = build_agent(with_kb=arguments.kb)
    with stopping_on_bedrock_failure(CLAUDE_SONNET):
        print_answer(agent, arguments.question)
    results_by_id = {
        found["toolUseId"]: found for message in agent.messages for found in tool_results(message)
    }
    print()
    for message in agent.messages:
        for use in tool_uses(message):
            outcome = describe_result(parse_result(results_by_id[use["toolUseId"]]))
            print(f"tool: {use['name']}({json.dumps(use['input'])}) -> {outcome}")


if __name__ == "__main__":
    main()
