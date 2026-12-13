"""One Strands agent whose tools run SQL that calls Amazon Bedrock from inside Aurora.

Run from the repository root, after `source ~/.workshop/pg-env.sh` and `psql -f
03-aurora-ml/setup.sql`:

    uv run python 03-aurora-ml/agent.py "Suggest a heist movie and summarize its reviews"

The agent calls Bedrock for its own reasoning. The embeddings and the review summaries are
produced inside the database by Aurora machine learning.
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
from workshop_common.tools.auroraml import recommend_movies, search_movies, summarize_reviews

WINDOW_SIZE = 20

SYSTEM_PROMPT = """You are a movie assistant for a database of about ten thousand movies.

Tools:
- recommend_movies(query): the six movies closest in meaning to a description.
- search_movies(query, k): the k nearest movies with their distances. Use it when the user wants
  a different number of movies or asks how close a match is.
- summarize_reviews(movie_id): a summary of the movie's reviews.

Rules:
- Name only movies your tools returned. Do not use outside knowledge about the catalog.
- Take movie ids from search results. Never guess an id.
- The embeddings and the review summaries are produced inside the database: Aurora calls Amazon
  Bedrock from SQL. Say so when you present a summary or when the user asks how it works.
- Summarizing reviews takes a few seconds, so summarize only the movies the user asks about.
- When a tool returns an `error` and a `fix`, tell the user both."""


def build_agent() -> Agent:
    """Build the lab 3 agent with the three Aurora ML tools."""
    return Agent(
        model=agent_model(),
        tools=[recommend_movies, search_movies, summarize_reviews],
        system_prompt=SYSTEM_PROMPT,
        conversation_manager=SlidingWindowConversationManager(window_size=WINDOW_SIZE),
        callback_handler=None,
    )


def main() -> None:
    """Ask one question, print the answer as it streams, then the tool calls.

    With no AWS Region set it exits with status 1 and the one-line fix, before building
    anything.
    """
    parser = argparse.ArgumentParser(description="Ask the lab 3 agent one question.")
    parser.add_argument("question")
    arguments = parser.parse_args()
    region_or_exit()
    agent = build_agent()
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
