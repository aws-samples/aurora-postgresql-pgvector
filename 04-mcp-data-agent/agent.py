"""One Strands agent that answers analytics questions through the PostgreSQL MCP server.

Run from the repository root, after `source ~/.workshop/pg-env.sh`, `seed_orders.py` and
`setup_reader.py`:

    uv run python 04-mcp-data-agent/agent.py "Which three categories earned the most in 2026?"

The agent calls Bedrock for its own reasoning. The SQL it writes goes to the MCP server, which
runs it through the RDS Data API as the read-only ``mcp_reader`` role.
"""

import argparse
import json

from strands import Agent
from strands.agent.conversation_manager import SlidingWindowConversationManager

from workshop_common.agent_events import (
    describe_rows,
    parse_rows,
    print_answer,
    tool_results,
    tool_uses,
)
from workshop_common.bedrock import agent_model, region_or_exit, stopping_on_bedrock_failure
from workshop_common.pins import CLAUDE_SONNET
from workshop_common.redaction import hide, redacted, without_login_details
from workshop_common.tools.analytics import (
    McpServerNotStarted,
    connection_details,
    mcp_client,
    reporting_a_failed_start,
    server_start_problem,
    stopping_on_ctrl_c,
)
from workshop_common.tools.analytics_prompt import CONNECTION_PROMPT, SYSTEM_PROMPT

WINDOW_SIZE = 20


def build_agent(mcp_tools, connection: dict[str, str] | None = None) -> Agent:
    """Build the lab 4 agent.

    Args:
        mcp_tools: The MCP client, or a list of tools (``run_query`` and ``get_table_schema``).
        connection: The values every tool call must carry (see ``connection_details``); they
            are added to the system prompt, and the cluster endpoint is hidden from what the
            answer and the steps show (see ``redaction.hide``).
    """
    prompt = SYSTEM_PROMPT
    if connection:
        prompt += CONNECTION_PROMPT.format(**connection)
        hide("db_endpoint", connection["db_endpoint"])
    tools = mcp_tools if isinstance(mcp_tools, list) else [mcp_tools]
    return Agent(
        model=agent_model(),
        tools=tools,
        system_prompt=prompt,
        conversation_manager=SlidingWindowConversationManager(window_size=WINDOW_SIZE),
        callback_handler=None,
    )


def start_agent() -> Agent | dict[str, str]:
    """Build the agent for the workshop cluster, or return ``{"error", "fix"}`` when it cannot.

    The error names what is missing (the cluster or the reader secret in the environment, or a
    cluster that cannot be described, or an MCP server that does not start), so the app and the
    command line show it instead of failing with a traceback.
    """
    client = mcp_client()
    if isinstance(client, dict):
        return client
    connection = connection_details()
    if "error" in connection:
        return connection
    try:
        with reporting_a_failed_start():
            return build_agent(client, connection)
    except McpServerNotStarted:
        return server_start_problem()


def print_tool_calls(agent: Agent) -> None:
    """Print one ``tool:`` line per tool call: the SQL or table it was given and what it got.

    The line is ``redacted``, as the app's steps are, since a server error can name the cluster.
    """
    results_by_id = {
        found["toolUseId"]: found for message in agent.messages for found in tool_results(message)
    }
    for message in agent.messages:
        for use in tool_uses(message):
            found = results_by_id.get(use["toolUseId"])
            outcome = describe_rows(parse_rows(found)) if found else "no result"
            shown = use["input"].get("sql") or use["input"].get("table_name", "")
            print(redacted(f"tool: {use['name']}({json.dumps(shown)}) -> {outcome}"))


def main() -> None:
    """Ask one question, print the answer as it streams, then the SQL the agent ran.

    With no AWS Region set, it exits with status 1 and the one-line Region fix before it starts
    the MCP server. Ctrl-C stops the MCP server and exits with status 130 (see
    ``stopping_on_ctrl_c``). However else the question ends, an Amazon Bedrock failure
    included, the agent's ``cleanup`` stops the MCP server before the command exits, so the
    server never outlives it.
    """
    parser = argparse.ArgumentParser(description="Ask the lab 4 agent one question.")
    parser.add_argument("question")
    arguments = parser.parse_args()
    region_or_exit()
    with stopping_on_ctrl_c():
        agent = start_agent()
        if isinstance(agent, dict):
            problem = without_login_details(agent)
            raise SystemExit(f"{problem['error']}\n{problem['fix']}")
        try:
            with stopping_on_bedrock_failure(CLAUDE_SONNET):
                print_answer(agent, arguments.question, redact=True)
        finally:
            agent.cleanup()
        print()
        print_tool_calls(agent)


if __name__ == "__main__":
    main()
