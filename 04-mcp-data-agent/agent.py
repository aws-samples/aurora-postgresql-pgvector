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

from workshop_common.agent_events import describe_rows, parse_rows, tool_results, tool_uses
from workshop_common.bedrock import agent_model
from workshop_common.tools.analytics import (
    McpServerNotStarted,
    connection_details,
    mcp_client,
    reporting_a_failed_start,
    server_start_problem,
    stopping_on_ctrl_c,
)

WINDOW_SIZE = 20

SYSTEM_PROMPT = """You answer analytics questions about an online store. The data is synthetic.
You work by running read-only SQL through your tools.

Tools:
- get_table_schema(table_name, ...): the columns of one table or view, as `analytics.orders`.
- run_query(sql, ...): runs one SQL statement and returns its rows.

Rules:
- Query only the `analytics` schema, and write every name with its schema, such as
  analytics.orders. Never query the shop schema, public tables or system catalogs.
- Call get_table_schema for a table or view before you query it for the first time, and use only
  the columns it lists. The views are customers, orders, order_items, products, order_lines and
  order_lines_history.
  order_lines has one row per ordered product, with its category and `line_revenue`
  (quantity * unit_price).
- Two sources hold orders. Orders before 2026-01-01 exist only in analytics.order_lines_history
  (Parquet in Amazon S3, read through aurora_analytics): one row per ordered product, with
  order_id, customer_id, ordered_at, status, product_id, quantity, unit_price and line_revenue.
  Orders from 2026-01-01 are in analytics.orders and analytics.order_items (and
  analytics.order_lines). For a question that spans both periods, combine them in one query with
  UNION ALL, for example the history view with analytics.order_lines, and join
  analytics.products or analytics.customers for the category or the segment. Say which source
  each number came from: the live orders in Aurora, or the history in the data lake.
- The orders run from 2025-01-01 to 2026-11-30. Measure "this year", "last year", "this month"
  and "recent" from the latest order date, 2026-11-30, or from max(ordered_at), never from now(),
  CURRENT_DATE or current_timestamp. This year is 2026 and last year is 2025. The data has no
  December 2026, so for a year-over-year question, compare January to November of each year, and
  say so.
- Orders have a status: delivered, shipped, cancelled or returned. Count revenue from delivered
  and shipped orders unless the user asks for another definition, and say which one you used.
- Show the SQL you ran under your answer, in a ```sql block, next to the figures it returned.
- You can only read. You cannot change data: no inserts, updates, deletes or schema changes. When
  asked to change data, say that you cannot change data, and offer a SELECT that shows the rows
  instead. Never claim that you changed data.
- When a tool returns an error, show the error to the user. You may correct your SQL and try
  again at most twice.
- Do not invent figures. Use only what the tools returned."""

CONNECTION_PROMPT = """

Pass these values in every tool call. They name the database connection the server opened:
- connection_method: {connection_method}
- cluster_identifier: {cluster_identifier}
- db_endpoint: {db_endpoint}
- database: {database}"""


def build_agent(mcp_tools, connection: dict[str, str] | None = None) -> Agent:
    """Build the lab 4 agent.

    Args:
        mcp_tools: The MCP client, or a list of tools (``run_query`` and ``get_table_schema``).
        connection: The values every tool call must carry (see ``connection_details``); they
            are added to the system prompt.
    """
    prompt = SYSTEM_PROMPT
    if connection:
        prompt += CONNECTION_PROMPT.format(**connection)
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


def main() -> None:
    """Ask one question and print the SQL the agent ran and the answer.

    Ctrl-C stops the MCP server and exits with status 130 (see ``stopping_on_ctrl_c``).
    """
    parser = argparse.ArgumentParser(description="Ask the lab 4 agent one question.")
    parser.add_argument("question")
    arguments = parser.parse_args()
    with stopping_on_ctrl_c():
        agent = start_agent()
        if isinstance(agent, dict):
            raise SystemExit(f"{agent['error']}\n{agent['fix']}")
        result = agent(arguments.question)
        results_by_id = {
            found["toolUseId"]: found
            for message in agent.messages
            for found in tool_results(message)
        }
        for message in agent.messages:
            for use in tool_uses(message):
                found = results_by_id.get(use["toolUseId"])
                outcome = describe_rows(parse_rows(found)) if found else "no result"
                shown = use["input"].get("sql") or use["input"].get("table_name", "")
                print(f"tool: {use['name']}({json.dumps(shown)}) -> {outcome}")
        print()
        print(result)


if __name__ == "__main__":
    main()
