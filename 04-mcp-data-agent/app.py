"""Streamlit chat for the lab 4 agent.

Run from the repository root, after `source ~/.workshop/pg-env.sh`, `seed_orders.py` and
`setup_reader.py`:

    uv run streamlit run 04-mcp-data-agent/app.py

The chat streams the answer. Each tool call is a numbered step whose label says whether the
statement read live Aurora tables, the S3 data lake or both. Open it to see the SQL statement the
agent sent to the PostgreSQL MCP server and the rows that came back.
"""

import streamlit as st

from agent import start_agent
from workshop_common import streamlit_chat, streamlit_ui
from workshop_common.agent_events import describe_rows, parse_rows
from workshop_common.lake import sql_sources
from workshop_common.pins import CLAUDE_SONNET

TITLE = "Analytics agent on Aurora PostgreSQL"
CAPTION = (
    "The agent writes read-only SQL and runs it through the PostgreSQL MCP server, "
    "on live tables and the S3 data lake."
)
MODEL_LINE = f"Model: {CLAUDE_SONNET}."
SOURCE_COLORS = {"live": "blue", "lake": "violet", "live + lake": "gray"}


def current_agent():
    """Return the session's agent, built on first use; show the problem and return None if not."""
    if "agent" in st.session_state:
        return st.session_state["agent"]
    if streamlit_chat.region_or_error(st) is None:
        return None
    agent = start_agent()
    if isinstance(agent, dict):
        st.error(f"{agent['error']}\n\n{agent['fix']}")
        return None
    st.session_state["agent"] = agent
    return agent


def step_label(number: int, call: dict) -> str:
    """Return the step's label: number, tool, its SQL or table, data source, rows and duration.

    The source is ``live`` (Aurora tables, blue), ``lake`` (Parquet in Amazon S3, violet) or
    ``live + lake`` (gray), from the views the statement reads.
    """
    arguments = call["input"]
    sql = arguments.get("sql", "")
    source = sql_sources(sql) if sql else ""
    badges = [streamlit_ui.badge(SOURCE_COLORS[source], source)] if source else []
    badges.append(streamlit_ui.outcome_badge(call["outcome"]))
    subject = sql or arguments.get("table_name", "")
    return streamlit_ui.step_label(number, call, subject, badges)


def show_rows(rows: list) -> None:
    """Show rows as a table when every row is an object, else as JSON, which takes any shape."""
    if all(isinstance(row, dict) for row in rows):
        st.dataframe(rows, hide_index=True)
    else:
        st.json(rows)


def show_details(call: dict) -> None:
    """Show the full SQL, then the rows or the server's error, then the raw input and result."""
    if call["input"].get("sql"):
        st.code(call["input"]["sql"], language="sql")
    result = call["result"]
    if "error" in result:
        streamlit_ui.show_error(st, result)
    elif result.get("rows"):
        show_rows(result["rows"])
    streamlit_ui.show_raw(st, call)


show_tool_calls = streamlit_ui.tool_steps(lambda: st, step_label, show_details)
RUNNING = {
    "run_query": ("Running SQL", "sql"),
    "get_table_schema": ("Reading table schema", "table_name"),
}


async def stream_answer(agent, question: str, calls_box, answer_box) -> tuple[str, list[dict]]:
    """Stream the agent's answer into ``answer_box`` and collect the tool calls."""
    view = streamlit_chat.ToolCallView(
        show_tool_calls, parse=parse_rows, describe=describe_rows, phrases=RUNNING
    )
    return await streamlit_chat.stream_answer(agent, question, calls_box, answer_box, view)


def sidebar() -> None:
    """Say what the agent can reach and what it cannot do."""
    with st.sidebar:
        streamlit_ui.sidebar_brand(st)
        streamlit_ui.sidebar_section(st, "What the agent can do")
        streamlit_ui.tool_card(
            st,
            "run_query",
            "Read-only SQL on the analytics views, through the PostgreSQL MCP server",
        )
        streamlit_ui.tool_card(st, "get_table_schema", "The columns of one analytics view")
        streamlit_ui.caption(
            st, "It logs in as `mcp_reader`: no writes, a 10 second timeout, views only."
        )
        streamlit_ui.sidebar_section(st, "Where the orders are")
        st.markdown(":blue-badge[live] Orders from 2026-01-01, in Aurora tables")
        st.markdown(
            ":violet-badge[lake] Earlier orders, Parquet files in Amazon S3 that "
            "`aurora_analytics` reads in place"
        )
        streamlit_ui.caption(st, "The orders are synthetic data.")
        streamlit_ui.caption(st, MODEL_LINE)


def main() -> None:
    """Draw the page, replay the transcript and answer a new question."""
    st.set_page_config(page_title=TITLE, layout="centered")
    streamlit_ui.page_header(st, 4, TITLE, CAPTION)
    sidebar()
    agent = current_agent()
    if agent is None:
        return
    transcript = st.session_state.setdefault("transcript", [])
    streamlit_chat.replay_transcript(st, transcript, show_tool_calls)
    streamlit_chat.take_question(
        st,
        "Ask about orders, customers or products",
        lambda question: ask(agent, question, transcript),
    )


def ask(agent, question: str, transcript: list[dict]) -> None:
    """Show the question, stream the agent's answer and record both in the transcript."""
    streamlit_chat.ask(st, agent, question, transcript, stream_answer, model_id=CLAUDE_SONNET)


if __name__ == "__main__":
    main()
