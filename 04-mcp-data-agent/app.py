"""Streamlit chat for the lab 4 agent.

Run from the repository root, after `source ~/.workshop/pg-env.sh`, `seed_orders.py` and
`setup_reader.py`:

    uv run streamlit run 04-mcp-data-agent/app.py

The chat streams the answer. Each tool call is an expander that shows the SQL statement the
agent sent to the PostgreSQL MCP server and the rows that came back.
"""

import re

import streamlit as st

from agent import start_agent
from workshop_common import streamlit_chat
from workshop_common.agent_events import describe_rows, parse_rows
from workshop_common.lake import sql_sources

LABEL_CHARS = 70


def current_agent():
    """Return the session's agent, built on first use; show the problem and return None if not."""
    if "agent" in st.session_state:
        return st.session_state["agent"]
    agent = start_agent()
    if isinstance(agent, dict):
        st.error(f"{agent['error']}\n\n{agent['fix']}")
        return None
    st.session_state["agent"] = agent
    return agent


def call_label(call: dict) -> str:
    """Return the expander title: the data source, the tool and a one-line view of its SQL.

    The source is ``live`` (Aurora tables), ``lake`` (Parquet in Amazon S3) or ``live + lake``,
    from the views the statement reads.
    """
    arguments = call["input"]
    subject = arguments.get("sql") or arguments.get("table_name", "")
    subject = re.sub(r"\s+", " ", subject).strip()
    if len(subject) > LABEL_CHARS:
        subject = subject[:LABEL_CHARS].rstrip() + "..."
    source = sql_sources(arguments["sql"]) if arguments.get("sql") else ""
    prefix = f"[{source}] " if source else ""
    return f"{prefix}{call['name']}: {subject} ({call['outcome']})"


def show_tool_calls(calls: list[dict], first: int = 1, live: bool = False) -> None:
    """Show each tool call as an expander with its full SQL, then the rows or the error."""
    for call in calls:
        with st.expander(call_label(call)):
            if call["input"].get("sql"):
                st.code(call["input"]["sql"], language="sql")
            st.json(call["result"])


async def stream_answer(agent, question: str, calls_box, answer_box) -> tuple[str, list[dict]]:
    """Stream the agent's answer into ``answer_box`` and collect the tool calls."""
    view = streamlit_chat.ToolCallView(show_tool_calls, parse=parse_rows, describe=describe_rows)
    return await streamlit_chat.stream_answer(agent, question, calls_box, answer_box, view)


def sidebar() -> None:
    """Say what the agent can reach and what it cannot do."""
    with st.sidebar:
        st.header("What the agent can do")
        st.write("It runs read-only SQL on the `analytics` views through the PostgreSQL MCP")
        st.write("server.")
        st.write("It logs in as `mcp_reader`: no writes, a 10 second timeout, views only.")
        st.write("Orders from 2026-01-01 are live in Aurora. Earlier orders are Parquet files")
        st.write("in Amazon S3, read in place by `aurora_analytics`.")
        st.caption("The orders are synthetic data.")


def main() -> None:
    """Draw the page, replay the transcript and answer a new question."""
    st.set_page_config(page_title="Analytics agent on Aurora PostgreSQL", page_icon=None)
    st.title("Analytics agent on Aurora PostgreSQL")
    sidebar()
    agent = current_agent()
    if agent is None:
        return
    transcript = st.session_state.setdefault("transcript", [])
    streamlit_chat.replay_transcript(st, transcript, show_tool_calls)
    question = st.chat_input("Ask about orders, customers or products")
    if question:
        ask(agent, question, transcript)


def ask(agent, question: str, transcript: list[dict]) -> None:
    """Show the question, stream the agent's answer and record both in the transcript."""
    streamlit_chat.ask(st, agent, question, transcript, stream_answer)


if __name__ == "__main__":
    main()
