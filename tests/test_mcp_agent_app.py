"""Tests for the lab 4 agent and Streamlit app, with Streamlit replaced by a recording double."""

import asyncio
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError
from strands import Agent, tool

from workshop_common.pins import CLAUDE_SONNET

LAB = "04-mcp-data-agent"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB
CONNECTION = {
    "connection_method": "rdsapi",
    "cluster_identifier": "apgpg-cluster",
    "db_endpoint": "apgpg-cluster.cluster-x.us-east-2.rds.amazonaws.com",
    "database": "postgres",
}


@tool
def run_query(sql: str) -> dict:
    """Run a SQL query (a stand-in for the MCP tool of the same name)."""
    return {}


@tool
def get_table_schema(table_name: str) -> dict:
    """Describe a table (a stand-in for the MCP tool of the same name)."""
    return {}


@pytest.fixture
def lab(load_lab_module, monkeypatch):
    """Load lab 4's ``agent`` and ``app``; other labs have an ``agent`` module too, so evict it."""
    monkeypatch.syspath_prepend(str(LAB_DIR))
    sys.modules.pop("agent", None)
    try:
        agent = load_lab_module(LAB, "agent")
        sys.modules["agent"] = agent
        app = load_lab_module(LAB, "app")
        fake = MagicMock()
        fake.session_state = {}
        monkeypatch.setattr(app, "st", fake)
        yield SimpleNamespace(agent=agent, app=app)
    finally:
        sys.modules.pop("agent", None)


def test_the_agent_has_the_two_mcp_tools_and_a_window_of_20(lab):
    agent = lab.agent.build_agent([run_query, get_table_schema], CONNECTION)

    assert agent.tool_names == ["run_query", "get_table_schema"]
    assert agent.conversation_manager.window_size == 20


def test_the_prompt_limits_the_agent_to_analytics_and_to_reading(lab):
    prompt = lab.agent.build_agent([run_query], CONNECTION).system_prompt

    assert "`analytics` schema" in prompt
    assert "get_table_schema" in prompt and "before" in prompt
    assert "show the sql" in prompt.lower()
    assert "cannot change data" in prompt
    assert "synthetic" in prompt


def test_the_prompt_sends_pre_2026_questions_to_the_lake_and_asks_for_a_union_and_sources(lab):
    prompt = lab.agent.build_agent([run_query], CONNECTION).system_prompt

    assert "before 2026-01-01" in prompt
    assert "only in analytics.order_lines_history" in prompt
    assert "Parquet in Amazon S3" in prompt and "aurora_analytics" in prompt
    assert "from 2026-01-01" in prompt and "analytics.orders" in prompt
    assert "UNION ALL" in prompt
    assert "which source" in prompt.lower()


def test_the_prompt_measures_relative_dates_from_the_data_and_never_from_the_clock(
    lab, lab4_seed
):
    prompt = lab.agent.build_agent([run_query], CONNECTION).system_prompt
    first, last = lab4_seed.WINDOW_START.date(), lab4_seed.WINDOW_END.date()

    assert str(first) in prompt and str(last) in prompt
    assert "max(ordered_at)" in prompt
    for clock in ("now()", "CURRENT_DATE", "current_timestamp"):
        assert re.search(rf"never [^.]*{re.escape(clock)}", prompt), clock
    assert "January to November" in prompt


def test_the_prompt_carries_the_connection_values_every_tool_call_needs(lab):
    prompt = lab.agent.build_agent([run_query], CONNECTION).system_prompt

    for value in CONNECTION.values():
        assert value in prompt


def test_a_missing_variable_surfaces_as_the_error_dict_not_an_exception(lab, monkeypatch):
    monkeypatch.delenv("DB_CLUSTER_ARN", raising=False)
    monkeypatch.delenv("MCP_READER_SECRET_ARN", raising=False)

    problem = lab.agent.start_agent()

    assert "DB_CLUSTER_ARN" in problem["error"]
    assert "`workshop-refresh-env` writes their ARNs" in problem["fix"]


def test_the_app_shows_the_error_and_the_fix_and_builds_no_agent(lab, monkeypatch):
    monkeypatch.setattr(
        lab.app, "start_agent", lambda: {"error": "DB_CLUSTER_ARN is not set", "fix": "Do task 1."}
    )

    assert lab.app.current_agent() is None
    message = lab.app.st.error.call_args.args[0]
    assert "DB_CLUSTER_ARN is not set" in message and "Do task 1." in message
    assert "agent" not in lab.app.st.session_state


def test_the_app_shows_a_refused_server_start_as_one_error_and_recovers_on_rerun(
    lab, monkeypatch
):
    from workshop_common.tools.analytics import server_start_problem

    monkeypatch.setattr(lab.app, "start_agent", server_start_problem)

    assert lab.app.current_agent() is None
    message = lab.app.st.error.call_args.args[0]
    assert message.startswith("The PostgreSQL MCP server did not start.")
    heading, causes = message.split("\n\n", 1)
    assert heading.endswith("gives the reason.")
    assert causes.startswith("The usual causes:\n- MCP_READER_SECRET_ARN")
    assert "agent" not in lab.app.st.session_state

    fixed = object()
    monkeypatch.setattr(lab.app, "start_agent", lambda: fixed)

    assert lab.app.current_agent() is fixed
    assert lab.app.st.session_state["agent"] is fixed


def test_main_stops_after_the_error_without_drawing_the_chat(lab, monkeypatch):
    monkeypatch.setattr(lab.app, "start_agent", lambda: {"error": "x", "fix": "y"})

    lab.app.main()

    lab.app.st.chat_input.assert_not_called()


def test_the_agent_is_built_once_per_session(lab, monkeypatch):
    built = []
    monkeypatch.setattr(lab.app, "start_agent", lambda: built.append(1) or object())

    first = lab.app.current_agent()

    assert lab.app.current_agent() is first
    assert built == [1]


def test_the_expander_shows_each_sql_statement_the_agent_sent(lab):
    sql = "SELECT category, sum(line_revenue)\nFROM analytics.order_lines\nGROUP BY 1"
    calls = [
        {
            "name": "run_query",
            "input": {"sql": sql, "database": "postgres"},
            "result": {"rows": [{"category": "Books"}]},
            "outcome": "1 row",
        },
        {
            "name": "get_table_schema",
            "input": {"table_name": "analytics.orders"},
            "result": {"rows": []},
            "outcome": "0 rows",
        },
    ]

    lab.app.show_tool_calls(calls)

    labels = [call.args[0] for call in lab.app.st.expander.call_args_list]
    start = "[live] run_query: SELECT category, sum(line_revenue) FROM analytics"
    assert labels[0].startswith(start)
    assert labels[0].endswith("(1 row)")
    assert labels[1] == "get_table_schema: analytics.orders (0 rows)"
    lab.app.st.code.assert_called_once_with(sql, language="sql")


def test_the_expander_title_says_whether_a_statement_read_live_or_lake_data(lab):
    calls = [
        {
            "name": "run_query",
            "input": {"sql": "SELECT count(*) FROM analytics.orders"},
            "result": {},
            "outcome": "1 row",
        },
        {
            "name": "run_query",
            "input": {"sql": "SELECT count(*) FROM analytics.order_lines_history"},
            "result": {},
            "outcome": "1 row",
        },
        {
            "name": "run_query",
            "input": {
                "sql": "SELECT 1 FROM analytics.order_items UNION ALL "
                "SELECT 1 FROM analytics.order_lines_history"
            },
            "result": {},
            "outcome": "2 rows",
        },
        {
            "name": "get_table_schema",
            "input": {"table_name": "analytics.order_lines_history"},
            "result": {},
            "outcome": "7 rows",
        },
    ]

    lab.app.show_tool_calls(calls)

    labels = [call.args[0] for call in lab.app.st.expander.call_args_list]
    assert labels[0].startswith("[live] run_query: ")
    assert labels[1].startswith("[lake] run_query: ")
    assert labels[2].startswith("[live + lake] run_query: ")
    assert labels[3] == "get_table_schema: analytics.order_lines_history (7 rows)"


class RowsAgent:
    """Streams one ``run_query`` call whose result is two rows, then the answer."""

    async def stream_async(self, question):
        use = {"toolUseId": "1", "name": "run_query", "input": {"sql": "SELECT region"}}
        yield {"message": {"content": [{"toolUse": use}]}}
        rows = [{"text": '{"region": "west"}'}, {"text": '{"region": "east"}'}]
        yield {"message": {"content": [{"toolResult": {"toolUseId": "1", "content": rows}}]}}
        yield {"data": "Two regions."}


def test_the_app_stores_each_mcp_result_as_rows_and_counts_them(lab):
    text, calls = asyncio.run(lab.app.stream_answer(RowsAgent(), "q", MagicMock(), MagicMock()))

    assert text == "Two regions."
    assert calls[0]["result"] == {"rows": [{"region": "west"}, {"region": "east"}]}
    assert calls[0]["outcome"] == "2 rows"


def test_a_failed_answer_shows_the_error_and_removes_the_unanswered_turn(lab):
    app = lab.app

    async def fail_after_adding(agent_arg, question, calls_box, answer_box):
        agent_arg.messages.append({"role": "user", "content": [{"text": question}]})
        raise RuntimeError("throttled after retries")

    app.stream_answer = fail_after_adding
    agent = SimpleNamespace(messages=[{"role": "user", "content": [{"text": "earlier"}]}])
    transcript = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "ok"}]

    app.ask(agent, "new question", transcript)

    app.st.error.assert_called_once()
    assert "throttled after retries" in app.st.error.call_args.args[0]
    assert [turn["content"] for turn in transcript] == ["earlier", "ok"]
    assert len(agent.messages) == 1


def test_the_cli_prints_no_result_for_a_tool_use_without_a_result(lab, monkeypatch, capsys):
    answered = {"toolUse": {"toolUseId": "a", "name": "run_query", "input": {"sql": "SELECT 1"}}}
    stopped = {"toolUse": {"toolUseId": "b", "name": "get_table_schema", "input": {}}}
    result = {"toolResult": {"toolUseId": "a", "content": [{"text": '{"n": 1}'}]}}
    agent = MagicMock(
        return_value="done",
        messages=[
            {"role": "assistant", "content": [answered, stopped]},
            {"role": "user", "content": [result]},
        ],
    )
    monkeypatch.setattr(lab.agent, "start_agent", lambda: agent)
    monkeypatch.setattr(sys, "argv", ["agent.py", "a question"])

    lab.agent.main()

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == 'tool: run_query("SELECT 1") -> 1 row'
    assert lines[1] == 'tool: get_table_schema("") -> no result'
    assert lines[-1] == "done"


def model_access_refused():
    return ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "No access to the model."}},
        "ConverseStream",
    )


def test_the_cli_stops_with_the_bedrock_fix_when_the_model_is_refused(
    lab, monkeypatch, bedrock_playing, capsys
):
    agent = Agent(model=bedrock_playing(model_access_refused()), callback_handler=None)
    monkeypatch.setattr(lab.agent, "start_agent", lambda: agent)
    monkeypatch.setattr(sys, "argv", ["agent.py", "a question"])

    with pytest.raises(SystemExit) as stopped:
        lab.agent.main()

    assert stopped.value.code == 1
    assert capsys.readouterr().err == (
        f"Amazon Bedrock in us-west-2 refused the call to {CLAUDE_SONNET}: the AWS identity "
        "in use is not allowed to call it, or its credentials have expired "
        "(AccessDeniedException: No access to the model). Fix: Allow the IAM role or user in use "
        f"to invoke {CLAUDE_SONNET} in us-west-2. If it uses temporary credentials, they may have "
        "expired: on the workshop box, run `unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY "
        "AWS_SESSION_TOKEN AWS_PROFILE` so the instance role is used; on your own computer, "
        "refresh your AWS credentials. Then run this again.\n"
    )
