"""Tests for the lab 4 agent and Streamlit app, with Streamlit replaced by a recording double."""

import asyncio
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
from botocore.exceptions import ClientError
from conftest import LIBPQ_FAILURE, LIBPQ_FAILURE_SHOWN, ChatAgent, add_message, said
from strands import Agent, tool
from strands.hooks import HookRegistry

from workshop_common import redaction, streamlit_chat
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


CLUSTER_ARN = "arn:aws:rds:us-east-2:123456789012:cluster:apgpg-cluster"
SECRET_ARN = "arn:aws:secretsmanager:us-east-2:123456789012:secret:mcp-reader-AbC123"
LOGIN_FAILURE = {"error": LIBPQ_FAILURE, "fix": f"Check {CLUSTER_ARN} and {SECRET_ARN}."}


def test_a_start_error_hides_the_host_its_address_and_the_user_but_keeps_the_arns(
    lab, monkeypatch
):
    """As in Lab 6: an ARN is not a login detail, and the participant may need to fix it."""
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", SECRET_ARN)
    monkeypatch.setattr(lab.app, "start_agent", lambda: LOGIN_FAILURE)

    assert lab.app.current_agent() is None
    assert lab.app.st.error.call_args.args[0] == (
        f"{LIBPQ_FAILURE_SHOWN}\n\n{LOGIN_FAILURE['fix']}"
    )


def test_the_cli_start_error_hides_the_host_its_address_and_the_user_but_keeps_the_arns(
    lab, monkeypatch
):
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", SECRET_ARN)
    monkeypatch.setattr(lab.agent, "start_agent", lambda: LOGIN_FAILURE)
    monkeypatch.setattr(sys, "argv", ["agent.py", "a question"])

    with pytest.raises(SystemExit) as stopped:
        lab.agent.main()

    assert stopped.value.code == f"{LIBPQ_FAILURE_SHOWN}\n{LOGIN_FAILURE['fix']}"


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


def test_each_step_shows_the_sql_statement_then_the_rows(lab, expander_labels):
    sql = "SELECT category, sum(line_revenue)\nFROM analytics.order_lines\nGROUP BY 1"
    calls = [
        {
            "name": "run_query",
            "input": {"sql": sql, "database": "postgres"},
            "result": {"rows": [{"category": "Books"}]},
            "outcome": "1 row",
            "ms": 412,
        },
        {
            "name": "get_table_schema",
            "input": {"table_name": "analytics.orders"},
            "result": {"rows": []},
            "outcome": "0 rows",
            "ms": 1000,
        },
    ]

    lab.app.show_tool_calls(calls, first=1, live=True)

    assert expander_labels(lab.app.st) == [
        (
            ":gray[1] `run_query` :gray[SELECT category, sum(line\\_revenue) FROM "
            "analytics.order\\_lines GROUP BY...] :orange-badge[names live views] "
            ":orange-badge[1 row] :gray[412 ms]",
            True,
        ),
        (
            ":gray[2] `get_table_schema` :gray[analytics.orders] :yellow-badge[0 rows] "
            ":gray[1.0 s]",
            False,
        ),
    ]
    lab.app.st.code.assert_called_once_with(sql, language="sql")
    lab.app.st.dataframe.assert_called_once_with([{"category": "Books"}], hide_index=True)
    assert [c.kwargs for c in lab.app.st.json.call_args_list] == [{"expanded": False}] * 2
    order = [name for name, *_ in lab.app.st.mock_calls if name in ("code", "dataframe", "json")]
    assert order == ["code", "dataframe", "json", "json"]


def test_rows_that_are_not_all_objects_show_as_json_since_they_make_no_table(lab):
    rows = [{"category": "Books"}, 5, "x"]
    found = {
        "name": "run_query",
        "input": {"sql": "SELECT 1"},
        "result": {"rows": rows},
        "outcome": "3 rows",
    }

    lab.app.show_tool_calls([found])

    lab.app.st.dataframe.assert_not_called()
    assert lab.app.st.json.call_args_list[0] == call(rows)


def test_the_step_label_says_whether_a_statement_read_live_or_lake_data(lab, expander_labels):
    calls = [
        {
            "name": "run_query",
            "input": {"sql": "SELECT count(*) FROM analytics.orders"},
            "result": {"rows": [{"count": 1}]},
            "outcome": "1 row",
        },
        {
            "name": "run_query",
            "input": {"sql": "SELECT count(*) FROM analytics.order_lines_history"},
            "result": {"rows": [{"count": 1}]},
            "outcome": "1 row",
        },
        {
            "name": "run_query",
            "input": {
                "sql": "SELECT 1 FROM analytics.order_items UNION ALL "
                "SELECT 1 FROM analytics.order_lines_history"
            },
            "result": {"rows": [1, 1]},
            "outcome": "2 rows",
        },
        {
            "name": "get_table_schema",
            "input": {"table_name": "analytics.order_lines_history"},
            "result": {"rows": [{"column": "x"}] * 7},
            "outcome": "7 rows",
        },
    ]

    lab.app.show_tool_calls(calls)

    shown = [label for label, _ in expander_labels(lab.app.st)]
    assert shown[0].endswith(":orange-badge[names live views] :orange-badge[1 row]")
    assert shown[1].endswith(":violet-badge[names lake views] :orange-badge[1 row]")
    assert shown[2].endswith(":gray-badge[names live + lake views] :orange-badge[2 rows]")
    assert shown[3] == (
        ":gray[4] `get_table_schema` :gray[analytics.order\\_lines\\_history] :orange-badge[7 rows]"
    )


def test_a_failed_statement_shows_a_red_badge_and_the_servers_error(lab, expander_labels):
    found = {
        "name": "run_query",
        "input": {"sql": "DELETE FROM analytics.orders"},
        "result": {"error": "permission denied for view orders"},
        "outcome": "error: permission denied for view orders",
    }

    lab.app.show_tool_calls([found])

    assert expander_labels(lab.app.st)[0][0].endswith(
        ":orange-badge[names live views] :red-badge[error\\: permission denied for view orders]"
    )
    lab.app.st.error.assert_called_once_with("permission denied for view orders")
    lab.app.st.dataframe.assert_not_called()


def test_a_step_hides_the_connection_values_but_the_agents_call_keeps_them(lab):
    lab.agent.build_agent([run_query], CONNECTION)
    arguments = {"sql": "SELECT 1", **CONNECTION}
    unreachable = f"could not reach {CONNECTION['db_endpoint']}"
    found = {
        "name": "run_query",
        "input": arguments,
        "result": {"error": unreachable},
        "outcome": f"error: {unreachable}",
    }

    lab.app.show_tool_calls([found])

    st = lab.app.st
    for value in (CONNECTION["db_endpoint"], CONNECTION["cluster_identifier"]):
        assert value not in str(st.mock_calls)
    st.json.assert_called_once_with(
        {"input": {"sql": "SELECT 1"}, "result": {"error": "could not reach <db_endpoint>"}},
        expanded=False,
    )
    st.error.assert_called_once_with("could not reach <db_endpoint>")
    assert found["input"] == {"sql": "SELECT 1", **CONNECTION}


def test_a_submitted_question_is_answered_with_the_input_disabled(lab, monkeypatch):
    asked = []
    monkeypatch.setattr(lab.app, "ask", lambda agent, question, transcript: asked.append(question))
    monkeypatch.setattr(lab.app, "start_agent", object)
    st = lab.app.st
    st.session_state[streamlit_chat.PENDING_KEY] = "How many copies?"

    lab.app.main()

    assert asked == ["How many copies?"]
    st.chat_input.assert_called_with(
        streamlit_chat.WAIT, key=streamlit_chat.WAIT_KEY, disabled=True
    )
    st.rerun.assert_called_once_with()


def test_the_page_and_sidebar_follow_the_shared_look(lab, monkeypatch, shown_captions):
    monkeypatch.setattr(lab.app, "start_agent", lambda: {"error": "x", "fix": "y"})

    lab.app.main()

    st = lab.app.st
    st.set_page_config.assert_called_once_with(
        page_title="Analytics agent on Aurora PostgreSQL", layout="centered"
    )
    st.markdown.assert_any_call(":primary[Lab 4]")
    st.title.assert_called_once_with("Analytics agent on Aurora PostgreSQL")
    captions = shown_captions(st)
    assert captions[0] == lab.app.CAPTION and len(lab.app.CAPTION) < 120
    st.markdown.assert_any_call("`run_query`")
    st.markdown.assert_any_call("`get_table_schema`")
    assert captions[-1] == f"Model: {CLAUDE_SONNET}."
    st.error.assert_called_once_with("x\n\ny")


class RowsAgent:
    """Streams one ``run_query`` call whose result is two rows, then the answer."""

    def __init__(self):
        self.hooks = HookRegistry()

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


class EndpointAgent:
    """Streams an answer that names the cluster endpoint, in three pieces that split it."""

    PIECES = ("Connected to apgpg-clu", "ster.cluster-x.us-east-2", ".rds.amazonaws.com today.")

    def __init__(self):
        self.hooks = HookRegistry()

    async def stream_async(self, question):
        for piece in self.PIECES:
            yield {"data": piece}


def test_the_answer_hides_the_cluster_endpoint_even_while_it_streams(lab):
    assert "".join(EndpointAgent.PIECES) == f"Connected to {CONNECTION['db_endpoint']} today."
    lab.agent.build_agent([run_query], CONNECTION)
    answer = MagicMock()

    text, _ = asyncio.run(lab.app.stream_answer(EndpointAgent(), "q", MagicMock(), answer))

    assert text == "Connected to <db_endpoint> today."
    drawn = [c.args[0] for c in answer.mock_calls if c[0] in ("stream", "markdown")]
    assert drawn[-2:] == ["Connected to <db_endpoint> today."] * 2
    assert all(drawn[-1].startswith(shown) for shown in drawn)
    assert not [shown for shown in drawn if "apgpg" in shown or "amazonaws" in shown]


def test_each_streamed_prefix_extends_the_last_and_never_shows_part_of_a_hidden_value(
    monkeypatch,
):
    """``AnswerPrinter`` prints only what is new, so each result must start with the last."""
    endpoint = CONNECTION["db_endpoint"]
    monkeypatch.setenv("DB_CLUSTER_ARN", CLUSTER_ARN)
    monkeypatch.setenv("MCP_READER_SECRET_ARN", SECRET_ARN)
    redaction.hide("db_endpoint", endpoint)
    answer = (
        f"The cluster {CLUSTER_ARN} answers on {endpoint} with the secret {SECRET_ARN}. "
        f"Again: {SECRET_ARN}, {endpoint} and {CLUSTER_ARN}"
    )

    frames = [redaction.redacted_so_far(answer[:end]) for end in range(len(answer) + 1)]
    finished = redaction.redacted(answer)

    for before, after in zip(frames, [*frames[1:], finished]):
        assert after.startswith(before), (before, after)
    for frame in frames:
        for value in (CLUSTER_ARN, SECRET_ARN, endpoint):
            assert value[:8] not in frame, frame
    assert finished == (
        "The cluster <DB_CLUSTER_ARN> answers on <db_endpoint> with the secret "
        "<MCP_READER_SECRET_ARN>. Again: <MCP_READER_SECRET_ARN>, <db_endpoint> and "
        "<DB_CLUSTER_ARN>"
    )


def test_a_failed_answer_hides_the_cluster_endpoint_in_the_error(lab):
    lab.agent.build_agent([run_query], CONNECTION)

    async def fail(agent_arg, question, calls_box, answer_box):
        raise RuntimeError(f"the MCP server lost {CONNECTION['db_endpoint']}")

    lab.app.stream_answer = fail

    lab.app.ask(ChatAgent(), "q", [])

    shown = "The answer failed: the MCP server lost <db_endpoint>."
    assert lab.app.st.error.call_args.args[0].startswith(shown)
    assert lab.app.st.session_state[streamlit_chat.FAILED_KEY]["error"].startswith(shown)


def test_a_failed_answer_shows_the_error_and_removes_the_unanswered_turn(lab):
    app = lab.app

    async def fail_after_adding(agent_arg, question, calls_box, answer_box):
        await add_message(agent_arg, said(question))
        raise RuntimeError("throttled after retries")

    app.stream_answer = fail_after_adding
    agent = ChatAgent(said("earlier"))
    transcript = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "ok"}]

    app.ask(agent, "new question", transcript)

    app.st.error.assert_called_once()
    assert "throttled after retries" in app.st.error.call_args.args[0]
    assert [turn["content"] for turn in transcript] == ["earlier", "ok"]
    assert len(agent.messages) == 1


def test_a_refused_answer_names_the_agent_model_and_its_fix(lab):
    invalid = "The provided model identifier is invalid."
    response = {
        "Error": {"Code": "ValidationException", "Message": invalid},
        "ResponseMetadata": {"HTTPStatusCode": 400},
    }

    async def refuse(agent_arg, question, calls_box, answer_box):
        raise ClientError(response, "ConverseStream")

    lab.app.stream_answer = refuse

    lab.app.ask(ChatAgent(), "q", [])

    assert lab.app.st.error.call_args.args[0] == (
        f"The answer failed: Amazon Bedrock in us-west-2 refused the call to {CLAUDE_SONNET}: the "
        "model is not available in us-west-2 (ValidationException: The provided model identifier "
        "is invalid). Fix: Check the model ID and AWS_REGION. To use another Region, in the "
        "terminal that started this command or app, stop it, run `export AWS_REGION=<Region>`, "
        "then start it again."
    )


def test_the_cli_streams_the_answer_then_the_sql_with_no_result_for_an_unanswered_call(
    lab, monkeypatch, capsys, command_line_agent
):
    answered = {"toolUse": {"toolUseId": "a", "name": "run_query", "input": {"sql": "SELECT 1"}}}
    stopped = {"toolUse": {"toolUseId": "b", "name": "get_table_schema", "input": {}}}
    result = {"toolResult": {"toolUseId": "a", "content": [{"text": '{"n": 1}'}]}}
    agent = command_line_agent(
        [
            {"role": "assistant", "content": [answered, stopped]},
            {"role": "user", "content": [result]},
        ],
        "done",
    )
    monkeypatch.setattr(lab.agent, "start_agent", lambda: agent)
    monkeypatch.setattr(sys, "argv", ["agent.py", "a question"])

    lab.agent.main()

    assert capsys.readouterr().out.splitlines() == [
        "done",
        "",
        'tool: run_query("SELECT 1") -> 1 row',
        'tool: get_table_schema("") -> no result',
    ]
    assert agent.cleanups == 1, "the MCP server must be stopped once the question ends"


def test_the_cli_hides_the_cluster_endpoint_in_the_answer_it_streams(
    lab, monkeypatch, capsys, command_line_agent
):
    agent = command_line_agent([], f"Connected to {CONNECTION['db_endpoint']}, as a")

    def start():
        lab.agent.build_agent([run_query], CONNECTION)
        return agent

    monkeypatch.setattr(lab.agent, "start_agent", start)
    monkeypatch.setattr(sys, "argv", ["agent.py", "a question"])

    lab.agent.main()

    assert capsys.readouterr().out.splitlines() == ["Connected to <db_endpoint>, as a", ""]


def test_the_cli_tool_line_hides_the_cluster_endpoint_in_an_error(
    lab, monkeypatch, capsys, command_line_agent
):
    use = {"toolUse": {"toolUseId": "a", "name": "run_query", "input": {"sql": "SELECT 1"}}}
    unreachable = f'{{"error": "could not reach {CONNECTION['db_endpoint']}"}}'
    result = {"toolResult": {"toolUseId": "a", "content": [{"text": unreachable}]}}
    agent = command_line_agent(
        [{"role": "assistant", "content": [use]}, {"role": "user", "content": [result]}], "done"
    )

    def start():
        lab.agent.build_agent([run_query], CONNECTION)
        return agent

    monkeypatch.setattr(lab.agent, "start_agent", start)
    monkeypatch.setattr(sys, "argv", ["agent.py", "a question"])

    lab.agent.main()

    assert capsys.readouterr().out.splitlines()[-1] == (
        'tool: run_query("SELECT 1") -> error: could not reach <db_endpoint>'
    )


def model_access_refused():
    return ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "No access to the model."}},
        "ConverseStream",
    )


def test_the_cli_stops_with_the_bedrock_fix_when_the_model_is_refused(
    lab, monkeypatch, bedrock_playing, capsys
):
    agent = Agent(model=bedrock_playing(model_access_refused()), callback_handler=None)
    cleanups = []
    monkeypatch.setattr(agent, "cleanup", lambda: cleanups.append(True))
    monkeypatch.setattr(lab.agent, "start_agent", lambda: agent)
    monkeypatch.setattr(sys, "argv", ["agent.py", "a question"])

    with pytest.raises(SystemExit) as stopped:
        lab.agent.main()

    assert stopped.value.code == 1
    assert cleanups == [True], "a refused model call must still stop the MCP server"
    assert capsys.readouterr().err == (
        f"Amazon Bedrock in us-west-2 refused the call to {CLAUDE_SONNET}: the AWS identity in use "
        "is not allowed to call it, or its credentials have expired (AccessDeniedException: No "
        f"access to the model). Fix: Allow the IAM role or user in use to invoke {CLAUDE_SONNET} "
        "in us-west-2, then try again. If it uses temporary credentials, they may have expired. "
        "On the workshop box, the instance role supplies the credentials: in the terminal that "
        "started this command or app, stop it, run `unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY "
        "AWS_SESSION_TOKEN AWS_PROFILE`, then start it again. On your own computer, refresh your "
        "AWS credentials, then start it again the same way.\n"
    )


def test_a_running_query_is_named_with_its_sql_while_it_runs(lab, tool_agent, live_labels):
    agent = tool_agent(
        ("get_table_schema", {"table_name": "orders_by_region"}),
        ("run_query", {"sql": "SELECT region FROM orders_by_region"}),
        result_text='{"region": "west"}',
    )
    answer = MagicMock()

    asyncio.run(lab.app.stream_answer(agent, "q", MagicMock(), answer))

    assert live_labels(answer)[::2] == [
        "Reading table schema\\: orders\\_by\\_region",
        "Running SQL\\: SELECT region FROM orders\\_by\\_region",
    ]
