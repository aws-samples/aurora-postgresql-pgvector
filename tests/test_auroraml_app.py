"""Tests for the lab 3 agent and Streamlit app, with Streamlit replaced by a recording double."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from workshop_common import streamlit_chat
from workshop_common.pins import CLAUDE_SONNET, EMBEDDING_MODEL

LAB = "03-aurora-ml"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB


@pytest.fixture
def lab_modules(load_lab_module, monkeypatch):
    """Load lab 3's ``agent`` and ``app``; lab 2 has an ``agent`` module too, so evict it."""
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


def test_the_agent_has_the_three_aurora_ml_tools_and_a_window_of_20(lab_modules):
    agent = lab_modules.agent.build_agent()

    assert agent.tool_names == ["recommend_movies", "search_movies", "summarize_reviews"]
    assert agent.conversation_manager.window_size == 20


def test_the_system_prompt_says_summaries_are_produced_inside_the_database(lab_modules):
    prompt = lab_modules.agent.SYSTEM_PROMPT

    assert "inside the database" in prompt
    assert "`error` and a `fix`" in prompt


def test_tool_results_are_parsed_and_described(lab_modules):
    module = lab_modules.agent

    def block(text: str) -> dict:
        return {"content": [{"text": text}]}

    assert module.describe_result(module.parse_result(block('{"results": [1, 2]}'))) == "2 results"
    assert module.describe_result(module.parse_result(block('{"summary": "x"}'))) == "summary"
    assert module.describe_result(module.parse_result(block('{"error": "no aws_ml"}'))) == (
        "error: no aws_ml"
    )
    assert module.parse_result(block("not json")) == {"error": "not json"}


def test_each_tool_call_is_a_step_labelled_with_its_query_or_movie_id(lab_modules, expander_labels):
    app = lab_modules.app
    calls = [
        {"name": "search_movies", "input": {"query": "heist", "k": 3}, "outcome": "3 results"},
        {"name": "summarize_reviews", "input": {"movie_id": 12}, "outcome": "summary"},
    ]
    calls[0]["ms"] = 240
    calls[0]["result"] = {"results": []}
    calls[1]["result"] = {"movie_id": 12, "title": "Heat", "summary": "Tense."}

    app.show_tool_calls(calls, first=1, live=True)

    assert expander_labels(app.st) == [
        (":gray[1] `search_movies` :gray[heist] :blue-badge[3 results] :gray[240 ms]", True),
        (":gray[2] `summarize_reviews` :gray[12] :blue-badge[summary]", False),
    ]


def test_a_search_shows_the_movies_with_their_distance(lab_modules):
    app = lab_modules.app
    movie = {"id": 7, "title": "Heat", "overview": "A heist.", "poster": "/p.jpg", "distance": 0.21}
    found = {
        "name": "search_movies",
        "input": {"query": "heist"},
        "result": {"results": [movie]},
        "outcome": "1 result",
    }

    app.show_tool_calls([found])

    rows = app.st.dataframe.call_args.args[0]
    assert rows == [{"ID": 7, "Title": "Heat", "Distance": 0.21, "Overview": "A heist."}]
    assert app.st.dataframe.call_args.kwargs["hide_index"] is True
    app.st.column_config.ProgressColumn.assert_called_once_with(
        "Distance",
        help="Cosine distance from pgvector, lower is closer",
        min_value=0.0,
        max_value=1.0,
        format="%.3f",
    )
    app.st.json.assert_called_once_with(
        {"input": found["input"], "result": found["result"]}, expanded=False
    )


def test_a_recommendation_shows_the_movies_without_a_distance(lab_modules):
    app = lab_modules.app
    movie = {"id": 7, "title": "Heat", "overview": "A heist.", "poster": "/p.jpg"}
    found = {
        "name": "recommend_movies",
        "input": {"query": "heist"},
        "result": {"results": [movie]},
        "outcome": "1 result",
    }

    app.show_tool_calls([found])

    assert app.st.dataframe.call_args.args[0] == [
        {"ID": 7, "Title": "Heat", "Overview": "A heist."}
    ]
    app.st.column_config.ProgressColumn.assert_not_called()


def test_a_summary_shows_the_title_and_the_summary_text(lab_modules):
    app = lab_modules.app
    found = {
        "name": "summarize_reviews",
        "input": {"movie_id": 7},
        "result": {"movie_id": 7, "title": "Heat [1995]", "summary": "Reviewers praise it."},
        "outcome": "summary",
    }

    app.show_tool_calls([found])

    markdowns = [c.args[0] for c in app.st.markdown.call_args_list]
    assert markdowns == ["**Heat \\[1995\\]**", "Reviewers praise it."]
    app.st.dataframe.assert_not_called()


def test_zero_results_are_orange_and_an_error_is_red_with_its_fix(lab_modules, expander_labels):
    app = lab_modules.app
    calls = [
        {"name": "recommend_movies", "input": {"query": "x"}, "result": {"results": []}},
        {"name": "summarize_reviews", "input": {"movie_id": 9}},
    ]
    calls[0]["outcome"] = "0 results"
    calls[1]["result"] = {"error": "no movie has the id 9", "fix": "Find an id first."}
    calls[1]["outcome"] = "error: no movie has the id 9"

    app.show_tool_calls(calls)

    assert expander_labels(app.st)[0][0].endswith(":orange-badge[0 results]")
    assert expander_labels(app.st)[1][0].endswith(":red-badge[error\\: no movie has the id 9]")
    app.st.error.assert_called_once_with("no movie has the id 9\n\nFind an id first.")
    app.st.dataframe.assert_not_called()


def test_a_submitted_question_is_answered_with_the_input_disabled(lab_modules, monkeypatch):
    app = lab_modules.app
    asked = []
    monkeypatch.setattr(app, "ask", lambda agent, question, transcript: asked.append(question))
    st = app.st
    st.session_state[streamlit_chat.PENDING_KEY] = "How many copies?"

    app.main()

    assert asked == ["How many copies?"]
    st.chat_input.assert_called_once_with(
        streamlit_chat.WAIT, key=streamlit_chat.QUESTION_KEY, disabled=True
    )
    st.rerun.assert_called_once_with()


def test_the_page_and_sidebar_follow_the_shared_look(lab_modules, shown_captions):
    app = lab_modules.app
    app.st.chat_input.return_value = None

    app.main()

    app.st.set_page_config.assert_called_once_with(
        page_title="In-database AI on Aurora PostgreSQL", layout="centered"
    )
    app.st.markdown.assert_any_call(":primary[Lab 3]")
    app.st.title.assert_called_once_with("In-database AI on Aurora PostgreSQL")
    captions = shown_captions(app.st)
    assert captions[0] == app.CAPTION and len(app.CAPTION) < 120
    for name in ("recommend_movies", "search_movies", "summarize_reviews"):
        app.st.markdown.assert_any_call(f"`{name}`")
    app.st.markdown.assert_any_call("**Tools**")
    assert CLAUDE_SONNET in captions[-1] and EMBEDDING_MODEL in captions[-1]


def test_a_failed_answer_shows_the_error_and_removes_the_unanswered_turn(lab_modules):
    app = lab_modules.app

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


def test_a_successful_answer_is_appended_to_the_transcript(lab_modules):
    app = lab_modules.app

    async def answer(agent_arg, question, calls_box, answer_box):
        return "the answer", [{"name": "recommend_movies"}]

    app.stream_answer = answer
    transcript: list[dict] = []

    app.ask(SimpleNamespace(messages=[]), "q", transcript)

    assert [turn["role"] for turn in transcript] == ["user", "assistant"]
    assert transcript[1]["content"] == "the answer"
    app.st.error.assert_not_called()


def test_the_agent_is_built_once_per_session(lab_modules):
    first = lab_modules.app.current_agent()

    assert lab_modules.app.current_agent() is first


def test_a_running_tool_is_named_with_its_main_argument_while_it_runs(
    lab_modules, tool_agent, live_labels
):
    agent = tool_agent(
        ("recommend_movies", {"query": "space heist"}),
        ("search_movies", {"query": "heist", "k": 5}),
        ("summarize_reviews", {"movie_id": 42}),
    )
    answer = MagicMock()

    asyncio.run(lab_modules.app.stream_answer(agent, "q", MagicMock(), answer))

    assert live_labels(answer)[::2] == [
        "Recommending movies\\: space heist",
        "Searching movies\\: heist",
        "Summarizing movie reviews\\: 42",
    ]


def test_the_command_line_streams_the_answer_then_lists_the_tool_calls(
    lab_modules, monkeypatch, capsys, command_line_agent, one_tool_call
):
    found = '{"results": [{"title": "Heat"}]}'
    agent = command_line_agent(one_tool_call("search_movies", {"query": "heist"}, found), "Heat.")
    monkeypatch.setattr(lab_modules.agent, "build_agent", lambda: agent)
    monkeypatch.setattr(sys, "argv", ["agent.py", "A heist film?"])

    lab_modules.agent.main()

    assert capsys.readouterr().out.splitlines() == [
        "Heat.",
        "",
        'tool: search_movies({"query": "heist"}) -> 1 result',
    ]
