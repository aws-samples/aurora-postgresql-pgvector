"""Tests for the lab 3 agent and Streamlit app, with Streamlit replaced by a recording double."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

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


def test_a_tool_call_is_labelled_with_its_query_or_movie_id(lab_modules):
    app = lab_modules.app
    calls = [
        {"name": "search_movies", "input": {"query": "heist", "k": 3}, "outcome": "3"},
        {"name": "summarize_reviews", "input": {"movie_id": 12}, "outcome": "summary"},
    ]
    for call in calls:
        call["result"] = {}

    app.show_tool_calls(calls)

    labels = [call.args[0] for call in app.st.expander.call_args_list]
    assert labels == ["search_movies: heist (3)", "summarize_reviews: 12 (summary)"]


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
