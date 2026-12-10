"""Tests for the shared chat loop, with Streamlit replaced by a recording double."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from workshop_common import streamlit_chat


class FakeAgent:
    """Streams a text chunk, a tool use, then its result and a final chunk."""

    def __init__(self, result_text='{"results": [1]}'):
        self.messages = []
        self.result_text = result_text

    async def stream_async(self, question):
        yield {"data": "Looking"}
        yield {"message": {"content": [{"toolUse": {"toolUseId": "1", "name": "t", "input": {}}}]}}
        done = {"toolUseId": "1", "content": [{"text": self.result_text}]}
        yield {"message": {"content": [{"toolResult": done}]}}
        yield {"data": " done"}


class Box:
    """A Streamlit container or placeholder that records what it shows."""

    def __init__(self):
        self.markdowns = []

    def markdown(self, text):
        self.markdowns.append(text)

    def empty(self):
        self.markdowns.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_the_stream_collects_the_text_and_each_tool_call():
    shown = []
    answer_box = Box()

    text, calls = asyncio.run(
        streamlit_chat.stream_answer(
            FakeAgent(), "q", Box(), answer_box, streamlit_chat.ToolCallView(shown.extend)
        )
    )

    assert text == "Looking done"
    assert [call["outcome"] for call in calls] == ["1 results"]
    assert shown == calls
    assert answer_box.markdowns[0] == "Looking" + streamlit_chat.CURSOR
    assert answer_box.markdowns[-1] == "Looking done"


def test_a_lab_can_supply_its_own_parser_and_description():
    _, calls = asyncio.run(
        streamlit_chat.stream_answer(
            FakeAgent("anything"),
            "q",
            Box(),
            Box(),
            streamlit_chat.ToolCallView(
                lambda calls: None,
                parse=lambda found: {"raw": found["content"][0]["text"]},
                describe=lambda payload: f"raw {payload['raw']}",
            ),
        )
    )

    assert calls[0]["outcome"] == "raw anything"


@pytest.fixture
def fake_st():
    st = MagicMock()
    st.empty.return_value = Box()
    return st


def test_a_failed_answer_shows_the_error_and_restores_the_history(fake_st):
    async def fail(agent, question, calls_box, answer_box):
        agent.messages.append("half a turn")
        raise RuntimeError("throttled")

    agent = SimpleNamespace(messages=["earlier"])
    transcript = [{"role": "user", "content": "earlier"}]

    streamlit_chat.ask(fake_st, agent, "new", transcript, fail)

    assert agent.messages == ["earlier"]
    assert [turn["content"] for turn in transcript] == ["earlier"]
    assert "throttled" in fake_st.error.call_args.args[0]


def test_a_successful_answer_is_recorded_with_its_calls(fake_st):
    async def answer(agent, question, calls_box, answer_box):
        return "yes", [{"name": "t"}]

    transcript: list[dict] = []

    streamlit_chat.ask(fake_st, SimpleNamespace(messages=[]), "q", transcript, answer)

    assert transcript == [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "yes", "calls": [{"name": "t"}]},
    ]
    fake_st.error.assert_not_called()


def test_replay_draws_each_turns_calls_then_its_text(fake_st):
    shown = []
    transcript = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "calls": [{"name": "t"}]},
    ]

    streamlit_chat.replay_transcript(fake_st, transcript, shown.append)

    assert shown == [[], [{"name": "t"}]]
    assert [call.args[0] for call in fake_st.markdown.call_args_list] == ["q", "a"]
