"""Tests for the shared chat loop, with Streamlit replaced by a recording double."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent, HookRegistry

from workshop_common import streamlit_chat
from workshop_common.streamlit_ui import ASSISTANT_AVATAR, USER_AVATAR


class Clock:
    """Stands in for ``time.perf_counter``; the fake agents move it as Strands' time passes."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


async def tool_hook(agent, event_type, use):
    """Fire a Strands tool hook for ``use`` on ``agent``, as the tool executor does."""
    extra = {"result": {"toolUseId": use["toolUseId"]}} if event_type is AfterToolCallEvent else {}
    event = event_type(agent=agent, selected_tool=None, tool_use=use, invocation_state={}, **extra)
    await agent.hooks.invoke_callbacks_async(event)


class FakeAgent:
    """Streams a text chunk, a tool use, then its result and a final chunk."""

    def __init__(self, result_text='{"results": [1]}', clock=None):
        self.messages = []
        self.hooks = HookRegistry()
        self.result_text = result_text
        self.clock = clock or Clock()

    async def stream_async(self, question):
        yield {"data": "Looking"}
        use = {"toolUseId": "1", "name": "t", "input": {}}
        yield {"message": {"content": [{"toolUse": use}]}}
        await tool_hook(self, BeforeToolCallEvent, use)
        self.clock.now += 0.038
        await tool_hook(self, AfterToolCallEvent, use)
        done = {"toolUseId": "1", "content": [{"text": self.result_text}]}
        yield {"message": {"content": [{"toolResult": done}]}}
        yield {"data": " done"}


class TwoToolsAgent:
    """Calls two tools from one model message, as Strands 1.48 does.

    The tool executor runs both calls concurrently and adds one message that holds both results
    once the slower call ends. The message with both uses arrives twice, as Strands may send it.
    """

    def __init__(self, clock=None):
        self.messages = []
        self.hooks = HookRegistry()
        self.clock = clock or Clock()

    async def stream_async(self, question):
        uses = [
            {"toolUseId": "a", "name": "first", "input": {}},
            {"toolUseId": "b", "name": "second", "input": {}},
        ]
        self.clock.now = 10.0
        yield {"message": {"content": [{"toolUse": use} for use in uses]}}
        yield {"message": {"content": [{"toolUse": use} for use in uses]}}
        for use in uses:
            await tool_hook(self, BeforeToolCallEvent, use)
        self.clock.now = 10.038
        await tool_hook(self, AfterToolCallEvent, uses[0])
        self.clock.now = 11.2
        await tool_hook(self, AfterToolCallEvent, uses[1])
        results = [
            {
                "toolResult": {
                    "toolUseId": use["toolUseId"],
                    "content": [{"text": '{"results": []}'}],
                }
            }
            for use in uses
        ]
        yield {"message": {"content": results}}


class Shown:
    """Records each call of a lab's ``show`` with its step number and live flag."""

    def __init__(self):
        self.steps = []

    def __call__(self, calls, first=1, live=False):
        self.steps.extend((first + offset, live, found) for offset, found in enumerate(calls))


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
    shown = Shown()
    answer_box = Box()

    text, calls = asyncio.run(
        streamlit_chat.stream_answer(
            FakeAgent(), "q", Box(), answer_box, streamlit_chat.ToolCallView(shown)
        )
    )

    assert text == "Looking done"
    assert [found["outcome"] for found in calls] == ["1 result"]
    assert shown.steps == [(1, True, calls[0])]
    assert answer_box.markdowns[0] == "Looking" + streamlit_chat.CURSOR
    assert answer_box.markdowns[-1] == "Looking done"


def test_each_call_is_timed_from_its_own_start_to_its_own_end(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(streamlit_chat.time, "perf_counter", clock)

    _, calls = asyncio.run(
        streamlit_chat.stream_answer(
            TwoToolsAgent(clock), "q", Box(), Box(), streamlit_chat.ToolCallView(Shown())
        )
    )

    assert [(found["name"], found["ms"]) for found in calls] == [("first", 38), ("second", 1200)]
    assert all(type(found["ms"]) is int for found in calls)


def test_the_tool_hooks_are_added_once_to_an_agent_that_answers_many_turns():
    agent = FakeAgent()

    for _ in range(3):
        asyncio.run(
            streamlit_chat.stream_answer(
                agent, "q", Box(), Box(), streamlit_chat.ToolCallView(Shown())
            )
        )

    use = {"toolUseId": "x", "name": "t", "input": {}}
    event = BeforeToolCallEvent(agent=agent, selected_tool=None, tool_use=use, invocation_state={})
    assert len(list(agent.hooks.get_callbacks_for(event))) == 1


def test_the_steps_are_numbered_in_order_from_one():
    shown = Shown()

    asyncio.run(
        streamlit_chat.stream_answer(
            TwoToolsAgent(), "q", Box(), Box(), streamlit_chat.ToolCallView(shown)
        )
    )

    assert [(number, live, found["name"]) for number, live, found in shown.steps] == [
        (1, True, "first"),
        (2, True, "second"),
    ]


def test_a_lab_can_supply_its_own_parser_and_description():
    _, calls = asyncio.run(
        streamlit_chat.stream_answer(
            FakeAgent("anything"),
            "q",
            Box(),
            Box(),
            streamlit_chat.ToolCallView(
                Shown(),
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
    assert fake_st.chat_message.call_args_list == [
        call("user", avatar=USER_AVATAR),
        call("assistant", avatar=ASSISTANT_AVATAR),
    ]


def test_replay_draws_each_turns_calls_then_its_text(fake_st):
    shown = []
    transcript = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "calls": [{"name": "t"}]},
    ]

    streamlit_chat.replay_transcript(fake_st, transcript, shown.append)

    assert shown == [[], [{"name": "t"}]]
    assert [drawn.args[0] for drawn in fake_st.markdown.call_args_list] == ["q", "a"]
    assert fake_st.chat_message.call_args_list == [
        call("user", avatar=USER_AVATAR),
        call("assistant", avatar=ASSISTANT_AVATAR),
    ]
    assert USER_AVATAR == ":material/person:"
    assert ASSISTANT_AVATAR == ":material/smart_toy:"
