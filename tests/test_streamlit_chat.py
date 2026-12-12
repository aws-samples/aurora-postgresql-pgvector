"""Tests for the shared chat loop, with Streamlit replaced by a recording double."""

import asyncio
import itertools
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
from botocore.exceptions import ClientError
from conftest import ChatAgent, ScriptedModel, add_message, said, tool_hook
from strands import Agent, tool
from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent, HookRegistry
from streamlit.runtime.scriptrunner import RerunData, RerunException, StopException

from workshop_common import pacing, redaction, streamlit_chat
from workshop_common.agent_events import tool_results, tool_uses
from workshop_common.bedrock import AwsFailure
from workshop_common.pins import CLAUDE_HAIKU, CLAUDE_SONNET
from workshop_common.streamlit_ui import (
    ASSISTANT_AVATAR,
    BREATHING_CSS,
    LIVE_KEY,
    USER_AVATAR,
)


class Clock:
    """Stands in for ``time.perf_counter``; the fake agents move it as Strands' time passes."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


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
    """A Streamlit container that the tool calls are drawn in."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Slot:
    """An ``st.empty()`` placeholder: it shows one Markdown text or one container, or nothing."""

    def __init__(self):
        self.text = None
        self.holder = None

    def markdown(self, text):
        self.text, self.holder = text, None

    def empty(self):
        self.text, self.holder = None, None

    def container(self, key=None):
        inner = Slot()
        self.holder = SimpleNamespace(key=key, empty=lambda: inner, inner=inner)
        return self.holder

    def shown(self):
        """Return what a participant sees here: the text, (key, text) of a container, or None."""
        if self.holder is not None:
            return (self.holder.key, self.holder.inner.text)
        return self.text


class Page:
    """A recording Streamlit double whose ``st.empty()`` placeholders keep what they show."""

    def __init__(self):
        self.st = MagicMock()
        self.slots = []
        self.st.empty.side_effect = self.new_slot

    def new_slot(self):
        self.slots.append(Slot())
        return self.slots[-1]

    def answer_area(self):
        """Return the finished text and the live area of the first answer drawn."""
        final, live = self.slots[:2]
        return final.shown(), live.shown()


def test_the_answer_area_shows_a_label_or_the_streaming_text_with_the_dot_then_the_text():
    page = Page()
    answer = streamlit_chat.LiveAnswer(page.st)
    seen = []

    for step in (
        lambda: answer.working("Thinking"),
        lambda: answer.stream("Look"),
        lambda: answer.working("Searching"),
        lambda: answer.stream("Look done"),
        lambda: answer.markdown("Look done"),
        answer.clear,
    ):
        step()
        seen.append(page.answer_area())

    assert seen == [
        (None, (LIVE_KEY, "Thinking")),
        (None, (LIVE_KEY, "Look")),
        ("Look", (LIVE_KEY, "Searching")),
        (None, (LIVE_KEY, "Look done")),
        ("Look done", None),
        (None, None),
    ]


def test_the_stream_collects_the_text_and_each_tool_call():
    shown = Shown()
    answer = MagicMock()

    text, calls = asyncio.run(
        streamlit_chat.stream_answer(
            FakeAgent(), "q", Box(), answer, streamlit_chat.ToolCallView(shown)
        )
    )

    assert text == "Looking\n\n done"
    assert [found["outcome"] for found in calls] == ["1 result"]
    assert shown.steps == [(1, True, calls[0])]
    assert answer.mock_calls == [
        call.keep("Looking"),
        call.working("Running t"),
        call.keep("Looking"),
        call.working("Thinking"),
        call.stream("Looking\n\n done"),
        call.markdown("Looking\n\n done"),
    ]


def test_a_real_agent_s_words_before_a_tool_call_stay_a_paragraph_above_the_answer():
    """Markdown joins lines without a blank line between them, so the break is a blank line."""
    model = ScriptedModel(
        ("text then tool", "I'll check the schemas first.", "lookup", {"query": "q"}),
        ("text", "## Answer"),
    )
    agent = Agent(model=model, tools=[lookup], callback_handler=None)
    answer = MagicMock()

    text, _ = asyncio.run(
        streamlit_chat.stream_answer(
            agent, "q", Box(), answer, streamlit_chat.ToolCallView(Shown())
        )
    )

    assert text == "I'll check the schemas first.\n\n## Answer"
    assert answer.markdown.call_args_list == [call(text)]


def test_an_answer_with_no_words_before_its_tool_call_starts_without_a_break():
    model = ScriptedModel(("tool", "lookup", {"query": "q"}), ("text", "Done."))
    agent = Agent(model=model, tools=[lookup], callback_handler=None)

    text, _ = asyncio.run(
        streamlit_chat.stream_answer(
            agent, "q", Box(), MagicMock(), streamlit_chat.ToolCallView(Shown())
        )
    )

    assert text == "Done."


def test_the_label_names_the_calls_still_running_and_says_thinking_when_none_are():
    answer = MagicMock()
    view = streamlit_chat.ToolCallView(Shown(), phrases={"second": ("Checking", "")})

    asyncio.run(streamlit_chat.stream_answer(TwoToolsAgent(), "q", Box(), answer, view))

    assert [found for found in answer.mock_calls if found[0] != "keep"] == [
        call.working("Running first"),
        call.working("Running first and second"),
        call.working("Checking"),
        call.working("Thinking"),
        call.markdown(""),
    ]


def test_each_call_is_timed_from_its_own_start_to_its_own_end(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(streamlit_chat.time, "perf_counter", clock)

    _, calls = asyncio.run(
        streamlit_chat.stream_answer(
            TwoToolsAgent(clock), "q", Box(), MagicMock(), streamlit_chat.ToolCallView(Shown())
        )
    )

    assert [(found["name"], found["ms"]) for found in calls] == [("first", 38), ("second", 1200)]
    assert all(type(found["ms"]) is int for found in calls)


def test_the_tool_hooks_are_added_once_to_an_agent_that_answers_many_turns():
    agent = FakeAgent()

    for _ in range(3):
        asyncio.run(
            streamlit_chat.stream_answer(
                agent, "q", Box(), MagicMock(), streamlit_chat.ToolCallView(Shown())
            )
        )

    use = {"toolUseId": "x", "name": "t", "input": {}}
    event = BeforeToolCallEvent(agent=agent, selected_tool=None, tool_use=use, invocation_state={})
    assert len(list(agent.hooks.get_callbacks_for(event))) == 1


class StoppedOnceAgent(FakeAgent):
    """Is stopped during a tool call on its first turn, as a rerun stops a Streamlit script."""

    def __init__(self):
        super().__init__()
        self.turns = 0

    async def stream_async(self, question):
        self.turns += 1
        if self.turns == 1:
            stopped = {"toolUseId": "old", "name": "stopped", "input": {}}
            await tool_hook(self, BeforeToolCallEvent, stopped)
            raise RuntimeError("the script was stopped")
        async for event in super().stream_async(question):
            yield event


def test_a_call_left_running_by_a_stopped_turn_is_not_named_in_the_next_turn():
    agent = StoppedOnceAgent()
    view = streamlit_chat.ToolCallView(Shown())
    with pytest.raises(RuntimeError):
        asyncio.run(streamlit_chat.stream_answer(agent, "q", Box(), MagicMock(), view))
    answer = MagicMock()

    asyncio.run(streamlit_chat.stream_answer(agent, "q", Box(), answer, view))

    assert [found.args[0] for found in answer.working.call_args_list] == ["Running t", "Thinking"]


@tool
def lookup(query: str) -> str:
    """Look the query up."""
    return "a result"


@tool
async def streamed_lookup(query: str):
    """Look the query up, reporting progress: Strands passes each report on while it runs."""
    yield "half way"
    await asyncio.sleep(0)
    yield "another result"


def unanswered_tool_uses(messages: list[dict]) -> set[str]:
    """Return the ids of the tool uses in ``messages`` that have no tool result."""
    used = {use["toolUseId"] for message in messages for use in tool_uses(message)}
    answered = {found["toolUseId"] for message in messages for found in tool_results(message)}
    return used - answered


STOPS = [StopException, lambda: RerunException(RerunData())]
"""How Streamlit ends a running turn: Stop, or a widget used mid-turn.

A widget's rerun reaches the running script as ``RerunException`` because the config turns
``runner.fastReruns`` off; with fast reruns it would be a ``StopException`` and a second run.
"""


@pytest.mark.parametrize("names", [["lookup"], ["streamed_lookup"], ["lookup", "streamed_lookup"]])
@pytest.mark.parametrize("write", ["first", "last"])
@pytest.mark.parametrize("stop", STOPS, ids=["stop", "rerun"])
def test_a_stop_in_a_label_write_propagates_and_every_tool_use_keeps_its_result(names, write, stop):
    model = ScriptedModel(("tools", [(name, {"query": "q"}) for name in names]), ("text", "Done."))
    agent = Agent(model=model, tools=[lookup, streamed_lookup], callback_handler=None)
    stopping_write = 1 if write == "first" else 2 * len(names)
    writes = itertools.count(1)

    def label(text):
        if next(writes) == stopping_write:
            raise stop()

    answer = MagicMock()
    answer.working.side_effect = label
    view = streamlit_chat.ToolCallView(Shown())

    with pytest.raises((StopException, RerunException)):
        asyncio.run(streamlit_chat.stream_answer(agent, "q", Box(), answer, view))

    assert unanswered_tool_uses(agent.messages) == set()
    assert len(tool_results(agent.messages[-1])) == len(names)
    assert model.steps == [("text", "Done.")], "a stopped turn must not ask the model again"


def test_a_stopped_stream_logs_nothing_on_the_opentelemetry_context_logger(caplog):
    """A stop abandons Strands' spans; closing them later in another task must stay quiet."""
    model = ScriptedModel(("tool", "lookup", {"query": "q"}), ("text", "Done."))
    agent = Agent(model=model, tools=[lookup], callback_handler=None)
    answer = MagicMock()
    answer.working.side_effect = StopException
    view = streamlit_chat.ToolCallView(Shown())

    with pytest.raises(StopException):
        asyncio.run(streamlit_chat.stream_answer(agent, "q", Box(), answer, view))

    assert [record for record in caplog.records if record.name == "opentelemetry.context"] == []


def test_a_cancellation_in_a_label_write_is_raised_not_kept_as_a_stop():
    """A cancelled task must end; only Streamlit's stop or rerun waits for the tool results."""
    agent = ChatAgent()
    watch = streamlit_chat.tool_watch(agent)

    def cancelled(uses):
        raise asyncio.CancelledError

    watch.on_change = cancelled
    use = {"toolUseId": "1", "name": "t", "input": {}}
    event = BeforeToolCallEvent(agent=agent, selected_tool=None, tool_use=use, invocation_state={})

    with pytest.raises(asyncio.CancelledError):
        watch.tool_started(event)

    assert watch.stopped is None


@pytest.mark.parametrize("stop", STOPS, ids=["stop", "rerun"])
def test_a_stop_in_the_answer_drops_the_turn_and_draws_nothing_more(stop):
    page = Page()
    drawn = []

    async def stopped(agent, question, calls_box, answer_box):
        await add_message(agent, said("the question"))
        await add_message(agent, said("half a turn", "assistant"))
        drawn.append(len(page.st.mock_calls))
        raise stop()

    agent = ChatAgent(said("earlier"))
    transcript = [{"role": "user", "content": "earlier"}]

    with pytest.raises((StopException, RerunException)):
        streamlit_chat.ask(page.st, agent, "new", transcript, stopped, model_id=CLAUDE_SONNET)

    assert agent.messages == [said("earlier")]
    assert [turn["content"] for turn in transcript] == ["earlier"]
    after_stop = [name for name, _, _ in page.st.mock_calls[drawn[0] :]]
    assert after_stop == ["chat_message().__exit__"], "Streamlit refuses writes after a stop"
    assert streamlit_chat.FAILED_KEY not in page.st.session_state


def test_the_steps_are_numbered_in_order_from_one():
    shown = Shown()

    asyncio.run(
        streamlit_chat.stream_answer(
            TwoToolsAgent(), "q", Box(), MagicMock(), streamlit_chat.ToolCallView(shown)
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
            MagicMock(),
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
    return Page().st


@pytest.mark.parametrize("streamed", ["", "half an ans"], ids=["before any text", "mid-stream"])
def test_a_failed_answer_shows_the_error_restores_the_history_and_leaves_no_dot(streamed):
    page = Page()

    async def fail(agent, question, calls_box, answer_box):
        await add_message(agent, said("half a turn"))
        if streamed:
            answer_box.stream(streamed)
        raise RuntimeError("throttled")

    agent = ChatAgent(said("earlier"))
    transcript = [{"role": "user", "content": "earlier"}]

    streamlit_chat.ask(page.st, agent, "new", transcript, fail, model_id=CLAUDE_SONNET)

    assert agent.messages == [said("earlier")]
    assert [turn["content"] for turn in transcript] == ["earlier"]
    assert "throttled" in page.st.error.call_args.args[0]
    assert page.answer_area() == (None, None)


def failing_with(error: Exception):
    """Return a stream that fails at once with ``error``."""

    async def fail(agent, question, calls_box, answer_box):
        raise error

    return fail


def shown_failure(error: Exception, model_id: str = CLAUDE_SONNET) -> str:
    """Ask through the shared ``ask`` with a stream that fails, and return the error shown."""
    page = Page()
    page.st.session_state = {}
    streamlit_chat.ask(page.st, ChatAgent(), "q", [], failing_with(error), model_id=model_id)
    [shown] = [call.args[0] for call in page.st.error.call_args_list]
    assert page.st.session_state[streamlit_chat.FAILED_KEY]["error"] == shown
    return shown


DENIED = "You don't have access to the model with the specified model ID."


def test_a_refusal_bedrock_recognises_shows_its_fix_for_the_model_not_ask_again():
    response = {
        "Error": {"Code": "AccessDeniedException", "Message": DENIED},
        "ResponseMetadata": {"HTTPStatusCode": 403},
    }

    shown = shown_failure(ClientError(response, "ConverseStream"), CLAUDE_HAIKU)

    assert shown == (
        "The answer failed: Amazon Bedrock in us-west-2 refused the call to "
        "global.anthropic.claude-haiku-5-5: the AWS identity in use is not allowed to call it, or "
        "its credentials have expired (AccessDeniedException: You don't have access to the model "
        "with the specified model ID). Fix: Allow the IAM role or user in use to invoke "
        "global.anthropic.claude-haiku-5-5 in us-west-2, then try again. If it uses temporary "
        "credentials, they may have expired. On the workshop box, the instance role supplies the "
        "credentials: in the terminal that started this command or app, stop it, run `unset "
        "AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_PROFILE`, then start it "
        "again. On your own computer, refresh your AWS credentials, then start it again the same "
        "way."
    )


def test_a_failure_already_put_in_words_is_shown_as_it_is():
    shown = shown_failure(AwsFailure("Amazon Bedrock refused the embedding call. Fix: Wait."))

    assert shown == "The answer failed: Amazon Bedrock refused the embedding call. Fix: Wait."


@pytest.mark.parametrize(("error", "line"), [
    (RuntimeError("throttled"), "throttled"),
    (RuntimeError("The turn was not saved."), "The turn was not saved"),
    (RuntimeError("  lost the connection.  "), "lost the connection"),
    (TimeoutError(), "TimeoutError"),
], ids=["no period", "a period", "spaces", "no text"])
def test_any_other_failure_is_one_sentence_then_ask_again(error, line):
    assert shown_failure(error) == (
        f"The answer failed: {line}. Ask the question again in a moment."
    )


def test_the_dot_shows_at_once_and_a_successful_answer_ends_as_plain_text():
    page = Page()
    seen_at_start = []

    async def answer(agent, question, calls_box, answer_box):
        seen_at_start.append(page.answer_area())
        answer_box.stream("ye")
        return "yes", [{"name": "t"}]

    transcript: list[dict] = []

    streamlit_chat.ask(page.st, ChatAgent(), "q", transcript, answer, model_id=CLAUDE_SONNET)

    assert seen_at_start == [(None, (LIVE_KEY, "Thinking"))]
    assert page.answer_area() == ("yes", None)
    assert transcript == [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "yes", "calls": [{"name": "t"}]},
    ]
    page.st.error.assert_not_called()
    assert page.st.chat_message.call_args_list == [
        call("user", avatar=USER_AVATAR),
        call("assistant", avatar=ASSISTANT_AVATAR),
    ]


def test_only_the_static_css_goes_through_st_html_never_the_question_or_the_answer():
    page = Page()

    class MarkupAgent(FakeAgent):
        async def stream_async(self, question):
            yield {"data": "<b>model</b> <script>x</script>"}
            use = {"toolUseId": "1", "name": "t", "input": {"query": "<img src=x>"}}
            yield {"message": {"content": [{"toolUse": use}]}}
            await tool_hook(self, BeforeToolCallEvent, use)
            await tool_hook(self, AfterToolCallEvent, use)
            done = {"toolUseId": "1", "content": [{"text": '{"results": []}'}]}
            yield {"message": {"content": [{"toolResult": done}]}}

    def stream(agent, question, calls_box, answer_box):
        view = streamlit_chat.ToolCallView(Shown(), phrases={"t": ("Searching", "query")})
        return streamlit_chat.stream_answer(agent, question, calls_box, answer_box, view)

    page.st.session_state = {streamlit_chat.PENDING_KEY: "<i>user</i>"}

    streamlit_chat.take_question(
        page.st,
        "Ask",
        lambda question: streamlit_chat.ask(
            page.st, MarkupAgent(), question, [], stream, model_id=CLAUDE_SONNET
        ),
    )

    assert page.st.html.call_args_list == [call(streamlit_chat.CHAT_CSS)]
    assert page.answer_area() == ("<b>model</b> <script>x</script>", None)


@pytest.mark.parametrize("pending", [None, "How many?"], ids=["idle", "answering"])
def test_the_static_css_is_drawn_first_on_every_run_so_a_turn_never_waits_for_it(fake_st, pending):
    fake_st.session_state = {} if pending is None else {streamlit_chat.PENDING_KEY: pending}

    streamlit_chat.take_question(fake_st, "Ask", lambda question: None)

    assert fake_st.mock_calls[0] == call.html(streamlit_chat.CHAT_CSS)
    assert fake_st.html.call_count == 1
    assert BREATHING_CSS in streamlit_chat.CHAT_CSS
    assert streamlit_chat.WAIT_INPUT_CSS in streamlit_chat.CHAT_CSS


def test_the_latest_answer_is_replayed_as_its_turn_ended_and_earlier_answers_closed(fake_st):
    drawn = []
    transcript = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "calls": [{"name": "first"}]},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2", "calls": [{"name": "second"}]},
    ]

    streamlit_chat.replay_transcript(
        fake_st, transcript, lambda calls, live: drawn.append((calls and calls[0]["name"], live))
    )

    assert drawn == [([], False), ("first", False), ([], False), ("second", True)]


def test_replay_draws_each_turns_calls_then_its_text(fake_st):
    shown = []
    transcript = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "calls": [{"name": "t"}]},
    ]

    streamlit_chat.replay_transcript(fake_st, transcript, lambda calls, live: shown.append(calls))

    assert shown == [[], [{"name": "t"}]]
    assert [drawn.args[0] for drawn in fake_st.markdown.call_args_list] == ["q", "a"]
    fake_st.html.assert_not_called()
    fake_st.empty.assert_not_called()
    assert fake_st.chat_message.call_args_list == [
        call("user", avatar=USER_AVATAR),
        call("assistant", avatar=ASSISTANT_AVATAR),
    ]
    assert USER_AVATAR == ":material/person:"
    assert ASSISTANT_AVATAR == ":material/smart_toy:"


BURST_TEXT = " ".join(f"word{index}" for index in range(400))[:1875]
USE = {"toolUseId": "1", "name": "t", "input": {}}
USE_MESSAGE = {"message": {"content": [{"toolUse": USE}]}}
RESULT_MESSAGE = {
    "message": {
        "content": [{"toolResult": {"toolUseId": "1", "content": [{"text": '{"results": [1]}'}]}}]
    }
}


class ScriptedStream:
    """A fake agent that plays steps in order, to put each event where a test needs it.

    A step is an event dict to yield, a number of event-loop turns to wait (the pacer's task runs
    in them), ``"before"`` or ``"after"`` for the call's tool hook, or a function to call.
    ``yielded`` lists the events the stream has handed out.
    """

    def __init__(self, *steps):
        self.messages = []
        self.hooks = HookRegistry()
        self.steps = steps
        self.yielded = []

    async def stream_async(self, question):
        for step in self.steps:
            if isinstance(step, dict):
                self.yielded.append(step)
                yield step
            elif isinstance(step, int):
                for _ in range(step):
                    await asyncio.sleep(0)
            elif step == "before":
                await tool_hook(self, BeforeToolCallEvent, USE)
            elif step == "after":
                await tool_hook(self, AfterToolCallEvent, USE)
            else:
                step()


def burst(text=BURST_TEXT, pieces=3):
    """Return ``text`` as ``pieces`` data events that arrive with nothing between them."""
    size = -(-len(text) // pieces)
    return [{"data": text[start : start + size]} for start in range(0, len(text), size)]


def draws(answer, name="stream"):
    return [found.args[0] for found in getattr(answer, name).call_args_list]


def only_this_task_is_left():
    return asyncio.all_tasks() == {asyncio.current_task()}


def run_stream(agent, answer, view=None, after=None):
    async def scenario():
        view_ = view or streamlit_chat.ToolCallView(Shown())
        try:
            return await streamlit_chat.stream_answer(agent, "q", Box(), answer, view_)
        finally:
            if after:
                after()
            assert only_this_task_is_left(), "a pacing task outlived stream_answer"

    return asyncio.run(scenario())


def test_a_burst_that_arrives_at_once_types_out_and_the_finished_text_is_drawn_once_after(
    pacing_clock,
):
    answer = MagicMock()
    answer.markdown.side_effect = lambda text: ended.append(pacing_clock.now)
    ended = []

    text, _ = run_stream(ScriptedStream(*burst()), answer)

    shown = draws(answer)
    assert text == BURST_TEXT and len(BURST_TEXT) == 1875
    assert len(shown) >= 30
    assert shown[-1] == BURST_TEXT
    assert all(BURST_TEXT.startswith(step) for step in shown)
    assert answer.mock_calls[-1] == call.markdown(BURST_TEXT)
    assert len(draws(answer, "markdown")) == 1
    assert 1.0 <= ended[0] <= 1.5 + 2 * pacing.FRAME_SECONDS
    assert max(len(b) - len(a) for a, b in zip(["", *shown], shown)) < 150


def test_a_label_after_text_shows_the_text_in_full_and_is_not_drawn_over_until_new_text():
    page = Page()
    answer = streamlit_chat.LiveAnswer(page.st)
    seen = []
    snapshot = lambda: seen.append(page.answer_area())  # noqa: E731
    agent = ScriptedStream(
        *burst(BURST_TEXT[:600], 1),
        2,
        USE_MESSAGE,
        "before",
        40,
        snapshot,
        {"data": " more words"},
        3,
        snapshot,
        "after",
        RESULT_MESSAGE,
    )

    run_stream(agent, answer)

    full = BURST_TEXT[:600]
    assert seen[0] == (full, (LIVE_KEY, "Running t")), "the label must keep the screen"
    streaming = seen[1][1]
    assert streaming[0] == LIVE_KEY and streaming[1].startswith(full)
    assert seen[1][0] is None


def test_a_stop_raised_by_a_pacer_write_mid_reveal_propagates_and_nothing_more_is_drawn():
    answer = MagicMock()
    answer.stream.side_effect = [None, None, StopException()]

    with pytest.raises(StopException):
        run_stream(ScriptedStream(*burst(), 6, {"data": " late"}, 6), answer)

    assert answer.stream.call_count == 3
    assert draws(answer, "markdown") == []


@pytest.mark.parametrize("stop", STOPS, ids=["stop", "rerun"])
def test_a_stop_from_a_label_write_mid_reveal_cancels_the_pacer_and_draws_nothing_more(stop):
    answer = MagicMock()
    answer.working.side_effect = lambda label: (_ for _ in ()).throw(stop())
    agent = ScriptedStream(*burst(), 2, USE_MESSAGE, "before", 30, "after", RESULT_MESSAGE)

    with pytest.raises((StopException, RerunException)):
        run_stream(agent, answer)

    drawn = answer.stream.call_count
    assert 0 < drawn < 30
    assert answer.mock_calls[-1] != call.markdown(BURST_TEXT)
    assert "markdown" not in [name for name, _, _ in answer.mock_calls]


def test_a_stop_raised_by_a_pacer_write_before_a_tool_use_starts_waits_for_its_result():
    """The pacer's write can land after the message with the tool use, before its start hook."""
    answer = MagicMock()
    answer.stream.side_effect = StopException()
    agent = ScriptedStream(
        *burst(BURST_TEXT[:300], 1),
        4,
        USE_MESSAGE,
        4,
        "before",
        4,
        "after",
        RESULT_MESSAGE,
        {"data": " more"},
    )

    with pytest.raises(StopException):
        run_stream(agent, answer)

    assert RESULT_MESSAGE in agent.yielded, "the stop was raised before the tool had its result"
    assert {"data": " more"} not in agent.yielded, "the model must not be asked again"
    assert answer.stream.call_count == 1
    assert answer.working.call_args_list == []


def test_a_redacted_value_that_arrives_over_two_deltas_never_shows_on_any_frame(monkeypatch):
    host = "cluster-1.abc123.us-east-1.rds.amazonaws.com"
    monkeypatch.setitem(redaction._hidden, "PGHOST", host)
    filler = " and then some more words follow here" * 12
    pieces = [{"data": "Aurora lives at cluster-1.abc1"}, {"data": f"23.us-east-1.rds.{filler}"}]
    pieces[1]["data"] = "23.us-east-1.rds.amazonaws.com" + filler
    answer = MagicMock()
    view = streamlit_chat.ToolCallView(Shown(), redact=True)

    text, _ = run_stream(ScriptedStream(*pieces), answer, view)

    every = [found.args[0] for found in answer.mock_calls if found.args]
    assert len(draws(answer)) >= 5
    assert not [shown for shown in every if "cluster-1" in shown or "amazonaws" in shown]
    assert text.startswith("Aurora lives at <PGHOST>")


def test_the_stream_end_is_stamped_before_the_reveal_catches_up(monkeypatch, pacing_clock):
    clock = Clock()
    monkeypatch.setattr(streamlit_chat.time, "perf_counter", clock)

    class SlowBurst(ScriptedStream):
        async def stream_async(self, question):
            clock.now = 5.0
            async for event in super().stream_async(question):
                yield event
            clock.now = 7.0

    agent = SlowBurst(*burst())

    async def scenario():
        await streamlit_chat.stream_answer(
            agent, "q", Box(), MagicMock(), streamlit_chat.ToolCallView(Shown())
        )

    asyncio.run(scenario())

    assert streamlit_chat.tool_watch(agent).streamed_at == 7.0
    assert pacing_clock.now > 1.0, "the reveal took longer than the stamped stream"
