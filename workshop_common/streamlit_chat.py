"""The chat loop the lab apps share: stream an answer, list tool calls, keep the transcript.

The functions take the ``streamlit`` module (``st``) as an argument instead of importing it, so
each lab app keeps its own ``st`` and the app tests can replace it with a recording double.
Lab-specific rendering (how one tool call looks) stays in each lab and is passed in.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol
from weakref import WeakKeyDictionary

from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent, HookProvider, HookRegistry

from workshop_common.agent_events import describe_result, parse_result, tool_results, tool_uses
from workshop_common.streamlit_ui import ASSISTANT_AVATAR, USER_AVATAR

CURSOR = "▌"
AVATARS = {"user": USER_AVATAR, "assistant": ASSISTANT_AVATAR}

StreamAnswer = Callable[[Any, str, Any, Any], Awaitable[tuple[str, list[dict]]]]


class ShowToolCalls(Protocol):
    """Draws tool calls as numbered steps inside the current Streamlit context."""

    def __call__(self, calls: list[dict], first: int = 1, live: bool = False) -> None:
        """Show ``calls`` numbered from ``first``; ``live`` is True while the turn is answered."""


@dataclass(frozen=True)
class ToolCallView:
    """How one lab reads and shows its tool calls.

    Attributes:
        show: Renders a list of call dicts (``name``, ``input``, ``result``, ``outcome`` and
            ``ms``) as steps numbered from ``first``.
        parse: Turns a ``toolResult`` block into the dict stored as the call's ``result``.
        describe: Turns that dict into the one-line ``outcome``.
    """

    show: ShowToolCalls
    parse: Callable[[dict], dict] = parse_result
    describe: Callable[[dict], str] = describe_result


class ToolWatch(HookProvider):
    """Times an agent's tool calls through Strands' tool hooks.

    Strands 1.48 runs the tool calls of one model message concurrently and adds their results
    in one message once the slowest ends, so the time that message arrives would give every
    call the slowest call's duration. The hooks fire as each call starts and as it ends.
    """

    def __init__(self) -> None:
        self.started: dict[str, float] = {}
        self.ms: dict[str, int] = {}

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        """Listen for each tool call's start and end."""
        registry.add_callback(BeforeToolCallEvent, self.tool_started)
        registry.add_callback(AfterToolCallEvent, self.tool_ended)

    def tool_started(self, event: BeforeToolCallEvent) -> None:
        """Note when the call starts."""
        self.started[event.tool_use["toolUseId"]] = time.perf_counter()

    def tool_ended(self, event: AfterToolCallEvent) -> None:
        """Keep the call's duration in whole milliseconds until its result is shown."""
        started = self.started.pop(event.tool_use["toolUseId"], None)
        if started is not None:
            self.ms[event.tool_use["toolUseId"]] = round((time.perf_counter() - started) * 1000)


_WATCHES: WeakKeyDictionary[Any, ToolWatch] = WeakKeyDictionary()


def tool_watch(agent) -> ToolWatch:
    """Return the agent's ``ToolWatch``, adding its hooks the first time the agent answers.

    An agent lives for a whole session and Strands cannot remove a hook, so each agent gets
    one watch for all its turns.
    """
    watch = _WATCHES.get(agent)
    if watch is None:
        watch = _WATCHES[agent] = ToolWatch()
        agent.hooks.add_hook(watch)
    return watch


def _finished_call(use: dict, ms: int | None, found: dict, view: ToolCallView) -> dict:
    """Return the call dict for a tool use whose ``toolResult`` just arrived."""
    result = view.parse(found)
    call = {
        "name": use["name"],
        "input": use["input"],
        "result": result,
        "outcome": view.describe(result),
    }
    if ms is not None:
        call["ms"] = ms
    return call


async def stream_answer(
    agent, question: str, calls_box, answer_box, view: ToolCallView
) -> tuple[str, list[dict]]:
    """Stream the agent's answer into ``answer_box`` and render each tool call as it finishes.

    Args:
        agent: The Strands agent.
        question: The participant's question.
        calls_box: A Streamlit container that receives one rendered tool call at a time.
        answer_box: A Streamlit placeholder that receives the growing answer text.
        view: How the lab reads and shows a tool call.

    Returns:
        The answer text and the list of tool calls. Each call's ``ms`` is its own run time, from
        Strands' hook before the call to the one after it, in whole milliseconds.
    """
    watch = tool_watch(agent)
    pending: dict[str, dict] = {}
    calls: list[dict] = []
    text = ""
    async for event in agent.stream_async(question):
        if "data" in event:
            text += event["data"]
            answer_box.markdown(text + CURSOR)
        message = event.get("message", {})
        for use in tool_uses(message):
            pending[use["toolUseId"]] = use
        for found in tool_results(message):
            use_id = found["toolUseId"]
            calls.append(_finished_call(pending[use_id], watch.ms.pop(use_id, None), found, view))
            with calls_box:
                view.show(calls[-1:], first=len(calls), live=True)
    answer_box.markdown(text)
    return text, calls


def replay_transcript(st, transcript: list[dict], show_tool_calls: ShowToolCalls) -> None:
    """Draw every earlier turn: the tool calls of an answer, then its text."""
    for turn in transcript:
        with st.chat_message(turn["role"], avatar=AVATARS[turn["role"]]):
            show_tool_calls(turn.get("calls", []))
            st.markdown(turn["content"])


def ask(st, agent, question: str, transcript: list[dict], stream: StreamAnswer) -> None:
    """Show the question, stream the agent's answer and record both in the transcript.

    When the answer fails (for example throttling after the retries), show the error, drop the
    unanswered turn from the transcript and restore the agent's history, so the next question
    starts from a consistent conversation.
    """
    history_length = len(agent.messages)
    transcript.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(question)
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        calls_box, answer_box = st.container(), st.empty()
        try:
            text, calls = asyncio.run(stream(agent, question, calls_box, answer_box))
        except Exception as error:  # any model or tool failure must leave the session usable
            del agent.messages[history_length:]
            transcript.pop()
            answer_box.empty()
            st.error(f"The answer failed: {error}. Ask the question again in a moment.")
            return
    transcript.append({"role": "assistant", "content": text, "calls": calls})
