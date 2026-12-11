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
        first_step: The number of the turn's first tool call, 2 when the lab shows a step of its
            own before the agent's calls.
    """

    show: ShowToolCalls
    parse: Callable[[dict], dict] = parse_result
    describe: Callable[[dict], str] = describe_result
    first_step: int = 1


def _finished_call(use: dict, started: float, found: dict, view: ToolCallView) -> dict:
    """Return the call dict for a tool use whose ``toolResult`` just arrived."""
    ms = round((time.perf_counter() - started) * 1000)
    result = view.parse(found)
    return {
        "name": use["name"],
        "input": use["input"],
        "result": result,
        "outcome": view.describe(result),
        "ms": ms,
    }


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
        The answer text and the list of tool calls. Each call's ``ms`` is the time from the
        first sight of its ``toolUse`` to its ``toolResult``, in whole milliseconds.
    """
    pending: dict[str, dict] = {}
    started: dict[str, float] = {}
    calls: list[dict] = []
    text = ""
    async for event in agent.stream_async(question):
        if "data" in event:
            text += event["data"]
            answer_box.markdown(text + CURSOR)
        message = event.get("message", {})
        for use in tool_uses(message):
            pending[use["toolUseId"]] = use
            if use["toolUseId"] not in started:
                started[use["toolUseId"]] = time.perf_counter()
        for found in tool_results(message):
            use_id = found["toolUseId"]
            calls.append(_finished_call(pending[use_id], started[use_id], found, view))
            with calls_box:
                view.show(calls[-1:], first=view.first_step + len(calls) - 1, live=True)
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
