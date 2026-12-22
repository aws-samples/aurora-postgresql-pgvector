"""The chat loop the lab apps share: stream an answer, list tool calls, keep the transcript.

The functions take the ``streamlit`` module (``st``) as an argument instead of importing it, so
each lab app keeps its own ``st`` and the app tests can replace it with a recording double.
Lab-specific rendering (how one tool call looks) stays in each lab and is passed in.

While a turn is answered, a breathing dot follows either a short label naming what runs
(``Thinking``, a tool and its argument) or the answer text as it is revealed. The text goes
through a ``Pacer``, which shows what has arrived at a steady pace: Claude Sonnet 5.5 sends the
answer after a tool call in one burst, and the pacer makes that read as typing. The dot is drawn
by the static ``BREATHING_CSS``; model and participant text only ever go through
``st.markdown``.
A disabled input stands in for the chat input for the whole turn (``take_question``), so a
second question cannot rerun the script and stop the turn.

After Stop, Streamlit refuses every write, so what a stopped turn drew stays. The static CSS
therefore reads the state Streamlit 1.68 sets on the app root (``data-test-script-state``):
the live label and the disabled input show only while the script runs. ``take_question`` draws
that CSS (``CHAT_CSS``) on every run, so it is in place before a turn draws its first frame.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Protocol
from weakref import WeakKeyDictionary

from strands.hooks import (
    AfterToolCallEvent,
    BeforeToolCallEvent,
    HookOrder,
    HookProvider,
    HookRegistry,
    MessageAddedEvent,
)

from workshop_common.agent_events import describe_result, parse_result, tool_results, tool_uses
from workshop_common.bedrock import bedrock_problem, region
from workshop_common.pacing import Pacer
from workshop_common.redaction import redacted, redacted_so_far
from workshop_common.streamlit_ui import (
    ASSISTANT_AVATAR,
    BREATHING_CSS,
    LIVE_KEY,
    USER_AVATAR,
    running_label,
)

# Strands attaches its OpenTelemetry context in the task that asyncio.run copies for a turn. A
# stop or rerun abandons the agent's stream there, and asyncio.run's shutdown_asyncgens then
# finalizes the abandoned generators in another task, so their ContextVar.reset fails
# harmlessly. opentelemetry.context would log each failure as "Failed to detach context" with a
# traceback, two per stopped turn, in the terminal running the app.
logging.getLogger("opentelemetry.context").setLevel(logging.CRITICAL)

THINKING = "Thinking"
# Markdown joins lines that no blank line separates, so a new message starts after a blank line.
PARAGRAPH_BREAK = "\n\n"
WAIT = "Wait for the answer to finish"
ASK_AGAIN = "Ask the question again in a moment."
AVATARS = {"user": USER_AVATAR, "assistant": ASSISTANT_AVATAR}
QUESTION_KEY = "pgv-question"
WAIT_KEY = "pgv-wait"
_BUSY = (
    "[data-test-script-state='running'], [data-test-script-state='rerunRequested'],"
    " [data-test-script-state='stopRequested']"
)
WAIT_INPUT_CSS = f"""<style>
[data-testid='stApp']:not({_BUSY}) .st-key-{WAIT_KEY},
[data-testid='stApp']:is({_BUSY}):has(.st-key-{WAIT_KEY}) .st-key-{QUESTION_KEY} {{
  display: none;
}}
</style>"""
CHAT_CSS = BREATHING_CSS + WAIT_INPUT_CSS
PENDING_KEY = "pgv-pending-question"
FAILED_KEY = "pgv-failed-turn"

StreamAnswer = Callable[[Any, str, Any, Any], Awaitable[tuple[str, list[dict]]]]


def region_or_error(st) -> str | None:
    """Return the AWS Region, or show ``bedrock.NO_REGION`` as an error and return None.

    The apps' counterpart of ``bedrock.region_or_exit``: each app calls it before it builds its
    agent, whose model needs the Region, so a missing Region shows as one line with its fix
    instead of a traceback, and before anything else is checked or started.
    """
    try:
        return region()
    except RuntimeError as error:
        st.error(str(error))
        return None


class ShowToolCalls(Protocol):
    """Draws tool calls as numbered steps inside the current Streamlit context."""

    def __call__(self, calls: list[dict], first: int = 1, live: bool = False) -> None:
        """Show ``calls`` numbered from ``first``; ``live`` opens them as a live turn does."""


@dataclass(frozen=True)
class ToolCallView:
    """How one lab reads and shows its tool calls.

    Attributes:
        show: Renders a list of call dicts (``name``, ``input``, ``result``, ``outcome`` and
            ``ms``) as steps numbered from ``first``.
        parse: Turns a ``toolResult`` block into the dict stored as the call's ``result``.
        describe: Turns that dict into the one-line ``outcome``.
        phrases: For each tool, what a running call is doing and the input that is its main
            argument, for the live label (see ``streamlit_ui.running_label``).
        several: The verb of the live label while several calls run at once.
        redact: Whether the answer hides the database's host, endpoint and ARNs, as streamed
            and as finished (see ``redaction``), for an agent whose prompt holds them.
    """

    show: ShowToolCalls
    parse: Callable[[dict], dict] = parse_result
    describe: Callable[[dict], str] = describe_result
    phrases: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    several: str = "Running"
    redact: bool = False

    def running(self, uses: list[dict]) -> str:
        """Return the live label for the calls running now, or ``Thinking`` when none is."""
        return running_label(uses, self.phrases, self.several) if uses else THINKING

    def streamed(self, text: str) -> str:
        """Return the answer so far as it is drawn while it streams."""
        return redacted_so_far(text) if self.redact else text

    def finished(self, text: str) -> str:
        """Return the finished answer as it is drawn and kept in the transcript."""
        return redacted(text) if self.redact else text


class LiveAnswer:
    """The answer area of the turn being answered.

    It shows a live label or the streaming text, each followed by the breathing dot, and at the
    end the finished text alone. The label or streaming text sits in a container keyed
    ``LIVE_KEY``, the only place ``BREATHING_CSS`` draws the dot. That container is created
    once per turn, so ``markdown`` and ``clear`` end the turn's live writes.
    """

    def __init__(self, st) -> None:
        self.final = st.empty()
        self.live_slot = st.empty()
        self.live = None
        self.final_text = ""
        self.streamed = ""

    def _show_final(self, text: str) -> None:
        if text != self.final_text:
            if text:
                self.final.markdown(text)
            else:
                self.final.empty()
            self.final_text = text

    def _show_live(self, text: str) -> None:
        if self.live is None:
            self.live = self.live_slot.container(key=LIVE_KEY).empty()
        self.live.markdown(text)

    def working(self, label: str) -> None:
        """Show the text streamed so far without the dot, then ``label`` with the dot."""
        self._show_final(self.streamed)
        self._show_live(label)

    def keep(self, text: str) -> None:
        """Note ``text`` as the answer so far without drawing it, for ``working`` to show."""
        self.streamed = text

    def stream(self, text: str) -> None:
        """Show the answer so far with the dot right after its last word."""
        self.streamed = text
        self._show_final("")
        self._show_live(text)

    def markdown(self, text: str) -> None:
        """Show the finished answer and remove the label and the dot."""
        self.live_slot.empty()
        self._show_final(text)

    def clear(self) -> None:
        """Remove everything, for a turn that failed."""
        self.live_slot.empty()
        self._show_final("")


_TURN_MESSAGES: ContextVar[list[dict] | None] = ContextVar("pgv_turn_messages", default=None)
"""The messages the agent added during the turn ``ask`` runs in this script thread."""


def _note_turn_message(event: MessageAddedEvent) -> None:
    """Keep a message the agent added as the running turn's, so a dropped turn knows its own."""
    added = _TURN_MESSAGES.get()
    if added is not None:
        added.append(event.message)


class ToolWatch(HookProvider):
    """Times an agent's tool calls through Strands' tool hooks.

    Strands 1.48 runs the tool calls of one model message concurrently and adds their results
    in one message once the slowest ends, so the time that message arrives would give every
    call the slowest call's duration. The hooks fire as each call starts and as it ends.

    A write to Streamlit is where a stop or a rerun reaches the turn: Streamlit raises it there,
    as a ``BaseException``. A hook's write is one; the ``Pacer``'s write is the other, and its
    task hands the exception to ``note_stop``. Strands runs the hooks inside each tool call's task,
    which lets such an exception end the task, drops the call's result and loses the stop. So
    ``_changed`` keeps the exception in ``stopped``, writes nothing more, and returns;
    ``stream_answer`` raises it once every tool use has its result.

    It also notes each message the agent adds, for the turn ``ask`` is running (see
    ``_TURN_MESSAGES``), and when the agent's stream ended (``streamed_at``, from
    ``time.perf_counter``): the reveal of the answer takes longer.
    """

    def __init__(self) -> None:
        self.started: dict[str, float] = {}
        self.ms: dict[str, int] = {}
        self.running: dict[str, dict] = {}
        self.on_change: Callable[[list[dict]], None] | None = None
        self.stopped: BaseException | None = None
        self.streamed_at: float | None = None

    def new_turn(self) -> None:
        """Forget what earlier turns left behind, such as a call a stopped turn never ended."""
        self.started.clear()
        self.ms.clear()
        self.running.clear()
        self.stopped = None
        self.streamed_at = None

    def note_stop(self, error: BaseException) -> None:
        """Keep the first stop or rerun a write raised, for ``stream_answer`` to raise."""
        if self.stopped is None:
            self.stopped = error

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        """Listen for each tool call's start and end, and for each message the agent adds."""
        registry.add_callback(BeforeToolCallEvent, self.tool_started)
        registry.add_callback(AfterToolCallEvent, self.tool_ended)
        # First, so a callback that fails after it, such as a session manager that cannot save
        # the message to Valkey, cannot hide the message from the turn that added it.
        registry.add_callback(MessageAddedEvent, _note_turn_message, order=HookOrder.SDK_FIRST)

    def tool_started(self, event: BeforeToolCallEvent) -> None:
        """Note when the call starts and pass on the calls now running."""
        use_id = event.tool_use["toolUseId"]
        self.started[use_id] = time.perf_counter()
        self.running[use_id] = event.tool_use
        self._changed()

    def tool_ended(self, event: AfterToolCallEvent) -> None:
        """Keep the call's duration in whole milliseconds and pass on the calls still running."""
        use_id = event.tool_use["toolUseId"]
        started = self.started.pop(use_id, None)
        if started is not None:
            self.ms[use_id] = round((time.perf_counter() - started) * 1000)
        self.running.pop(use_id, None)
        self._changed()

    def _changed(self) -> None:
        if self.on_change is None or self.stopped is not None:
            return
        try:
            self.on_change(list(self.running.values()))
        except asyncio.CancelledError:
            raise
        except BaseException as error:  # a stop or rerun from Streamlit: see the class docstring
            self.note_stop(error)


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


class _TurnCalls:
    """The tool calls of one turn: those awaiting their result, and those finished."""

    def __init__(self, watch: ToolWatch, calls_box, view: ToolCallView) -> None:
        self.watch = watch
        self.calls_box = calls_box
        self.view = view
        self.awaited: dict[str, dict] = {}
        self.finished: list[dict] = []

    def take(self, message: dict) -> None:
        """Note the tool uses in ``message`` and draw each call whose result it holds."""
        for use in tool_uses(message):
            self.awaited[use["toolUseId"]] = use
        for found in tool_results(message):
            use_id = found["toolUseId"]
            ms = self.watch.ms.pop(use_id, None)
            self.finished.append(_finished_call(self.awaited.pop(use_id), ms, found, self.view))
            if self.watch.stopped is None:
                with self.calls_box:
                    self.view.show(self.finished[-1:], first=len(self.finished), live=True)


def add_text(text: str, chunk: str, new_message: bool) -> str:
    """Return the answer ``text`` with the streamed ``chunk`` added.

    The model can write a few words, such as what it will check first, in the message that calls
    a tool, and the answer in a later message. The later message's text starts a new paragraph,
    so those words stay on a line of their own instead of running into the answer.

    Args:
        text: The answer so far.
        chunk: The next streamed piece of text.
        new_message: Whether ``chunk`` is the first text of a later model message.

    Returns:
        The answer with ``chunk`` added, after a blank line when it starts a later message.
    """
    if new_message and text:
        text = f"{text.rstrip()}{PARAGRAPH_BREAK}"
    return text + chunk


async def stream_answer(
    agent, question: str, calls_box, answer_box, view: ToolCallView
) -> tuple[str, list[dict]]:
    """Stream the agent's answer into ``answer_box`` and render each tool call as it finishes.

    The answer is revealed at a steady pace (see ``Pacer``), with the breathing dot after it.
    Text from a later model message starts a new paragraph (see ``add_text``). While tools run,
    the live label names them, from Strands' hooks as each call starts and ends, so calls that
    run at once are named together; when none runs and no new text has come, it reads Thinking.
    When a tool call starts after some text, the text so far shows in full beside the label, and
    the pacer draws nothing until new text arrives.

    A stop or rerun that reaches a hook or the pacer's write (see ``ToolWatch``) is raised here
    once no tool use awaits its result, so the agent's history stays one Bedrock accepts and the
    model is not asked again. Until then nothing more is drawn. When the agent's stream ends,
    this waits for the reveal to catch up (about 1.5 s at most) before it draws the finished
    text. ``ToolWatch.streamed_at`` holds the time the agent's stream ended.

    Args:
        agent: The Strands agent.
        question: The participant's question.
        calls_box: A Streamlit container that receives one rendered tool call at a time.
        answer_box: The turn's ``LiveAnswer``.
        view: How the lab reads, labels and shows a tool call, and whether the answer is redacted
            (see ``ToolCallView.redact``).

    Returns:
        The answer text as drawn and the list of tool calls. Each call's ``ms`` is its own run
        time, from Strands' hook before the call to the one after it, in whole milliseconds.
    """
    watch = tool_watch(agent)
    watch.new_turn()
    calls = _TurnCalls(watch, calls_box, view)
    text = ""
    new_message = False
    async with Pacer(answer_box.stream, watch.note_stop) as pacer:
        watch.on_change = lambda uses: _show_label(answer_box, pacer, view.running(uses))
        try:
            async for event in agent.stream_async(question):
                if "data" in event and watch.stopped is None:
                    text = add_text(text, event["data"], new_message)
                    new_message = False
                    pacer.arrive(view.streamed(text))
                new_message = new_message or "message" in event
                calls.take(event.get("message", {}))
                if watch.stopped is not None and not calls.awaited:
                    raise watch.stopped
        finally:
            watch.on_change = None
        watch.streamed_at = time.perf_counter()
        await pacer.finish()
    if watch.stopped is not None:
        raise watch.stopped
    text = view.finished(text)
    answer_box.markdown(text)
    return text, calls.finished


def _show_label(answer_box, pacer: Pacer, label: str) -> None:
    """Show the text that has arrived in full, without the dot, and ``label`` with the dot."""
    answer_box.keep(pacer.hold())
    answer_box.working(label)


def replay_transcript(st, transcript: list[dict], show_tool_calls: ShowToolCalls) -> None:
    """Draw every earlier turn: the tool calls of an answer, then its text.

    The latest answer's steps open as they were when its turn ended (``live``: its first step
    and any that failed), so the rerun that brings the chat input back changes nothing on
    screen. The steps of earlier answers are closed.
    """
    latest = len(transcript) - 1
    for index, turn in enumerate(transcript):
        with st.chat_message(turn["role"], avatar=AVATARS[turn["role"]]):
            latest_answer = index == latest and turn["role"] == "assistant"
            show_tool_calls(turn.get("calls", []), live=latest_answer)
            st.markdown(turn["content"])


def ask(
    st,
    agent,
    question: str,
    transcript: list[dict],
    stream: StreamAnswer,
    *,
    model_id: str,
    first_label: str | None = THINKING,
    redact: bool = False,
) -> None:
    """Show the question, stream the agent's answer and record both in the transcript.

    The breathing dot and ``first_label`` show as soon as the question does, and the turn ends
    with the answer text alone. A lab whose stream draws its own first label, such as Lab 5's
    cache check, passes None. When the answer fails (for example throttling after the retries),
    remove the dot and any partial answer, show the error (see ``failure_line``), drop the
    unanswered turn from the transcript and restore the agent's history, so the next question
    starts from a consistent conversation. A stop or rerun from Streamlit drops the turn the same
    way and draws nothing, since Streamlit refuses every write after a stop.

    ``model_id`` is the agent's model, which a refusal from Amazon Bedrock names. With
    ``redact``, for an agent whose prompt holds the cluster endpoint, the error is ``redacted``
    as the answer is (see ``ToolCallView.redact``).
    """
    tool_watch(agent)  # its hooks note the turn's messages, even a Lab 5 hit's, from the first
    asked = {"role": "user", "content": question}
    transcript.append(asked)
    added: list[dict] = []
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(question)
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        calls_box = st.container()
        answer = LiveAnswer(st)
        if first_label is not None:
            answer.working(first_label)
        turn = _TURN_MESSAGES.set(added)
        try:
            text, calls = asyncio.run(stream(agent, question, calls_box, answer))
        except Exception as error:  # any model or tool failure must leave the session usable
            _forget_turn(agent, added, asked, transcript)
            answer.clear()
            message = f"The answer failed: {failure_line(error, model_id)}"
            message = redacted(message) if redact else message
            st.error(message)
            st.session_state[FAILED_KEY] = {"question": question, "error": message}
            return
        except BaseException:  # Streamlit's stop or rerun ends the script run here
            _forget_turn(agent, added, asked, transcript)
            raise
        finally:
            _TURN_MESSAGES.reset(turn)
        answer.markdown(text)
    transcript.append({"role": "assistant", "content": text, "calls": calls})


def failure_line(error: Exception, model_id: str) -> str:
    """Return what to say about a failed answer, after "The answer failed: ".

    An Amazon Bedrock or AWS failure that ``bedrock_problem`` recognises gives its own message
    and fix, since asking again does not help with a refusal such as denied access. Any other
    error is its text as one sentence, then ``ASK_AGAIN``.
    """
    problem = bedrock_problem(error, model_id)
    if problem is not None:
        return problem
    text = str(error).strip().rstrip(".") or type(error).__name__
    return f"{text}. {ASK_AGAIN}"


def _forget_turn(agent, added: list[dict], asked: dict, transcript: list[dict]) -> None:
    """Drop an unfinished turn: its question, the messages the agent added for it, and results.

    All go by identity, not by position, so a turn that another script run answered in the
    meantime (sharing the transcript and, after Lab 2's toggle, the message list) stays. Such a
    run's agent answers this turn's open tool uses itself before asking the model (Strands
    does, so the history it sends is valid); those results go with the turn they answer.
    """
    own = {id(message) for message in added}
    uses = {use["toolUseId"] for message in added for use in tool_uses(message)}
    agent.messages[:] = [
        message
        for message in agent.messages
        if id(message) not in own and not _only_answers(message, uses)
    ]
    transcript[:] = [turn for turn in transcript if turn is not asked]


def _only_answers(message: dict, uses: set[str]) -> bool:
    """Return whether every block of ``message`` is a result for one of the tool ``uses``."""
    content = message.get("content", [])
    return bool(content) and all(
        block.get("toolResult", {}).get("toolUseId") in uses for block in content
    )


def take_question(st, placeholder: str, answer: Callable[[str], None]) -> None:
    """Draw the chat input and answer a submitted question, with the input off until it ends.

    A question sent while a turn runs would rerun the script and stop that turn, losing its
    answer. So submitting only keeps the question (the input's callback runs before the script
    does); the run that follows answers it, then reruns the script, which brings the input back
    with the new turn already in the transcript. A failed turn stays on the page until the next
    question.

    While the question is answered, a disabled input with ``WAIT`` as its placeholder stands in
    for the chat input, which stays on the page under ``WAIT_INPUT_CSS``. The CSS shows the
    disabled one only while the script runs, so after Stop, when no write can reach the page,
    the chat input is back at once. ``CHAT_CSS`` is drawn first on every run: drawn with the
    turn, it would land a frame after the inputs and the live label it styles.

    Args:
        st: The ``streamlit`` module.
        placeholder: The input's placeholder while no turn runs.
        answer: Answers one question: shows it, streams the answer and records the turn.
    """
    st.html(CHAT_CSS)
    question = st.session_state.pop(PENDING_KEY, None)
    if question is None:
        _show_failed_turn(st)
        _question_input(st, placeholder)
        return
    _question_input(st, placeholder)
    st.chat_input(WAIT, key=WAIT_KEY, disabled=True)
    answer(question)
    st.rerun()


def queue_question(session_state, question: str) -> None:
    """Keep ``question`` for the run that answers it, and forget a failed turn.

    A button passes it as ``on_click``, so a suggested question is asked as a typed one is.
    """
    session_state[PENDING_KEY] = question
    session_state.pop(FAILED_KEY, None)


def _question_input(st, placeholder: str) -> None:
    """Draw the chat input, which keeps a submitted question for the run that answers it."""
    st.chat_input(placeholder, key=QUESTION_KEY, on_submit=_keep_question, args=(st.session_state,))


def _keep_question(session_state) -> None:
    """Queue the submitted question."""
    queue_question(session_state, session_state[QUESTION_KEY])


def _show_failed_turn(st) -> None:
    """Draw the last turn that failed, its question and its error, as ``ask`` drew it."""
    failed = st.session_state.get(FAILED_KEY)
    if failed is None:
        return
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(failed["question"])
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        st.error(failed["error"])
