"""Streamlit chat for lab 6: an orchestrator agent that asks three specialists.

Run from the repository root, after `source ~/.workshop/pg-env.sh` and, for the cache of lab 5,
setting VALKEY_HOST:

    uv run streamlit run 06-capstone-multi-agent/app.py

Every answer lists the specialists the orchestrator called as numbered steps. Each step opens to
show the specialist's own tool calls, the results its answer cites, the other results its tools
found, and its answer. The last line of the trace is the turn's time and token usage, from the
orchestrator's metrics. The sidebar says whether the conversation is kept in Valkey or only in
this process.
"""

import json
import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict

import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError
from orchestrator import (
    CHECKING_VALKEY,
    build_orchestrator,
    describe_specialist,
    open_memory,
    turn_metrics,
    uncited,
)
from strands.types.exceptions import EventLoopException, SessionException

from workshop_common import streamlit_chat, streamlit_ui
from workshop_common.pins import CLAUDE_HAIKU, CLAUDE_SONNET
from workshop_common.valkey_connection import VALKEY_ERRORS, valkey_cause, valkey_problem

TURN = "turn"
TITLE = "Capstone: Multi-Agent Assistant"
CAPTION = (
    "An orchestrator agent asks specialist agents about products, documents and orders, "
    "then answers from what they return."
)
MODEL_LINE = f"Orchestrator: {CLAUDE_SONNET}. Specialists: {CLAUDE_HAIKU}."
ARGUMENT_KEYS = ("query", "sql", "table_name")
SPECIALISTS = (
    ("ask_catalog", "products (Lab 1)"),
    ("ask_knowledge", "documents and the Knowledge Base (Lab 2)"),
    ("ask_analytics", "orders through the MCP server (Lab 4)"),
)
RUNNING = {name: (f"Asking {name}", "question") for name, _ in SPECIALISTS}
CITED = "Cited in the answer"
UNCITED = "Retrieved, not cited"

logger = logging.getLogger(__name__)


def startup_error(error: Exception) -> str:
    """Return the message to show for an error that stops the orchestrator from starting."""
    cause = valkey_cause(error)
    if cause is not None:
        return valkey_problem(cause)
    if isinstance(error, SessionException):
        return (
            f"The saved conversation cannot be loaded: {error}. Choose New conversation in the "
            "sidebar to start a new session."
        )
    if isinstance(error, (BotoCoreError, ClientError)):
        return (
            f"The orchestrator could not start: {error}. Check your AWS credentials and that "
            "AWS_REGION is set to a Region where the Bedrock models are enabled."
        )
    return str(error)


def current_agent():
    """Return the session's orchestrator, or show why it cannot start and return None."""
    agent = st.session_state.get("agent")
    if agent is not None:
        return agent
    session_id = st.session_state.setdefault("session_id", uuid.uuid4().hex)
    if streamlit_chat.region_or_error(st) is None:
        return None
    try:
        with st.spinner(CHECKING_VALKEY):
            memory = open_memory(session_id)
        agent = build_orchestrator(session_id, memory=memory)
    except (*VALKEY_ERRORS, SessionException, BotoCoreError, ClientError) as error:
        st.error(startup_error(error))
        return None
    st.session_state["agent"] = agent
    st.session_state["memory"] = memory
    return agent


def new_conversation() -> None:
    """Forget the current conversation: new session ID, new agent, empty transcript.

    A turn that failed is forgotten too, so its question and error do not show in the new one.
    """
    st.session_state.pop("agent", None)
    st.session_state.pop("memory", None)
    st.session_state.pop(streamlit_chat.FAILED_KEY, None)
    st.session_state["session_id"] = uuid.uuid4().hex
    st.session_state["transcript"] = []


def sidebar() -> None:
    """List the specialists, say which memory is in use and show the session."""
    with st.sidebar:
        streamlit_ui.sidebar_brand(st)
        streamlit_ui.sidebar_section(st, "Specialists")
        for name, what in SPECIALISTS:
            streamlit_ui.tool_card(st, name, what[0].upper() + what[1:])
        streamlit_ui.sidebar_section(st, "Memory")
        memory = st.session_state.get("memory")
        if memory is not None:
            st.markdown(memory.description)
        st.markdown(f"Session ID: `{st.session_state.get('session_id', '')}`")
        if st.button("New conversation"):
            new_conversation()
            st.rerun()
        streamlit_ui.caption(st, MODEL_LINE)


step_label = streamlit_ui.outcome_step_label("question")


def inner_call_line(inner: dict) -> str:
    """Return one of the specialist's own tool calls as a line: tool, main argument, outcome."""
    arguments = inner["input"]
    argument = streamlit_ui.main_argument(arguments, ARGUMENT_KEYS)
    shown = streamlit_ui.shorten(argument or json.dumps(arguments))
    return (
        f"`{inner['name']}` :gray[{streamlit_ui.escape(shown)}] "
        f"{streamlit_ui.outcome_badge(inner['outcome'])}"
    )


def show_labels(title: str, labels: list[str]) -> None:
    """Show a gray title over a list of result labels, or nothing when there are none."""
    if labels:
        streamlit_ui.caption(st, title)
        st.markdown("\n".join(f"- {streamlit_ui.escape(label)}" for label in labels))


def show_specialist(call: dict) -> None:
    """Show one specialist call: its error and fix, or its tool calls, citations and answer.

    The error is a start error or a missing prerequisite, which keeps its ARNs, as
    ``ask_analytics`` and ``answer_with`` return it.
    """
    result = call["result"]
    if "error" in result:
        streamlit_ui.show_error(st, result, keep_arns=True)
    else:
        for inner in result.get("tool_calls", []):
            st.markdown(inner_call_line(inner))
        show_labels(CITED, result.get("cited", []))
        show_labels(UNCITED, uncited(result))
        st.markdown(result.get("answer", ""))
    streamlit_ui.show_raw(st, call)


def show_tool_calls(calls: list[dict], first: int = 1, live: bool = False) -> None:
    """Show each specialist call as a numbered step and the turn's metrics in a gray line."""
    steps = [call for call in calls if call["name"] != TURN]
    streamlit_ui.show_steps(st, steps, step_label, show_specialist, first=first, live=live)
    for call in calls:
        if call["name"] == TURN:
            streamlit_ui.caption(st, f"Orchestrator turn: {call['outcome']}")


@contextmanager
def memory_errors() -> Iterator[None]:
    """Report a Valkey failure while the turn is saved as such, with the endpoint.

    The terminal logs the line the page shows, without a traceback.

    Raises:
        RuntimeError: Saying that Valkey failed and what to check; the Valkey error is its cause.
    """
    try:
        yield
    except (*VALKEY_ERRORS, EventLoopException) as error:
        cause = valkey_cause(error)
        if cause is None:
            raise
        problem = f"{valkey_problem(cause)} The turn was not saved."
        logger.warning("The answer failed: %s", problem)
        raise RuntimeError(problem) from error


async def stream_answer(agent, question: str, calls_box, answer_box) -> tuple[str, list[dict]]:
    """Stream the orchestrator's answer, list its specialist calls and end with the turn's cost."""
    with memory_errors():
        text, calls = await streamlit_chat.stream_answer(
            agent,
            question,
            calls_box,
            answer_box,
            streamlit_chat.ToolCallView(
                show_tool_calls, describe=describe_specialist, phrases=RUNNING, several="Asking"
            ),
        )
    metrics = turn_metrics(agent.event_loop_metrics)
    turn = {"name": TURN, "input": {}, "result": asdict(metrics), "outcome": metrics.describe()}
    with calls_box:
        show_tool_calls([turn])
    return text, [*calls, turn]


def ask(agent, question: str, transcript: list[dict]) -> None:
    """Show the question, stream the answer and record both in the transcript."""
    streamlit_chat.ask(st, agent, question, transcript, stream_answer, model_id=CLAUDE_SONNET)


def main() -> None:
    """Draw the page, replay the transcript and answer a new question."""
    st.set_page_config(page_title=TITLE, layout="centered")
    streamlit_ui.page_header(st, 6, TITLE, CAPTION)
    agent = current_agent()
    sidebar()
    if agent is None:
        return
    transcript = st.session_state.setdefault("transcript", [])
    streamlit_chat.replay_transcript(st, transcript, show_tool_calls)
    streamlit_chat.take_question(
        st,
        "Ask about products, documents or orders",
        lambda question: ask(agent, question, transcript),
    )


if __name__ == "__main__":
    main()
