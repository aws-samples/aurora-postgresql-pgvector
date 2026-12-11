"""Streamlit chat for lab 6: an orchestrator agent that asks three specialists.

Run from the repository root, after `source ~/.workshop/pg-env.sh` and, for the cache of lab 5,
setting VALKEY_HOST:

    uv run streamlit run 06-capstone-multi-agent/app.py

Every answer lists the specialists the orchestrator called. Each call opens to show the
specialist's own tool calls and sources and its answer. The last line of the trace is the
turn's time and token usage, from the orchestrator's metrics. The sidebar says whether the
conversation is kept in Valkey or only in this process.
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
)
from strands.types.exceptions import EventLoopException, SessionException

from workshop_common import streamlit_chat
from workshop_common.valkey_connection import VALKEY_ERRORS, valkey_cause, valkey_problem

TURN = "turn"
TITLE = "Lab 6: Capstone: Multi-Agent Assistant"
LABEL_CHARS = 70
SPECIALISTS = (
    ("ask_catalog", "products (Lab 1)"),
    ("ask_knowledge", "documents and the Knowledge Base (Lab 2)"),
    ("ask_analytics", "orders through the MCP server (Lab 4)"),
)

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
    """Forget the current conversation: new session ID, new agent, empty transcript."""
    st.session_state.pop("agent", None)
    st.session_state.pop("memory", None)
    st.session_state["session_id"] = uuid.uuid4().hex
    st.session_state["transcript"] = []


def sidebar() -> None:
    """Say which memory is in use, show the session and list the specialists."""
    with st.sidebar:
        st.header("Memory")
        memory = st.session_state.get("memory")
        if memory is not None:
            st.write(memory.description)
        st.write(f"Session ID: `{st.session_state.get('session_id', '')}`")
        if st.button("New conversation"):
            new_conversation()
            st.rerun()
        st.header("Specialists")
        for name, what in SPECIALISTS:
            st.write(f"`{name}`: {what}")
        st.caption("The orchestrator runs on Claude Sonnet 5.5 and the specialists on Haiku 5.5.")


def label_for(call: dict) -> str:
    """Return the expander title: the specialist, its question and the outcome."""
    question = " ".join(str(call["input"].get("question", "")).split())
    if len(question) > LABEL_CHARS:
        question = question[:LABEL_CHARS].rstrip() + "..."
    return f"{call['name']}: {question} ({call['outcome']})"


def show_specialist(call: dict) -> None:
    """Show one specialist call: its error and fix, or its tool calls, sources and answer."""
    result = call["result"]
    if "error" in result:
        st.error(f"{result['error']}\n\n{result.get('fix', '')}")
        return
    for inner in result.get("tool_calls", []):
        st.markdown(f"Tool `{inner['name']}` {json.dumps(inner['input'])}: {inner['outcome']}")
    for source in result.get("sources", []):
        st.markdown(f"Source: {source}")
    st.markdown(result.get("answer", ""))


def show_tool_calls(calls: list[dict], first: int = 1, live: bool = False) -> None:
    """Show each specialist call as an expander and the turn's metrics as a caption."""
    for call in calls:
        if call["name"] == TURN:
            st.caption(f"Orchestrator turn: {call['outcome']}")
            continue
        with st.expander(label_for(call)):
            show_specialist(call)


@contextmanager
def memory_errors() -> Iterator[None]:
    """Report a Valkey failure while the turn is saved as such, with the endpoint.

    Raises:
        RuntimeError: Saying that Valkey failed and what to check; the Valkey error is its cause.
    """
    try:
        yield
    except (*VALKEY_ERRORS, EventLoopException) as error:
        cause = valkey_cause(error)
        if cause is None:
            raise
        logger.warning("The answer failed: %s", cause, exc_info=error)
        raise RuntimeError(f"{valkey_problem(cause)} The turn was not saved.") from error


async def stream_answer(agent, question: str, calls_box, answer_box) -> tuple[str, list[dict]]:
    """Stream the orchestrator's answer, list its specialist calls and end with the turn's cost."""
    with memory_errors():
        text, calls = await streamlit_chat.stream_answer(
            agent,
            question,
            calls_box,
            answer_box,
            streamlit_chat.ToolCallView(show_tool_calls, describe=describe_specialist),
        )
    metrics = turn_metrics(agent.event_loop_metrics)
    turn = {"name": TURN, "input": {}, "result": asdict(metrics), "outcome": metrics.describe()}
    with calls_box:
        show_tool_calls([turn])
    return text, [*calls, turn]


def ask(agent, question: str, transcript: list[dict]) -> None:
    """Show the question, stream the answer and record both in the transcript."""
    streamlit_chat.ask(st, agent, question, transcript, stream_answer)


def main() -> None:
    """Draw the page, replay the transcript and answer a new question."""
    st.set_page_config(page_title=TITLE, page_icon=None)
    st.title(TITLE)
    agent = current_agent()
    sidebar()
    if agent is None:
        return
    transcript = st.session_state.setdefault("transcript", [])
    streamlit_chat.replay_transcript(st, transcript, show_tool_calls)
    question = st.chat_input("Ask about products, documents or orders")
    if question:
        ask(agent, question, transcript)


if __name__ == "__main__":
    main()
