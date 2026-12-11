"""Streamlit chat for lab 5: a semantic cache in front of a travel agent with memory.

Run from the repository root, after `source ~/.workshop/pg-env.sh`, setting VALKEY_HOST and
loading the knowledge base:

    uv run streamlit run 05-valkey-cache-memory/app.py

Each question first goes to the semantic cache in Valkey. A similar earlier question is a hit and
its stored answer appears at once. Otherwise the agent answers, and its final text is stored.
Every turn lists the cache check with its outcome, similarity and latency. The agent keeps its
conversation in Valkey under the session ID shown in the sidebar.
"""

import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError
from strands.hooks import MessageAddedEvent
from strands.types.exceptions import EventLoopException, SessionException
from valkey.exceptions import ResponseError

from agent import build_agent
from cache import LookupResult, SemanticCache
from workshop_common import streamlit_chat
from workshop_common.pins import VALKEY_MAJOR_VERSION
from workshop_common.valkey_connection import (
    VALKEY_ERRORS,
    ValkeySettingError,
    endpoint,
    valkey_cause,
    valkey_client,
    valkey_problem,
    valkey_reason,
)

CACHE_CALL = "semantic_cache"
# The settings worked until the connection was lost, so the hint names what can change mid-turn.
LOST_CONNECTION_HINT = (
    "Check that the cache is available and that its security group allows TCP 6379 and 6380 "
    "from this host."
)

logger = logging.getLogger(__name__)


def lacks_vector_search(error: ResponseError) -> bool:
    """Return True when the server does not know the ``FT.*`` search commands."""
    text = str(error).lower()
    return "unknown command" in text and "ft." in text


def startup_error(error: Exception) -> str:
    """Return the message to show for an error that stops the app from starting."""
    if isinstance(error, ResponseError) and lacks_vector_search(error):
        return (
            f"This Valkey does not support vector search ({error}). Create the cache with "
            f"`--engine valkey --major-engine-version {VALKEY_MAJOR_VERSION}` (Lab 5, "
            "task 1): vector search needs Valkey 9.0 or later."
        )
    if isinstance(error, VALKEY_ERRORS):
        return valkey_problem(error)
    if isinstance(error, SessionException):
        return (
            f"The saved conversation cannot be loaded: {error}. Choose New conversation in the "
            "sidebar to start a new session."
        )
    if isinstance(error, (BotoCoreError, ClientError)):
        return (
            f"The agent could not start: {error}. Check your AWS credentials and that "
            "AWS_REGION is set to a Region where the Bedrock models are enabled."
        )
    return str(error)


def current_agent():
    """Return the session's agent, or show why it cannot start and return None."""
    agent = st.session_state.get("agent")
    if agent is not None:
        return agent
    session_id = st.session_state.setdefault("session_id", uuid.uuid4().hex)
    try:
        client = valkey_client()
        st.session_state["cache"] = SemanticCache(client)
        agent = build_agent(session_id, client=client)
    except ValkeySettingError as error:
        st.error(str(error))
        return None
    except (*VALKEY_ERRORS, SessionException, BotoCoreError, ClientError) as e:
        st.error(startup_error(e))
        return None
    st.session_state["agent"] = agent
    return agent


def new_conversation() -> None:
    """Forget the current conversation: new session ID, new agent, empty transcript."""
    st.session_state.pop("agent", None)
    st.session_state["session_id"] = uuid.uuid4().hex
    st.session_state["transcript"] = []


def sidebar() -> None:
    """Show the session ID the agent's memory is stored under and a button for a new one."""
    with st.sidebar:
        st.header("Agent memory")
        st.write(f"Session ID: `{st.session_state.get('session_id', '')}`")
        st.write("Messages are stored in Valkey under `session:<id>` for 24 hours.")
        if st.button("New conversation"):
            new_conversation()
            st.rerun()


def show_tool_calls(calls: list[dict], first: int = 1, live: bool = False) -> None:
    """Show each call as an expander: name, query, outcome, then the details."""
    for call in calls:
        query = call["input"].get("query", "")
        with st.expander(f"{call['name']}: {query} ({call['outcome']})"):
            st.json({"input": call["input"], "result": call["result"]})


def _milliseconds(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def check_cache(cache, question: str) -> tuple[LookupResult | None, dict]:
    """Look the question up and return the result (None on an error) and the call to show.

    The outcome gives the reason in plain words; the result keeps valkey-py's own text.
    """
    started = time.perf_counter()
    try:
        found = cache.lookup(question)
    except VALKEY_ERRORS as error:
        outcome = f"error: {valkey_reason(error)}; asked the agent instead"
        return None, _cache_call(question, {"error": str(error)}, outcome)
    milliseconds = _milliseconds(started)
    result = {"hit": found.hit, "similarity": found.similarity, "lookup_ms": milliseconds}
    if found.hit:
        result["matched_question"] = found.question
        outcome = f"hit, similarity {found.similarity:.2f}, {milliseconds} ms"
    elif found.similarity is None:
        outcome = f"miss, the cache holds no question yet, {milliseconds} ms"
    else:
        result["nearest_question"] = found.question
        outcome = (
            f"miss, nearest stored question at similarity {found.similarity:.2f} "
            f"(needs {cache.threshold:.2f}), {milliseconds} ms"
        )
    return found, _cache_call(question, result, outcome)


def _cache_call(question: str, result: dict, outcome: str) -> dict:
    return {"name": CACHE_CALL, "input": {"query": question}, "result": result, "outcome": outcome}


def store_answer(cache, question: str, text: str, calls: list[dict]) -> str:
    """Store the agent's final text unless a tool failed, and return what happened."""
    if any("error" in call["result"] for call in calls):
        return "not stored: a tool returned an error"
    try:
        cache.store(question, text)
    except VALKEY_ERRORS as error:
        return f"not stored: {valkey_reason(error)}"
    return "stored in the cache"


def memory_problem(error: Exception) -> str:
    """Return why the agent could not save a turn to its memory, from the Valkey error."""
    unsaved = "so the agent could not save this turn to its memory"
    if isinstance(error, ResponseError):
        return f"Valkey at {endpoint()} returned an error ({valkey_reason(error)}), {unsaved}"
    return (
        f"the app lost its connection to Valkey at {endpoint()} ({valkey_reason(error)}), "
        f"{unsaved}. {LOST_CONNECTION_HINT.rstrip('.')}"
    )


@contextmanager
def memory_errors() -> Iterator[None]:
    """Report a Valkey failure of the agent's memory as such, with the endpoint.

    The agent saves every message to Valkey as it is added, so a lost connection fails the turn.
    The Valkey error is logged with its traceback and chained to the error raised here. Other
    errors pass through unchanged.

    Raises:
        RuntimeError: Saying why the turn was not saved and what to check.
    """
    try:
        yield
    except (*VALKEY_ERRORS, EventLoopException) as error:
        cause = valkey_cause(error)
        if cause is None:
            raise
        problem = memory_problem(cause)
        logger.warning("The answer failed: %s", problem, exc_info=error)
        raise RuntimeError(problem) from error


async def remember_turn(agent, question: str, answer: str) -> None:
    """Add a cached turn to the agent's conversation and, through its hooks, to its memory."""
    for role, text in (("user", question), ("assistant", answer)):
        message = {"role": role, "content": [{"text": text}]}
        agent.messages.append(message)
        await agent.hooks.invoke_callbacks_async(MessageAddedEvent(agent=agent, message=message))


async def stream_answer(agent, question: str, calls_box, answer_box) -> tuple[str, list[dict]]:
    """Answer from the cache on a hit, else stream the agent's answer and store it."""
    cache = st.session_state["cache"]
    found, cache_call = check_cache(cache, question)
    with calls_box:
        show_tool_calls([cache_call])
    if found is not None and found.hit:
        answer_box.markdown(found.answer)
        with memory_errors():
            await remember_turn(agent, question, found.answer)
        return found.answer, [cache_call]
    started = time.perf_counter()
    with memory_errors():
        text, calls = await streamlit_chat.stream_answer(
            agent, question, calls_box, answer_box, streamlit_chat.ToolCallView(show_tool_calls)
        )
    stored = store_answer(cache, question, text, calls)
    timing = {
        "name": "agent",
        "input": {"query": question},
        "result": {"seconds": round(time.perf_counter() - started, 2)},
        "outcome": f"answered in {_milliseconds(started) / 1000:.1f} s, {stored}",
    }
    with calls_box:
        show_tool_calls([timing])
    return text, [cache_call, *calls, timing]


def ask(agent, question: str, transcript: list[dict]) -> None:
    """Show the question, answer it through the cache and record both in the transcript."""
    streamlit_chat.ask(st, agent, question, transcript, stream_answer)


def main() -> None:
    """Draw the page, replay the transcript and answer a new question."""
    st.set_page_config(page_title="Semantic cache and agent memory", page_icon=None)
    st.title("Semantic cache and agent memory with Valkey")
    agent = current_agent()
    sidebar()
    if agent is None:
        return
    transcript = st.session_state.setdefault("transcript", [])
    streamlit_chat.replay_transcript(st, transcript, show_tool_calls)
    question = st.chat_input("Ask a travel question")
    if question:
        ask(agent, question, transcript)


if __name__ == "__main__":
    main()
