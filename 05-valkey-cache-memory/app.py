"""Streamlit chat for lab 5: a semantic cache in front of a travel agent with memory.

Run from the repository root, after `source ~/.workshop/pg-env.sh`, setting VALKEY_HOST and
loading the knowledge base:

    uv run streamlit run 05-valkey-cache-memory/app.py

A question that stands on its own first goes to the semantic cache in Valkey, which every session
shares. Titan embeds it, and a similar earlier question is a hit: its stored answer appears at
once, without a call to Claude. Otherwise the agent answers, and its final text is stored. A
question that depends on the conversation or on the traveler skips the shared cache, and after a
question about the traveler so does every later turn of that conversation, lookup and store (see
``reuse.py``). With the trip check on, which is the default, a hit for another trip is not
reused; turning it off shows the lab's unsafe teaching example. Every turn starts with the cache
check as step 1, with its outcome, similarity and latency, and ends with the agent's time when the
agent answered. The agent keeps its conversation in Valkey under the session ID shown in the
sidebar.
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
from cache import DEFAULT_THRESHOLD, LookupResult, SemanticCache
from reuse import (
    OTHER_CITIES,
    SKIPPED_QUESTION,
    about_you,
    answer_problem,
    conversation_problem,
    reuse_problem,
    shared_cache_problem,
    trip,
)
from workshop_common import streamlit_chat, streamlit_ui
from workshop_common.bedrock import AwsFailure, aws_failure
from workshop_common.streamlit_ui import DISTANCE_HELP
from workshop_common.pins import CLAUDE_HAIKU, EMBEDDING_MODEL, VALKEY_MAJOR_VERSION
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
AGENT_CALL = "agent"
CHECKING_CACHE = "Checking the semantic cache"
RUNNING = {"search_travel_knowledge": ("Searching travel knowledge", "query")}
PAGE_TITLE = "Semantic cache and agent memory"
TITLE = "Semantic cache and agent memory with Valkey"
CAPTION = (
    "A semantic cache in Valkey answers similar questions without calling Claude, "
    "and the agent keeps its memory in Valkey."
)
CACHE_HELP = (
    "Titan embeds each question and Valkey finds the nearest stored one. Similarity "
    f"{DEFAULT_THRESHOLD:.2f} or more is a hit, which skips Claude. Every session shares these "
    "answers, so a question that depends on the conversation or on you skips the cache."
)
TRIP_CHECK_KEY = "trip_check"
# Set once a turn about the traveler has its answer; New conversation clears it.
PERSONAL_TURN_KEY = "personal_turn"
TRIP_CHECK_LABEL = "Check the trip before reusing directions"
TRIP_CHECK_HELP = (
    "When on, the app checks both the cities and the direction of travel. "
    "Off is the lab's unsafe teaching example: a hit reuses directions by similarity alone, "
    "even for the opposite trip."
)
SKIPPED_HELP = (
    "Every session shares the cache, so this question went straight to the agent, which has "
    "this conversation. The cache made no embedding for this question, and the answer is not "
    "stored."
)
MODEL_LINE = f"Model: {CLAUDE_HAIKU}. Embeddings: {EMBEDDING_MODEL}."
SIMILARITY_HELP = "Cosine similarity from Valkey vector search, higher is closer"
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
    if streamlit_chat.region_or_error(st) is None:
        return None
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
    """Forget the current conversation: new session ID, new agent, empty transcript.

    A turn that failed is forgotten too, so its question and error do not show in the new one,
    and so is the mark a turn about the traveler left, so the new conversation uses the cache.
    """
    st.session_state.pop("agent", None)
    st.session_state.pop(streamlit_chat.FAILED_KEY, None)
    st.session_state.pop(PERSONAL_TURN_KEY, None)
    st.session_state["session_id"] = uuid.uuid4().hex
    st.session_state["transcript"] = []


def sidebar() -> None:
    """Show the cache, the agent's tool, the memory's session ID and a New conversation button."""
    with st.sidebar:
        streamlit_ui.sidebar_brand(st)
        streamlit_ui.sidebar_section(st, "Semantic cache")
        streamlit_ui.caption(st, CACHE_HELP)
        st.toggle(TRIP_CHECK_LABEL, value=True, key=TRIP_CHECK_KEY)
        streamlit_ui.caption(st, TRIP_CHECK_HELP)
        streamlit_ui.sidebar_section(st, "Tools")
        streamlit_ui.tool_card(
            st,
            "search_travel_knowledge",
            "Travel sentences in Aurora PostgreSQL, ranked by pgvector cosine distance",
        )
        streamlit_ui.sidebar_section(st, "Agent memory")
        st.markdown(f"Session ID: `{st.session_state.get('session_id', '')}`")
        streamlit_ui.caption(st, "Messages are stored in Valkey under `session:<id>` for 24 hours.")
        if st.button("New conversation"):
            new_conversation()
            st.rerun()
        streamlit_ui.caption(st, MODEL_LINE)


def cache_color(result: dict) -> str:
    """Return the cache step's badge colour.

    Red for an error, yellow for a hit the trip check did not reuse, green for a hit, and gray
    for a miss or a question that skipped the cache.
    """
    if "error" in result:
        return "red"
    if "not_reused" in result:
        return "yellow"
    return "green" if result.get("hit") else "gray"


def step_label(number: int, call: dict) -> str:
    """Return the step's label: number, name, question or query, outcome and duration."""
    if call["name"] == CACHE_CALL:
        badge = streamlit_ui.badge(cache_color(call["result"]), call["outcome"])
    else:
        badge = streamlit_ui.outcome_badge(call["outcome"])
    argument = "" if call["name"] == AGENT_CALL else call["input"].get("query", "")
    return streamlit_ui.step_label(number, call, argument, [badge])


def described_trip(question: str) -> str:
    """Return the trip of ``question`` in words, for the cache step's details."""
    found = trip(question)
    return f"goes {found.text}" if found else "names no trip it can read"


def show_cache_details(call: dict) -> None:
    """Show why the lookup failed or was skipped, or the stored question and its similarity.

    For a hit the trip check did not reuse, also show the two trips it compared.
    """
    result = call["result"]
    if "error" in result:
        st.error(call["outcome"].removeprefix("error: "))
        return
    if "skipped" in result:
        st.markdown(streamlit_ui.escape(SKIPPED_HELP))
        return
    question = result.get("matched_question") or result.get("nearest_question")
    if result.get("not_reused") == OTHER_CITIES:
        st.markdown("The questions name different cities. The agent will answer this one.")
    elif "not_reused" in result:
        st.markdown(streamlit_ui.escape(
            "Similarity alone would reuse the stored answer. The stored question "
            f"{described_trip(question)}, and this one {described_trip(call['input']['query'])}."
        ))
    if question:
        st.dataframe(
            [{"Stored question": question, "Similarity": result["similarity"]}],
            hide_index=True,
            column_config={
                "Similarity": streamlit_ui.fraction_column(
                    st, "Similarity", SIMILARITY_HELP, "%.2f"
                )
            },
        )


def show_search_details(call: dict) -> None:
    """Show the travel sentences a search found, or its error and fix."""
    result = call["result"]
    if "error" in result:
        streamlit_ui.show_error(st, result)
        return
    rows = [
        {"Category": hit["category"], "Sentence": hit["content"], "Distance": hit["distance"]}
        for hit in result.get("results", [])
    ]
    if rows:
        config = {"Distance": streamlit_ui.fraction_column(st, "Distance", DISTANCE_HELP)}
        st.dataframe(rows, hide_index=True, column_config=config)


def show_details(call: dict) -> None:
    """Show a step's table, error or outcome, then the raw input and result."""
    if call["name"] == CACHE_CALL:
        show_cache_details(call)
    elif call["name"] == AGENT_CALL:
        st.markdown(streamlit_ui.escape(call["outcome"]))
    else:
        show_search_details(call)
    streamlit_ui.show_raw(st, call)


show_tool_calls = streamlit_ui.tool_steps(lambda: st, step_label, show_details)


class TurnSteps:
    """The steps of the turn being answered: the cache check, the agent's calls, its timing.

    Each step's number is its place in ``calls``, the list the transcript keeps, so the live
    numbers are the ones a replay of the turn shows.
    """

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def show(self, calls: list[dict], first: int = 1, live: bool = False) -> None:
        """Show each call as the turn's next step; ``first`` is unused, the place decides."""
        for call in calls:
            self.calls.append(call)
            show_tool_calls([call], first=len(self.calls), live=live)


def _milliseconds(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def trip_check_on() -> bool:
    """Return True unless the sidebar's trip check is turned off."""
    return bool(st.session_state.get(TRIP_CHECK_KEY, True))


def turn_problem(agent, question: str) -> str | None:
    """Return why this turn must stay out of the shared cache, lookup and store, or None.

    It reads the question, the traveler's questions the agent still holds and whether an earlier
    turn of this conversation was about the traveler (``PERSONAL_TURN_KEY``), which still counts
    after the agent's 20-message window drops that turn.
    """
    personal_before = bool(st.session_state.get(PERSONAL_TURN_KEY, False))
    return conversation_problem(question, traveler_questions(agent.messages), personal_before)


def shared_answer(
    cache, question: str, answer_box, kept_out: str | None
) -> tuple[str | None, dict]:
    """Return the shared answer to reuse, None for none, and the cache step to show.

    ``kept_out`` is why this turn stays out of the shared cache (``turn_problem``): then there is
    no lookup, so the cache makes no embedding, and the live label goes straight to Thinking. The
    step names the question's own reason, or the earlier turn.
    """
    if kept_out:
        reason = shared_cache_problem(question) if kept_out == SKIPPED_QUESTION else kept_out
        return None, _cache_call(question, {"skipped": reason}, f"skipped, {reason}")
    answer_box.working(CHECKING_CACHE)
    return check_cache(cache, question, trip_check=trip_check_on())


def check_cache(cache, question: str, *, trip_check: bool = True) -> tuple[str | None, dict]:
    """Look the question up and return the answer to reuse (None for none) and the call to show.

    The outcome gives the reason in plain words; the result keeps valkey-py's own text.

    Args:
        cache: The ``SemanticCache``.
        question: The traveler's question.
        trip_check: Reuse a hit only when it asks about the same trip (``reuse_problem``).

    Raises:
        AwsFailure: If Amazon Bedrock refused to embed the question. The message names the
            embedding model, not the agent's, so the failed turn says which call to fix.
    """
    started = time.perf_counter()
    try:
        found = cache.lookup(question)
    except VALKEY_ERRORS as error:
        outcome = f"error: {valkey_reason(error)}; asked the agent instead"
        return None, _cache_call(question, {"error": str(error)}, outcome)
    except (BotoCoreError, ClientError) as error:
        raise AwsFailure(aws_failure(error, EMBEDDING_MODEL)) from error
    milliseconds = _milliseconds(started)
    result = {"hit": found.hit, "similarity": found.similarity, "lookup_ms": milliseconds}
    if found.hit:
        result["matched_question"] = found.question
        return _hit(found, question, result, trip_check)
    if found.similarity is None:
        outcome = f"miss, the cache holds no question yet, {milliseconds} ms"
    else:
        result["nearest_question"] = found.question
        outcome = (
            f"miss, nearest stored question at similarity {found.similarity:.2f} "
            f"(needs {cache.threshold:.2f}), {milliseconds} ms"
        )
    return None, _cache_call(question, result, outcome)


def _hit(
    found: LookupResult, question: str, result: dict, trip_check: bool
) -> tuple[str | None, dict]:
    """Return the hit's answer, or None when the trip check refuses it, and the call to show."""
    similarity, milliseconds = f"{found.similarity:.2f}", result["lookup_ms"]
    if not trip_check:
        outcome = f"hit, similarity {similarity}, trip not checked, {milliseconds} ms"
        return found.answer, _cache_call(question, result, outcome)
    problem = reuse_problem(question, found.question)
    if problem is None:
        outcome = f"hit, similarity {similarity}, {milliseconds} ms"
        return found.answer, _cache_call(question, result, outcome)
    result["not_reused"] = problem
    outcome = f"not reused, similarity {similarity} but {problem}, {milliseconds} ms"
    return None, _cache_call(question, result, outcome)


def _cache_call(question: str, result: dict, outcome: str) -> dict:
    return {"name": CACHE_CALL, "input": {"query": question}, "result": result, "outcome": outcome}


def store_answer(
    cache, question: str, text: str, calls: list[dict], *, withheld: str | None = None
) -> str:
    """Store the agent's final text unless it must stay private or a tool failed.

    ``withheld`` is why the answer must stay out of the shared cache (``turn_problem`` or
    ``answer_problem``). A
    failed store leaves the answer shown. Storing embeds the question again, so an Amazon
    Bedrock failure is named by its error code; the next lookup shows a lasting one with its fix.

    Returns:
        What happened, for the agent step's outcome.
    """
    if withheld:
        return f"not stored: {withheld}"
    if any("error" in call["result"] for call in calls):
        return "not stored: a tool returned an error"
    try:
        cache.store(question, text)
    except VALKEY_ERRORS as error:
        return f"not stored: {valkey_reason(error)}"
    except ClientError as error:
        return _not_embedded(error.response["Error"].get("Code", "ClientError"))
    except BotoCoreError as error:
        return _not_embedded(type(error).__name__)
    return "stored in the cache"


def _not_embedded(code: str) -> str:
    return f"not stored: Amazon Bedrock could not embed the question ({code})"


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
    The terminal logs the line the page shows, without a traceback, and the Valkey error is
    chained to the error raised here. Other errors pass through unchanged.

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
        logger.warning("The answer failed: %s", problem)
        raise RuntimeError(problem) from error


def traveler_questions(messages: list[dict]) -> list[str]:
    """Return what the traveler typed in the conversation's turns, leaving out tool results."""
    return [
        block["text"]
        for message in messages
        if message["role"] == "user"
        for block in message["content"]
        if "text" in block
    ]


async def remember_turn(agent, question: str, answer: str) -> None:
    """Add a cached turn to the agent's conversation and, through its hooks, to its memory."""
    for role, text in (("user", question), ("assistant", answer)):
        message = {"role": role, "content": [{"text": text}]}
        agent.messages.append(message)
        await agent.hooks.invoke_callbacks_async(MessageAddedEvent(agent=agent, message=message))


async def stream_answer(agent, question: str, calls_box, answer_box) -> tuple[str, list[dict]]:
    """Answer from the shared cache on a hit it may reuse, else stream the agent's answer.

    A hit shows the stored answer at once, with no streaming and no pacing: that the answer
    appears at once is this lab's lesson. The "answered in" figure of a miss is the agent's time,
    up to the end of its stream, not the time the answer takes to type out. The live label names
    the cache check only while it runs, then reads Thinking until the agent's first word or tool
    call. A turn that skips the shared cache
    (``turn_problem``) is neither looked up nor stored. A turn about the traveler (``about_you``)
    also marks the conversation once its answer is back, so every later turn skips the cache too;
    a turn that only points back or names no known city does not. A failed turn, which the chat
    takes back, never marks it, and a new conversation clears the mark.
    """
    cache = st.session_state["cache"]
    steps = TurnSteps()
    earlier = traveler_questions(agent.messages)
    kept_out = turn_problem(agent, question)
    answer, cache_call = shared_answer(cache, question, answer_box, kept_out)
    with calls_box:
        steps.show([cache_call], live=True)
    if answer is not None:
        answer_box.markdown(answer)
        with memory_errors():
            await remember_turn(agent, question, answer)
        return answer, steps.calls
    answer_box.working(streamlit_chat.THINKING)
    started = time.perf_counter()
    with memory_errors():
        text, calls = await streamlit_chat.stream_answer(
            agent,
            question,
            calls_box,
            answer_box,
            streamlit_chat.ToolCallView(steps.show, phrases=RUNNING),
        )
    # The agent's time ends with its stream: revealing the answer (see Pacer) takes longer.
    agent_seconds = streamlit_chat.tool_watch(agent).streamed_at - started
    withheld = kept_out or answer_problem(text, earlier)
    stored = store_answer(cache, question, text, calls, withheld=withheld)
    timing = {
        "name": AGENT_CALL,
        "input": {"query": question},
        "result": {"seconds": round(agent_seconds, 2)},
        "outcome": f"answered in {agent_seconds:.1f} s, {stored}",
    }
    with calls_box:
        steps.show([timing], live=True)
    if about_you(question):
        st.session_state[PERSONAL_TURN_KEY] = True
    return text, steps.calls


def ask(agent, question: str, transcript: list[dict]) -> None:
    """Show the question, answer it through the cache and record both in the transcript.

    The turn opens on the cache check's label, which ``stream_answer`` draws, not on Thinking.
    """
    streamlit_chat.ask(
        st, agent, question, transcript, stream_answer, model_id=CLAUDE_HAIKU, first_label=None
    )


def main() -> None:
    """Draw the page, replay the transcript and answer a new question."""
    st.set_page_config(page_title=PAGE_TITLE, layout="centered")
    streamlit_ui.page_header(st, 5, TITLE, CAPTION)
    agent = current_agent()
    sidebar()
    if agent is None:
        return
    transcript = st.session_state.setdefault("transcript", [])
    streamlit_chat.replay_transcript(st, transcript, show_tool_calls)
    streamlit_chat.take_question(
        st, "Ask a travel question", lambda question: ask(agent, question, transcript)
    )


if __name__ == "__main__":
    main()
