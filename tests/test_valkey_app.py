"""Tests for lab 5's Streamlit app: the cache in front of the agent, with Streamlit doubled."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import NoCredentialsError
from strands.models import Model
from strands.types.exceptions import SessionException
from valkey.exceptions import ConnectionError as ValkeyConnectionError
from valkey.exceptions import ResponseError, ValkeyClusterException

LAB = "05-valkey-cache-memory"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB
QUESTION = "How do I get from the airport to Sydney city?"


class Box:
    """A Streamlit container or placeholder that records what it shows."""

    def __init__(self):
        self.markdowns = []

    def markdown(self, text):
        self.markdowns.append(text)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeCache:
    threshold = 0.9

    def __init__(self, result, lookup_error=None, store_error=None):
        self.result, self.lookup_error, self.store_error = result, lookup_error, store_error
        self.stored = []

    def lookup(self, question):
        if self.lookup_error:
            raise self.lookup_error
        return self.result

    def store(self, question, answer):
        if self.store_error:
            raise self.store_error
        self.stored.append((question, answer))
        return "cache:x"


class FakeAgent:
    """Streams one tool call and an answer, like the real agent."""

    def __init__(self, result_text='{"results": [1]}'):
        self.result_text = result_text
        self.questions = []
        self.messages = []
        self.hooks = SimpleNamespace(invoke_callbacks_async=self.ignore_event)

    async def ignore_event(self, event):
        return None

    async def stream_async(self, question):
        self.questions.append(question)
        yield {"data": "Take the train."}
        use = {"toolUseId": "1", "name": "search_travel_knowledge", "input": {"query": "airport"}}
        yield {"message": {"content": [{"toolUse": use}]}}
        done = {"toolUseId": "1", "content": [{"text": self.result_text}]}
        yield {"message": {"content": [{"toolResult": done}]}}


@pytest.fixture
def lab(load_lab_module, monkeypatch):
    """Load lab 5's ``cache``, ``agent`` and ``app`` with a recording Streamlit double."""
    monkeypatch.syspath_prepend(str(LAB_DIR))
    for name in ("agent", "memory", "cache"):
        sys.modules.pop(name, None)
    try:
        cache = load_lab_module(LAB, "cache")
        sys.modules["cache"] = cache
        app = load_lab_module(LAB, "app")
        fake = MagicMock()
        fake.session_state = {}
        monkeypatch.setattr(app, "st", fake)
        result = cache.LookupResult
        yield SimpleNamespace(
            app=app,
            cache=cache,
            hit=result(True, 0.97, "Airport to Sydney?", "Take the airport train."),
            far_miss=result(False, 0.85, "Is Sydney airport busy?", None),
            empty_miss=result(False, None, None, None),
        )
    finally:
        for name in ("agent", "memory", "cache"):
            sys.modules.pop(name, None)


def run(lab, cache, agent=None):
    lab.app.st.session_state["cache"] = cache
    agent = agent or FakeAgent()
    answer_box, calls_box = Box(), Box()
    text, calls = asyncio.run(lab.app.stream_answer(agent, QUESTION, calls_box, answer_box))
    return SimpleNamespace(text=text, calls=calls, agent=agent, box=answer_box)


def test_a_hit_answers_from_the_cache_without_calling_the_agent(lab):
    outcome = run(lab, FakeCache(lab.hit))

    assert outcome.text == "Take the airport train."
    assert outcome.agent.questions == []
    assert outcome.box.markdowns[-1] == "Take the airport train."
    assert [call["name"] for call in outcome.calls] == ["semantic_cache"]
    label = outcome.calls[0]["outcome"]
    assert label.startswith("hit, similarity 0.97, ") and label.endswith(" ms")
    assert outcome.calls[0]["result"]["matched_question"] == "Airport to Sydney?"


def test_a_miss_runs_the_agent_and_stores_its_final_text(lab):
    cache = FakeCache(lab.far_miss)

    outcome = run(lab, cache)

    assert outcome.text == "Take the train."
    assert cache.stored == [(QUESTION, "Take the train.")]
    assert [call["name"] for call in outcome.calls] == [
        "semantic_cache", "search_travel_knowledge", "agent"]
    assert outcome.calls[2]["outcome"].startswith("answered in ")


def test_a_miss_shows_the_nearest_similarity_and_the_threshold(lab):
    outcome = run(lab, FakeCache(lab.far_miss))

    label = outcome.calls[0]["outcome"]
    assert label.startswith("miss, nearest stored question at similarity 0.85 (needs 0.90), ")
    assert label.endswith(" ms")
    assert outcome.calls[0]["result"]["similarity"] == 0.85
    assert outcome.calls[0]["result"]["hit"] is False
    assert outcome.calls[0]["result"]["lookup_ms"] >= 0


def test_a_miss_on_an_empty_cache_says_there_is_nothing_to_compare(lab):
    outcome = run(lab, FakeCache(lab.empty_miss))

    assert outcome.calls[0]["outcome"].startswith("miss, the cache holds no question yet, ")
    assert outcome.calls[0]["result"]["similarity"] is None


class StubModel(Model):
    """A model that must not be called: the cache answers in these tests."""

    def update_config(self, **model_config):
        return None

    def get_config(self):
        return {}

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        raise AssertionError("the model was called")
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        raise AssertionError("the model was called")
        yield


def test_a_hit_is_written_to_the_agents_memory_so_a_follow_up_sees_it(
    lab, monkeypatch, cluster_like_client
):
    monkeypatch.setattr(sys.modules["agent"], "agent_model", lambda model_id: StubModel())
    server = cluster_like_client
    agent = lab.app.build_agent("s1", client=server)

    run(lab, FakeCache(lab.hit), agent)

    turn = [
        {"role": "user", "content": [{"text": QUESTION}]},
        {"role": "assistant", "content": [{"text": "Take the airport train."}]},
    ]
    restored = lab.app.build_agent("s1", client=server)
    for messages in (agent.messages, restored.messages):
        assert [{"role": m["role"], "content": m["content"]} for m in messages] == turn


def test_an_answer_built_on_a_tool_error_is_not_stored(lab):
    cache = FakeCache(lab.far_miss)

    outcome = run(lab, cache, FakeAgent('{"error": "no table", "fix": "load it"}'))

    assert outcome.text == "Take the train."
    assert cache.stored == []
    assert "not stored" in outcome.calls[-1]["outcome"]


LOST_CONNECTION = [ValkeyConnectionError("refused"), ValkeyClusterException("no reachable node")]


@pytest.mark.parametrize("error", LOST_CONNECTION, ids=lambda error: type(error).__name__)
def test_a_cache_failure_falls_back_to_the_agent_and_says_so(lab, error):
    cache = FakeCache(lab.far_miss, lookup_error=error)

    outcome = run(lab, cache)

    assert outcome.text == "Take the train."
    assert outcome.calls[0]["outcome"] == f"error: {error}; asked the agent instead"


@pytest.mark.parametrize("error", LOST_CONNECTION, ids=lambda error: type(error).__name__)
def test_a_failed_store_is_reported_and_the_answer_still_shows(lab, error):
    cache = FakeCache(lab.far_miss, store_error=error)

    outcome = run(lab, cache)

    assert outcome.text == "Take the train."
    assert outcome.calls[-1]["outcome"].endswith(f"not stored: {error}")


def test_a_memory_failure_during_a_turn_shows_an_error_instead_of_a_traceback(lab):
    agent = FakeAgent()
    agent.hooks = SimpleNamespace(invoke_callbacks_async=refuse_memory_write)
    lab.app.st.session_state["cache"] = FakeCache(lab.hit)
    transcript = []

    lab.app.ask(agent, QUESTION, transcript)

    shown = lab.app.st.error.call_args.args[0]
    assert "no reachable node" in shown and "Ask the question again" in shown
    assert transcript == [] and agent.messages == []


async def refuse_memory_write(event):
    raise ValkeyClusterException("no reachable node")


def test_a_missing_valkey_host_is_shown_with_its_fix_and_builds_no_agent(lab, monkeypatch):
    monkeypatch.delenv("VALKEY_HOST", raising=False)

    assert lab.app.current_agent() is None

    message = lab.app.st.error.call_args.args[0]
    assert "VALKEY_HOST is not set" in message
    assert "agent" not in lab.app.st.session_state


def fail_startup(lab, monkeypatch, error, *, where="SemanticCache"):
    """Make the cache (or the agent) raise ``error`` at startup and return the shown message."""
    def refuse(*args, **kwargs):
        raise error

    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    monkeypatch.setenv("VALKEY_PORT", "6379")
    monkeypatch.setattr(lab.app, "valkey_client", lambda: object())
    monkeypatch.setattr(lab.app, "SemanticCache", lambda client: "cache")
    monkeypatch.setattr(lab.app, where, refuse)

    assert lab.app.current_agent() is None
    assert "agent" not in lab.app.st.session_state
    return lab.app.st.error.call_args.args[0]


@pytest.mark.parametrize("where", ["SemanticCache", "build_agent"])
def test_a_valkey_without_search_is_shown_with_its_fix(lab, monkeypatch, where):
    error = ResponseError("ERR unknown command 'FT.INFO', with args beginning with: 'x'")

    message = fail_startup(lab, monkeypatch, error, where=where)

    assert "vector search" in message and "--major-engine-version 9" in message


@pytest.mark.parametrize("text", [
    "MOVED 3999 10.0.1.5:6379",
    "CROSSSLOT Keys in request don't hash to the same slot",
    "WRONGTYPE Operation against a key holding the wrong kind of value",
    "READONLY You can't write against a read only replica.",
    "ERR Index with name 'semantic_cache' not found",
])
def test_any_other_server_error_is_shown_as_it_is_with_the_endpoint(lab, monkeypatch, text):
    message = fail_startup(lab, monkeypatch, ResponseError(text))

    assert text in message and "cache.example:6379" in message
    assert "VALKEY_HOST" in message and "TLS" in message
    assert "vector search" not in message and "--major-engine-version" not in message


@pytest.mark.parametrize("error", [
    ValkeyConnectionError("refused"),
    ValkeyClusterException("Valkey Cluster cannot be connected."),
])
def test_an_unreachable_valkey_is_shown_with_the_endpoint_and_a_hint(lab, monkeypatch, error):
    message = fail_startup(lab, monkeypatch, error)

    assert str(error) in message and "cache.example:6379" in message and "TLS" in message


def test_a_session_error_is_shown_with_the_fix_not_a_traceback(lab, monkeypatch):
    error = SessionException("Message 2 of agent travel-agent in session s1 is missing")

    message = fail_startup(lab, monkeypatch, error, where="build_agent")

    assert str(error) in message and "New conversation" in message


def test_an_aws_error_is_shown_with_the_fix_not_a_traceback(lab, monkeypatch):
    message = fail_startup(lab, monkeypatch, NoCredentialsError(), where="build_agent")

    assert "Unable to locate credentials" in message and "AWS_REGION" in message


def test_the_agent_and_cache_are_built_once_per_session_and_share_one_session_id(
    lab, monkeypatch
):
    built = []
    monkeypatch.setattr(lab.app, "valkey_client", lambda: "client")
    monkeypatch.setattr(lab.app, "SemanticCache", lambda client: ("cache", client))
    monkeypatch.setattr(
        lab.app, "build_agent", lambda session_id, client: built.append(session_id) or object()
    )

    first = lab.app.current_agent()

    assert lab.app.current_agent() is first
    assert built == [lab.app.st.session_state["session_id"]]
    assert lab.app.st.session_state["cache"] == ("cache", "client")


def test_a_new_conversation_starts_a_new_session(lab, monkeypatch):
    ids = []
    monkeypatch.setattr(lab.app, "valkey_client", lambda: "client")
    monkeypatch.setattr(lab.app, "SemanticCache", lambda client: "cache")
    monkeypatch.setattr(
        lab.app, "build_agent", lambda session_id, client: ids.append(session_id) or object()
    )
    lab.app.current_agent()

    lab.app.new_conversation()
    lab.app.current_agent()

    assert len(ids) == 2 and ids[0] != ids[1]
    assert lab.app.st.session_state["transcript"] == []


def test_the_expander_label_shows_the_cache_outcome(lab):
    call = {"name": "semantic_cache", "input": {"query": QUESTION}, "result": {}, "outcome": "x"}

    lab.app.show_tool_calls([call])

    assert lab.app.st.expander.call_args.args[0] == f"semantic_cache: {QUESTION} (x)"
