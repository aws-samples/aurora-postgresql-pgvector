"""Tests for lab 5's Streamlit app: the cache in front of the agent, with Streamlit doubled."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from valkey.exceptions import ConnectionError as ValkeyConnectionError
from valkey.exceptions import ResponseError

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

    def __init__(self, hit=None, lookup_error=None, store_error=None):
        self.hit, self.lookup_error, self.store_error = hit, lookup_error, store_error
        self.stored = []

    def lookup(self, question):
        if self.lookup_error:
            raise self.lookup_error
        return self.hit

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
        yield SimpleNamespace(app=app, cache=cache)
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
    hit = lab.cache.CachedAnswer("Airport to Sydney?", "Take the airport train.", 0.97)

    outcome = run(lab, FakeCache(hit=hit))

    assert outcome.text == "Take the airport train."
    assert outcome.agent.questions == []
    assert outcome.box.markdowns[-1] == "Take the airport train."
    assert [call["name"] for call in outcome.calls] == ["semantic_cache"]
    label = outcome.calls[0]["outcome"]
    assert label.startswith("hit, similarity 0.97, ") and label.endswith(" ms")
    assert outcome.calls[0]["result"]["matched_question"] == "Airport to Sydney?"


def test_a_miss_runs_the_agent_and_stores_its_final_text(lab):
    cache = FakeCache()

    outcome = run(lab, cache)

    assert outcome.text == "Take the train."
    assert cache.stored == [(QUESTION, "Take the train.")]
    assert [call["name"] for call in outcome.calls] == [
        "semantic_cache", "search_travel_knowledge", "agent"]
    assert outcome.calls[0]["outcome"].startswith("miss, no stored question at similarity 0.90")
    assert outcome.calls[2]["outcome"].startswith("answered in ")


def test_an_answer_built_on_a_tool_error_is_not_stored(lab):
    cache = FakeCache()

    outcome = run(lab, cache, FakeAgent('{"error": "no table", "fix": "load it"}'))

    assert outcome.text == "Take the train."
    assert cache.stored == []
    assert "not stored" in outcome.calls[-1]["outcome"]


def test_a_cache_failure_falls_back_to_the_agent_and_says_so(lab):
    cache = FakeCache(lookup_error=ValkeyConnectionError("refused"))

    outcome = run(lab, cache)

    assert outcome.text == "Take the train."
    assert outcome.calls[0]["outcome"] == "error: refused; asked the agent instead"


def test_a_failed_store_is_reported_and_the_answer_still_shows(lab):
    cache = FakeCache(store_error=ValkeyConnectionError("refused"))

    outcome = run(lab, cache)

    assert outcome.text == "Take the train."
    assert outcome.calls[-1]["outcome"].endswith("not stored: refused")


def test_a_missing_valkey_host_is_shown_with_its_fix_and_builds_no_agent(lab, monkeypatch):
    monkeypatch.delenv("VALKEY_HOST", raising=False)

    assert lab.app.current_agent() is None

    message = lab.app.st.error.call_args.args[0]
    assert "VALKEY_HOST is not set" in message
    assert "agent" not in lab.app.st.session_state


def test_a_valkey_without_search_is_shown_with_its_fix(lab, monkeypatch):
    def refuse(*args, **kwargs):
        raise ResponseError("unknown command 'FT.INFO'")

    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    monkeypatch.setattr(lab.app, "valkey_client", lambda: object())
    monkeypatch.setattr(lab.app, "SemanticCache", refuse)

    assert lab.app.current_agent() is None

    message = lab.app.st.error.call_args.args[0]
    assert "vector search" in message and "--major-engine-version 9" in message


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
