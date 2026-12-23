"""Tests for lab 5's Streamlit app: the cache in front of the agent, with Streamlit doubled.

The tests named "on a real cluster" run the app against ``VALKEY_HOST`` (CI starts a
one-node cluster with the search module) and skip when it is unset.
"""

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
from botocore.exceptions import ClientError, NoCredentialsError
from conftest import said, tool_hook
from strands import tool
from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent, HookRegistry, MessageAddedEvent
from strands.models import Model
from strands.types.exceptions import SessionException
from valkey import Valkey
from valkey.exceptions import ConnectionError as ValkeyConnectionError
from valkey.exceptions import ResponseError, ValkeyClusterException

from workshop_common import streamlit_chat, streamlit_ui, valkey_connection
from workshop_common.pins import CLAUDE_HAIKU, EMBEDDING_MODEL

LAB = "05-valkey-cache-memory"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB
LAB_MODULES = ("agent", "cache", "reuse")
QUESTION = "How do I get from the airport to Sydney city?"
# The same trip in other words, so the trip check lets a hit on it through.
STORED = "How do I get from Sydney Airport to the city?"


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


SENTENCE = {"id": 4, "content": "Trains leave every 10 minutes.", "category": "transport"}
SEARCH_RESULT = json.dumps({"results": [{**SENTENCE, "distance": 0.214}]})


class FakeAgent:
    """Streams one tool call and an answer, like the real agent, with Strands' tool hooks."""

    def __init__(self, result_text=SEARCH_RESULT, answer="Take the train."):
        self.result_text = result_text
        self.answer = answer
        self.questions = []
        self.messages = []
        self.hooks = HookRegistry()

    async def search(self, use_id: str, query: str):
        """Yield one search's use and result messages, firing the hooks between them."""
        use = {"toolUseId": use_id, "name": "search_travel_knowledge", "input": {"query": query}}
        yield {"message": {"content": [{"toolUse": use}]}}
        await tool_hook(self, BeforeToolCallEvent, use)
        await tool_hook(self, AfterToolCallEvent, use)
        done = {"toolUseId": use_id, "content": [{"text": self.result_text}]}
        yield {"message": {"content": [{"toolResult": done}]}}

    async def stream_async(self, question):
        self.questions.append(question)
        yield {"data": self.answer}
        async for event in self.search("1", "airport"):
            yield event


@pytest.fixture
def lab(load_lab_module, monkeypatch):
    """Load lab 5's ``cache``, ``agent`` and ``app`` with a recording Streamlit double."""
    monkeypatch.syspath_prepend(str(LAB_DIR))
    for name in LAB_MODULES:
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
            hit=result(True, 0.97, STORED, "Take the airport train."),
            far_miss=result(False, 0.85, "Is Sydney airport busy?", None),
            empty_miss=result(False, None, None, None),
        )
    finally:
        for name in LAB_MODULES:
            sys.modules.pop(name, None)


def run(lab, cache, agent=None, question=QUESTION):
    lab.app.st.session_state["cache"] = cache
    agent = agent or FakeAgent()
    answer_box, calls_box = MagicMock(), Box()
    text, calls = asyncio.run(lab.app.stream_answer(agent, question, calls_box, answer_box))
    return SimpleNamespace(text=text, calls=calls, agent=agent, box=answer_box)


def test_a_hit_answers_from_the_cache_without_calling_the_agent(lab):
    outcome = run(lab, FakeCache(lab.hit))

    assert outcome.text == "Take the airport train."
    assert outcome.agent.questions == []
    assert outcome.box.mock_calls == [
        call.working("Checking the semantic cache"),
        call.markdown("Take the airport train."),
    ]
    assert [call["name"] for call in outcome.calls] == ["semantic_cache"]
    label = outcome.calls[0]["outcome"]
    assert label.startswith("hit, similarity 0.97, ") and label.endswith(" ms")
    assert outcome.calls[0]["result"]["matched_question"] == STORED


def test_a_miss_runs_the_agent_and_stores_its_final_text(lab):
    cache = FakeCache(lab.far_miss)

    outcome = run(lab, cache)

    assert outcome.text == "Take the train."
    assert cache.stored == [(QUESTION, "Take the train.")]
    assert [call["name"] for call in outcome.calls] == [
        "semantic_cache", "search_travel_knowledge", "agent"]
    assert outcome.calls[2]["outcome"].startswith("answered in ")


class LabelsSeen:
    """Stands in for the turn's answer area and records every live label it is given."""

    seen: list[str] = []

    def __init__(self, st):
        LabelsSeen.seen = []

    def working(self, label):
        self.seen.append(label)

    def stream(self, text):
        return None

    def markdown(self, text):
        return None

    def clear(self):
        return None


def labels_of_a_turn(lab, monkeypatch, found) -> list[str]:
    """Ask through the lab's ``ask`` and return every live label the turn showed."""
    monkeypatch.setattr(streamlit_chat, "LiveAnswer", LabelsSeen)
    lab.app.st.session_state["cache"] = FakeCache(found)
    lab.app.ask(FakeAgent(), QUESTION, [])
    return LabelsSeen.seen


def test_a_hit_shows_only_the_cache_check_and_never_thinking(lab, monkeypatch):
    assert labels_of_a_turn(lab, monkeypatch, lab.hit) == ["Checking the semantic cache"]


def test_a_miss_says_thinking_only_after_the_cache_check(lab, monkeypatch):
    labels = labels_of_a_turn(lab, monkeypatch, lab.far_miss)

    assert labels[:2] == ["Checking the semantic cache", "Thinking"]


def test_a_failed_cache_check_hands_the_label_back_to_thinking(lab, live_labels):
    outcome = run(lab, FakeCache(lab.far_miss, lookup_error=ValkeyConnectionError("refused")))

    assert live_labels(outcome.box)[:2] == ["Checking the semantic cache", "Thinking"]


def test_a_miss_names_the_cache_check_then_thinking_then_the_search(lab, live_labels):
    outcome = run(lab, FakeCache(lab.far_miss))

    assert live_labels(outcome.box) == [
        "Checking the semantic cache",
        "Thinking",
        "Searching travel knowledge\\: airport",
        "Thinking",
    ]
    assert outcome.box.mock_calls[-1] == call.markdown("Take the train.")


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


@pytest.mark.parametrize(("earlier", "stored"), [
    (["What is Sydney known for?"], []),
    ([], [(QUESTION, "Take the train again.")]),
], ids=["later turn", "first turn"])
def test_an_answer_that_points_back_is_shown_but_stored_only_in_a_first_turn(
    lab, earlier, stored
):
    cache = FakeCache(lab.far_miss)
    agent = FakeAgent(answer="Take the train again.")
    agent.messages = [{"role": "user", "content": [{"text": said}]} for said in earlier]

    outcome = run(lab, cache, agent)

    assert outcome.text == "Take the train again."
    assert cache.stored == stored
    assert outcome.calls[-1]["outcome"].endswith(
        ", stored in the cache" if stored
        else ", not stored: the answer refers to this conversation")


SETTINGS_HINT = (
    "Check VALKEY_HOST and VALKEY_PORT, run the lab from a host inside the cache's VPC (the "
    "cache has no public endpoint and requires TLS), and check that the cache's security group "
    "allows TCP 6379 and 6380 from that host. A new cache can refuse connections for up to four "
    "minutes after it reports available. If the check or the app reports a timeout, wait a "
    "minute and try again"
)
LOST_HINT = (
    "Check that the cache is available and that its security group allows TCP 6379 and 6380 "
    "from this host"
)
REFUSED = "Error 111 connecting to cache.example:6379. Connection refused."
LOST_NODE = "Valkey Cluster cannot be connected. Please provide at least one reachable node: None"


def lost_cluster(reason=REFUSED):
    """Return what ValkeyCluster raises after losing its only node: the socket error as context."""
    try:
        try:
            raise ValkeyConnectionError(reason)
        except ValkeyConnectionError:
            raise ValkeyClusterException(LOST_NODE) from None
    except ValkeyClusterException as error:
        return error


def lost_connection():
    """Return a lost connection as the app can meet it: plain, or behind the lost-node error."""
    return [ValkeyConnectionError(REFUSED), lost_cluster()]


SHOWN_REASON = "Error 111 connecting to cache.example:6379. Connection refused"


@pytest.mark.parametrize("error", lost_connection(), ids=["ConnectionError", "lost node"])
def test_a_cache_failure_falls_back_to_the_agent_and_says_so(lab, error):
    cache = FakeCache(lab.far_miss, lookup_error=error)

    outcome = run(lab, cache)

    assert outcome.text == "Take the train."
    assert outcome.calls[0]["outcome"] == f"error: {SHOWN_REASON}; asked the agent instead"
    assert outcome.calls[0]["result"] == {"error": str(error)}


@pytest.mark.parametrize("error", lost_connection(), ids=["ConnectionError", "lost node"])
def test_a_failed_store_is_reported_and_the_answer_still_shows(lab, error):
    cache = FakeCache(lab.far_miss, store_error=error)

    outcome = run(lab, cache)

    assert outcome.text == "Take the train."
    assert outcome.calls[-1]["outcome"].endswith(f"not stored: {SHOWN_REASON}")


@pytest.mark.parametrize(("error", "code"), [
    (ClientError(
        {"Error": {"Code": "ThrottlingException", "Message": "Too many requests"}}, "InvokeModel"
    ), "ThrottlingException"),
    (NoCredentialsError(), "NoCredentialsError"),
], ids=["refused", "no credentials"])
def test_an_answer_bedrock_cannot_embed_for_the_cache_still_shows_and_is_not_stored(
    lab, error, code
):
    """The answer is good, so it shows; the next lookup reports a lasting refusal with its fix."""
    cache = FakeCache(lab.far_miss, store_error=error)

    outcome = run(lab, cache)

    assert outcome.text == "Take the train."
    assert outcome.calls[-1]["outcome"].endswith(
        f"not stored: Amazon Bedrock could not embed the question ({code})"
    )


@pytest.fixture
def endpoint(monkeypatch):
    """Name the cache ``cache.example`` with no ``VALKEY_PORT``, and return the endpoint shown."""
    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    monkeypatch.delenv("VALKEY_PORT", raising=False)
    return f"cache.example:{valkey_connection.DEFAULT_PORT}"


def fail_memory_write(lab, error):
    """Ask through the app with a memory that raises ``error`` and return what is shown.

    The memory saves each message from a hook on the agent, as Strands' session manager does.
    """
    def refuse(event):
        raise error

    agent = FakeAgent()
    agent.hooks.add_callback(MessageAddedEvent, refuse)
    lab.app.st.session_state["cache"] = FakeCache(lab.hit)
    transcript = []

    lab.app.ask(agent, QUESTION, transcript)

    assert transcript == [] and agent.messages == []
    return lab.app.st.error.call_args.args[0]


def test_a_memory_failure_during_a_turn_names_the_lost_connection_and_what_to_check(
    lab, endpoint, caplog
):
    error = lost_cluster()

    shown = fail_memory_write(lab, error)

    assert shown == (
        f"The answer failed: the app lost its connection to Valkey at {endpoint} "
        "(Error 111 connecting to cache.example:6379. Connection refused), so the agent could "
        f"not save this turn to its memory. {LOST_HINT}. Ask the question again in a moment."
    )
    [logged] = caplog.records
    assert logged.levelname == "WARNING" and logged.exc_info is None
    assert shown == f"{logged.getMessage()}. Ask the question again in a moment."


@pytest.mark.parametrize(("error", "reason"), [
    (ValkeyClusterException(LOST_NODE), "no node answered"),
    (
        ValkeyClusterException("No targets were found to execute SCAN command on"),
        "No targets were found to execute SCAN command on",
    ),
], ids=["lost node without its socket error", "another cluster error"])
def test_a_memory_failure_never_shows_the_lost_node_wording(lab, endpoint, error, reason):
    shown = fail_memory_write(lab, error)

    assert shown.startswith(
        f"The answer failed: the app lost its connection to Valkey at {endpoint} "
        f"({reason}), so the agent could not save this turn to its memory. {LOST_HINT}."
    )
    assert "reachable node" not in shown and "None" not in shown


def test_a_memory_write_that_valkey_refuses_is_not_called_a_lost_connection(lab, endpoint):
    shown = fail_memory_write(lab, ResponseError("OOM command not allowed."))

    assert shown == (
        f"The answer failed: Valkey at {endpoint} returned an error (OOM command not "
        "allowed), so the agent could not save this turn to its memory. Ask the question "
        "again in a moment."
    )


DENIED = "You don't have access to the model with the specified model ID."


def refused(operation: str) -> ClientError:
    """Return the AccessDeniedException Amazon Bedrock gives an identity that may not call it."""
    response = {
        "Error": {"Code": "AccessDeniedException", "Message": DENIED},
        "ResponseMetadata": {"HTTPStatusCode": 403},
    }
    return ClientError(response, operation)


def denied_line(model: str) -> str:
    """Return the failed turn's line for an AccessDeniedException on a call to ``model``."""
    return (
        f"The answer failed: Amazon Bedrock in us-west-2 refused the call to {model}: the AWS "
        "identity in use is not allowed to call it, or its credentials have expired "
        f"(AccessDeniedException: {DENIED.rstrip('.')}). Fix: Allow the IAM role or user in use to "
        f"invoke {model} in us-west-2, then try again. If it uses temporary credentials, they may "
        "have expired. On the workshop box, the instance role supplies the credentials: in the "
        "terminal that started this command or app, stop it, run `unset AWS_ACCESS_KEY_ID "
        "AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_PROFILE`, then start it again. On your own "
        "computer, refresh your AWS credentials, then start it again the same way."
    )


class RefusedAgent(FakeAgent):
    """An agent whose first model call Amazon Bedrock refuses."""

    async def stream_async(self, question):
        self.questions.append(question)
        raise refused("ConverseStream")
        yield


def test_a_cache_embedding_that_bedrock_refuses_names_the_embedding_model(lab):
    agent = FakeAgent()
    lab.app.st.session_state["cache"] = FakeCache(lab.far_miss, lookup_error=refused("InvokeModel"))
    transcript = []

    lab.app.ask(agent, QUESTION, transcript)

    assert lab.app.st.error.call_args.args[0] == denied_line(EMBEDDING_MODEL)
    assert agent.questions == [] and transcript == []


def test_an_agent_call_that_bedrock_refuses_names_the_agent_model(lab):
    agent = RefusedAgent()
    lab.app.st.session_state["cache"] = FakeCache(lab.far_miss)
    transcript = []

    lab.app.ask(agent, QUESTION, transcript)

    assert lab.app.st.error.call_args.args[0] == denied_line(CLAUDE_HAIKU)
    assert agent.questions == [QUESTION] and transcript == []


def test_a_missing_valkey_host_is_shown_with_its_fix_and_builds_no_agent(lab, monkeypatch):
    monkeypatch.delenv("VALKEY_HOST", raising=False)

    assert lab.app.current_agent() is None

    assert lab.app.st.error.call_args.args[0] == (
        "VALKEY_HOST is not set. Set it to the cache endpoint from Lab 5, task 1: in the terminal "
        "that started this command or app, stop it, run `export VALKEY_HOST=<endpoint>`, then "
        "start it again."
    )
    assert "agent" not in lab.app.st.session_state


@pytest.mark.parametrize("port", ["abc", "70000"])
def test_an_invalid_valkey_port_is_shown_with_its_fix_and_builds_no_agent(lab, monkeypatch, port):
    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    monkeypatch.setenv("VALKEY_PORT", port)

    assert lab.app.current_agent() is None

    assert lab.app.st.error.call_args.args[0] == (
        f"VALKEY_PORT is '{port}', which is not a port number. Set it to the cache's port: "
        "in the terminal that started this command or app, stop it, run "
        "`export VALKEY_PORT=6379`, then start it again."
    )
    assert "agent" not in lab.app.st.session_state


def test_a_runtime_error_that_is_not_a_setting_is_raised_at_startup(lab, monkeypatch):
    def refuse(session_id, client):
        raise RuntimeError("not a setting")

    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    monkeypatch.setattr(lab.app, "valkey_client", lambda: object())
    monkeypatch.setattr(lab.app, "SemanticCache", lambda client: "cache")
    monkeypatch.setattr(lab.app, "build_agent", refuse)

    with pytest.raises(RuntimeError, match="not a setting"):
        lab.app.current_agent()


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


def no_node_reached():
    """Return what ValkeyCluster() raises when its startup node refuses the connection."""
    try:
        raise ValkeyClusterException(
            "Valkey Cluster cannot be connected. Please provide at least one reachable node: "
            f"{REFUSED}"
        ) from ValkeyConnectionError(REFUSED)
    except ValkeyClusterException as error:
        return error


@pytest.mark.parametrize("error", [ValkeyConnectionError(REFUSED), no_node_reached()],
                         ids=["ConnectionError", "no node reached"])
def test_an_unreachable_valkey_is_shown_with_the_endpoint_and_a_hint(lab, monkeypatch, error):
    message = fail_startup(lab, monkeypatch, error)

    assert message == (
        f"Could not reach Valkey at cache.example:6379: {SHOWN_REASON}. {SETTINGS_HINT}."
    )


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


def test_a_new_conversation_forgets_the_turn_that_failed(lab):
    lab.app.st.session_state["cache"] = FakeCache(lab.far_miss)
    lab.app.ask(RefusedAgent(), QUESTION, [])
    assert streamlit_chat.FAILED_KEY in lab.app.st.session_state

    lab.app.new_conversation()

    assert streamlit_chat.FAILED_KEY not in lab.app.st.session_state


@pytest.mark.parametrize("found", ["empty_miss", "far_miss", "hit"])
def test_step_3_of_the_readme_quotes_each_cache_outcome_the_app_shows(lab, found):
    _, cache_call = lab.app.check_cache(FakeCache(getattr(lab, found)), QUESTION)
    quoted = re.sub(r"\d+ ms$", "<t> ms", cache_call["outcome"])
    quoted = re.sub(r"similarity 0\.\d\d\b", "similarity <n>", quoted)
    step_3 = (LAB_DIR / "README.md").read_text(encoding="utf-8").split("3. Start the chat app:")[1]

    assert f"`{quoted}`" in step_3


def cache_label(badge: str) -> str:
    return f":gray[1] `semantic_cache` :gray[{QUESTION}] {badge}"


def test_a_hit_is_one_open_step_with_a_green_badge_and_the_matched_question(lab, expander_labels):
    run(lab, FakeCache(lab.hit))

    [(label, expanded)] = expander_labels(lab.app.st)
    assert label.startswith(cache_label(":green-badge[hit, similarity 0.97, "))
    assert label.endswith(" ms]") and expanded is True
    rows = lab.app.st.dataframe.call_args.args[0]
    assert rows == [{"Stored question": STORED, "Similarity": 0.97}]
    lab.app.st.column_config.ProgressColumn.assert_called_once_with(
        "Similarity",
        help="Cosine similarity from Valkey vector search, higher is closer",
        min_value=0.0,
        max_value=1.0,
        format="%.2f",
    )


def test_a_miss_is_gray_then_the_agents_steps_then_its_timing_last(lab, expander_labels):
    run(lab, FakeCache(lab.far_miss))

    [(cache, cache_open), (search, search_open), (timing, timing_open)] = expander_labels(
        lab.app.st
    )
    assert cache.startswith(
        cache_label(":gray-badge[miss, nearest stored question at similarity 0.85 (needs 0.90), ")
    )
    assert search.startswith(
        ":gray[2] `search_travel_knowledge` :gray[airport] :orange-badge[1 result] :gray["
    )
    assert search.endswith(" ms]")
    assert timing.startswith(":gray[3] `agent` :orange-badge[answered in ")
    assert timing.endswith(", stored in the cache]")
    assert (cache_open, search_open, timing_open) == (True, False, False)
    sentences = lab.app.st.dataframe.call_args_list[1].args[0]
    assert sentences == [
        {"Category": "transport", "Sentence": SENTENCE["content"], "Distance": 0.214}
    ]


class SlowBurstAgent(FakeAgent):
    """Takes two seconds, then sends the whole answer in one burst, as Claude Sonnet 5.5 does."""

    def __init__(self, clock):
        super().__init__()
        self.clock = clock

    async def stream_async(self, question):
        self.clock.now += 2.0
        yield {"data": " ".join(f"word{number}" for number in range(400))[:1875]}


def test_the_answered_in_figure_stops_when_the_agent_does_not_when_the_reveal_catches_up(
    lab, monkeypatch, pacing_clock
):
    """The 1,875-character burst takes about 1.5 s more to type out; that is not the agent's."""
    monkeypatch.setattr(lab.app.time, "perf_counter", pacing_clock)

    result = run(lab, FakeCache(lab.far_miss), SlowBurstAgent(pacing_clock))

    timing = next(call for call in result.calls if call["name"] == "agent")
    assert pacing_clock.now >= 3.4, "the reveal must have taken its time"
    assert timing["outcome"].startswith("answered in 2.0 s, ")
    assert timing["result"] == {"seconds": 2.0}


def test_an_empty_cache_is_a_gray_miss_with_no_question_to_show(lab, expander_labels):
    run(lab, FakeCache(lab.empty_miss))

    assert expander_labels(lab.app.st)[0][0].startswith(
        cache_label(":gray-badge[miss, the cache holds no question yet, ")
    )
    assert len(lab.app.st.dataframe.call_args_list) == 1


def test_a_cache_error_is_red_and_shows_the_reason_in_full(lab, expander_labels):
    error = ValkeyConnectionError(REFUSED)

    run(lab, FakeCache(lab.far_miss, lookup_error=error))

    outcome = f"error: {SHOWN_REASON}; asked the agent instead"
    assert expander_labels(lab.app.st)[0][0] == cache_label(streamlit_ui.badge("red", outcome))
    assert expander_labels(lab.app.st)[0][0].endswith("...]")
    lab.app.st.error.assert_called_once_with(f"{SHOWN_REASON}; asked the agent instead")


def test_a_replayed_turn_is_numbered_collapsed_and_shows_no_durations(lab, expander_labels):
    outcome = run(lab, FakeCache(lab.far_miss))
    replayed = [{key: value for key, value in c.items() if key != "ms"} for c in outcome.calls]
    lab.app.st.expander.reset_mock()

    lab.app.show_tool_calls(replayed)

    shown = expander_labels(lab.app.st)
    assert [label.split(" ")[:2] for label, _ in shown] == [
        [":gray[1]", "`semantic_cache`"],
        [":gray[2]", "`search_travel_knowledge`"],
        [":gray[3]", "`agent`"],
    ]
    assert shown[1][0].endswith(":orange-badge[1 result]")
    assert not any(expanded for _, expanded in shown)


class TwoSearchesAgent(FakeAgent):
    """Streams two searches, one after the other, then an answer."""

    async def stream_async(self, question):
        self.questions.append(question)
        for use_id in ("1", "2"):
            async for event in self.search(use_id, "q"):
                yield event
        yield {"data": "Take the train."}


def test_the_live_steps_are_numbered_as_the_replayed_ones(lab, expander_labels):
    outcome = run(lab, FakeCache(lab.far_miss), TwoSearchesAgent())
    live = [label.split(" ")[0] for label, _ in expander_labels(lab.app.st)]
    lab.app.st.expander.reset_mock()

    lab.app.show_tool_calls(outcome.calls)

    replayed = [label.split(" ")[0] for label, _ in expander_labels(lab.app.st)]
    assert live == replayed == [":gray[1]", ":gray[2]", ":gray[3]", ":gray[4]"]


def test_a_submitted_question_is_answered_with_the_input_disabled(lab, monkeypatch):
    asked = []
    monkeypatch.setattr(lab.app, "ask", lambda agent, question, transcript: asked.append(question))
    monkeypatch.setattr(lab.app, "current_agent", object)
    st = lab.app.st
    st.button.return_value = False
    st.session_state[streamlit_chat.PENDING_KEY] = "How many copies?"

    lab.app.main()

    assert asked == ["How many copies?"]
    st.chat_input.assert_called_with(
        streamlit_chat.WAIT, key=streamlit_chat.WAIT_KEY, disabled=True
    )
    st.rerun.assert_called_once_with()


def test_the_page_and_sidebar_follow_the_shared_look(lab, monkeypatch, shown_captions):
    monkeypatch.delenv("VALKEY_HOST", raising=False)
    lab.app.st.button.return_value = False

    lab.app.main()

    st = lab.app.st
    st.set_page_config.assert_called_once_with(
        page_title="Semantic cache and agent memory", layout="centered"
    )
    st.markdown.assert_any_call(":primary[Lab 5]")
    st.title.assert_called_once_with("Semantic cache and agent memory with Valkey")
    captions = shown_captions(st)
    assert captions[0] == lab.app.CAPTION and len(lab.app.CAPTION) < 120
    st.markdown.assert_any_call("`search_travel_knowledge`")
    session_id = st.session_state["session_id"]
    st.markdown.assert_any_call(f"Session ID: `{session_id}`")
    assert st.button.call_args.args[0] == "New conversation"
    assert captions[-1] == f"Model: {CLAUDE_HAIKU}. Embeddings: {EMBEDDING_MODEL}."


# --- after Valkey stops answering, the next question works without a restart --------------------

# Both stand on their own, so each goes to the shared cache while Valkey is down and after.
FERRY = "Is there a ferry in Sydney?"
OTHER = "Which wines should I try in Lisbon?"


class AnsweringModel(StubModel):
    """Answers every request with ``answer <n>``, counting from 1."""

    def __init__(self):
        self.answered = 0

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.answered += 1
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": f"answer {self.answered}"}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


class ExactCache:
    """Stands in for ``SemanticCache`` on the app's client: only the same question is a hit."""

    threshold = 0.9

    def __init__(self, client, result):
        self.client, self.result = client, result

    def lookup(self, question):
        answer = self.client.hget(f"cache:{question}", "answer")
        if answer is None:
            return self.result(False, None, None, None)
        return self.result(True, 1.0, question, answer.decode())

    def store(self, question, answer):
        self.client.hset(f"cache:{question}", mapping={"answer": answer})


def answer_through_the_app(lab, question, transcript):
    """Answer one question as a page rerun does: take the session's agent, then ask it."""
    agent = lab.app.current_agent()
    lab.app.ask(agent, question, transcript)
    return agent


def texts(messages):
    return [message["content"][0]["text"] for message in messages]


EXPECTED_TURNS = [QUESTION, "answer 1", QUESTION, "answer 1", OTHER, "answer 2"]


def test_once_valkey_answers_again_the_next_question_works_without_a_restart(
    lab, monkeypatch, flaky_cluster_client, endpoint
):
    client = flaky_cluster_client
    monkeypatch.setattr(lab.app, "valkey_client", lambda: client)
    monkeypatch.setattr(lab.app, "SemanticCache", lambda c: ExactCache(c, lab.cache.LookupResult))
    monkeypatch.setattr(sys.modules["agent"], "agent_model", lambda model_id: AnsweringModel())
    transcript = []

    first = answer_through_the_app(lab, QUESTION, transcript)
    client.down = True
    answer_through_the_app(lab, FERRY, transcript)
    failed = lab.app.st.error.call_args.args[0]
    client.down = False
    answer_through_the_app(lab, QUESTION, transcript)
    last = answer_through_the_app(lab, OTHER, transcript)

    assert failed == (
        f"The answer failed: the app lost its connection to Valkey at {endpoint} "
        f"({client.REASON}), so the agent could not save this turn to its memory. {LOST_HINT}. "
        "Ask the question again in a moment."
    )
    assert last is first
    assert [turn["content"] for turn in transcript] == EXPECTED_TURNS
    assert transcript[3]["calls"][0]["outcome"].startswith("hit, similarity 1.00")
    restored = lab.app.build_agent(lab.app.st.session_state["session_id"], client=client)
    assert texts(restored.messages) == EXPECTED_TURNS


def test_memory_failing_after_the_model_answered_is_named_and_rolled_back(
    lab, monkeypatch, flaky_cluster_client, endpoint
):
    class LosesValkey(AnsweringModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            flaky_cluster_client.down = True
            async for event in super().stream(messages, tool_specs, system_prompt, **kwargs):
                yield event

    monkeypatch.setattr(sys.modules["agent"], "agent_model", lambda model_id: LosesValkey())
    agent = lab.app.build_agent("s1", client=flaky_cluster_client)
    lab.app.st.session_state["cache"] = FakeCache(lab.empty_miss)
    transcript = []

    lab.app.ask(agent, QUESTION, transcript)

    shown = lab.app.st.error.call_args.args[0]
    assert shown.startswith(
        f"The answer failed: the app lost its connection to Valkey at {endpoint} "
        f"({flaky_cluster_client.REASON}), so the agent could not save this turn to its memory."
    )
    assert transcript == [] and agent.messages == []


def test_an_error_that_is_not_from_valkey_is_shown_as_it_is(
    lab, monkeypatch, flaky_cluster_client
):
    def refuse(*args, **options):
        raise ValueError("not a Valkey error")

    class BreaksTheStore(AnsweringModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            monkeypatch.setattr(flaky_cluster_client, "execute_command", refuse)
            async for event in super().stream(messages, tool_specs, system_prompt, **kwargs):
                yield event

    monkeypatch.setattr(sys.modules["agent"], "agent_model", lambda model_id: BreaksTheStore())
    agent = lab.app.build_agent("s1", client=flaky_cluster_client)
    lab.app.st.session_state["cache"] = FakeCache(lab.empty_miss)

    lab.app.ask(agent, QUESTION, [])

    shown = lab.app.st.error.call_args.args[0]
    assert shown == "The answer failed: not a Valkey error. Ask the question again in a moment."


def configured_port() -> int:
    """Return the port the tests' Valkey listens on: ``VALKEY_PORT``, else the lab's default."""
    return int(os.environ.get("VALKEY_PORT", valkey_connection.DEFAULT_PORT))


SHORT_READ_TIMEOUT_SECONDS = 0.5
PAUSE_MILLISECONDS = 3000


def unit_vector(axis):
    vector = [0.0] * 1024
    vector[axis] = 1.0
    return vector


VECTORS = {QUESTION: unit_vector(0), FERRY: unit_vector(1), OTHER: unit_vector(2)}


@pytest.fixture
def real_app(lab, valkey_server, monkeypatch):
    """Point the app at the test Valkey with a short read timeout, and yield an admin connection.

    The app builds its own cluster client, so what happens to it cannot reach the fixture's
    client, which wipes the server afterwards. Embeddings and the model are scripted.
    """
    agent_module = sys.modules["agent"]
    monkeypatch.setattr(valkey_connection, "READ_TIMEOUT_SECONDS", SHORT_READ_TIMEOUT_SECONDS)
    monkeypatch.setattr(lab.app, "valkey_client", lambda: agent_module.valkey_client(tls=False))
    monkeypatch.setattr(agent_module, "agent_model", lambda model_id: AnsweringModel())
    monkeypatch.setattr(lab.cache, "embed", VECTORS.__getitem__)
    admin = Valkey(host=os.environ["VALKEY_HOST"], port=configured_port())
    try:
        yield admin
    finally:
        admin.close()
        cache = lab.app.st.session_state.get("cache")
        if cache is not None:
            cache.client.close()


def test_on_a_real_cluster_the_next_question_works_once_valkey_answers_again(
    lab, real_app, flaky_cluster_client
):
    transcript = []
    first = answer_through_the_app(lab, QUESTION, transcript)

    real_app.execute_command("CLIENT", "PAUSE", PAUSE_MILLISECONDS, "ALL")
    answer_through_the_app(lab, FERRY, transcript)
    failed = lab.app.st.error.call_args.args[0]
    cache_call = lab.app.st.expander.call_args.args[0]
    assert real_app.ping()
    answer_through_the_app(lab, QUESTION, transcript)
    last = answer_through_the_app(lab, OTHER, transcript)

    fallback = f"error: {flaky_cluster_client.REASON}; asked the agent instead"
    shown = streamlit_ui.escape(FERRY)
    assert cache_call == f":gray[1] `semantic_cache` :gray[{shown}] " + streamlit_ui.badge(
        "red", fallback
    )
    at = f"Valkey at {os.environ['VALKEY_HOST']}:{configured_port()}"
    assert failed == (
        f"The answer failed: the app lost its connection to {at} "
        f"({flaky_cluster_client.REASON}), so the agent could not save this turn to its "
        f"memory. {LOST_HINT}. Ask the question again in a moment."
    )
    assert last is first
    assert [turn["content"] for turn in transcript] == EXPECTED_TURNS
    assert transcript[3]["calls"][0]["outcome"].startswith("hit, similarity 1.00")
    fresh = sys.modules["agent"].valkey_client(tls=False)
    try:
        restored = lab.app.build_agent(lab.app.st.session_state["session_id"], client=fresh)
        assert texts(restored.messages) == EXPECTED_TURNS
    finally:
        fresh.close()


def test_on_a_real_cluster_a_connection_the_server_closed_is_reopened_without_an_error(
    lab, real_app
):
    transcript = []
    answer_through_the_app(lab, QUESTION, transcript)

    killed = real_app.execute_command("CLIENT", "KILL", "TYPE", "normal")
    answer_through_the_app(lab, QUESTION, transcript)

    assert killed >= 1
    lab.app.st.error.assert_not_called()
    assert transcript[3]["calls"][0]["outcome"].startswith("hit, similarity 1.00")


# --- shared answers stay apart from each conversation's memory ----------------------------------

SYDNEY = "What is Sydney known for?"
TOKYO = "What is Tokyo known for?"
FOOD_THERE = "What food should I try there?"
CITIES_ASKED = ("Sydney", "Tokyo")


def mixed(similarity: float, axis: int) -> list[float]:
    """Return a unit vector whose cosine similarity to axis 0 is ``similarity``."""
    vector = [0.0] * 1024
    vector[0] = similarity
    vector[axis] = (1 - similarity**2) ** 0.5
    return vector


class CityModel(StubModel):
    """Answers about the last city the traveler named in the conversation, as the agent would."""

    def __init__(self):
        self.answered = 0

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.answered += 1
        said = [
            block["text"]
            for message in messages
            if message["role"] == "user"
            for block in message["content"]
            if "text" in block
        ]
        named = [city for text in said for city in CITIES_ASKED if city in text]
        text = f"answer about {named[-1] if named else 'no city'}"
        if any("vegetarian" in words for words in said):
            text += " for a vegetarian"
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": text}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


@pytest.fixture
def app_on_valkey(lab, valkey_server, monkeypatch):
    """Point the app at the test Valkey; return a setter for its embeddings and its model.

    Each client the app builds is closed afterwards, and ``valkey_server`` wipes the cache and
    session keys and the index before and after.
    """
    agent_module = sys.modules["agent"]
    clients = []

    def client():
        made = agent_module.valkey_client(tls=False)
        clients.append(made)
        return made

    def configure(vectors, model=AnsweringModel):
        """Script Titan with ``vectors`` and Claude with ``model``; return the texts embedded."""
        embedded = []
        monkeypatch.setattr(lab.cache, "embed", lambda text: embedded.append(text) or vectors[text])
        monkeypatch.setattr(agent_module, "agent_model", lambda model_id: model())
        return embedded

    monkeypatch.setattr(lab.app, "valkey_client", client)
    try:
        yield configure
    finally:
        for made in clients:
            made.close()


FOOD = "What food should I try?"
VEGETARIAN = "I'm vegetarian."
FOOD_IN_SYDNEY = "What food should I try in Sydney?"
CITY_VECTORS = {
    SYDNEY: unit_vector(0),
    TOKYO: unit_vector(1),
    FOOD_THERE: unit_vector(2),
    FOOD: unit_vector(3),
    VEGETARIAN: unit_vector(4),
    FOOD_IN_SYDNEY: unit_vector(5),
}


def another_traveler(lab):
    """Start a second browser session: its own Streamlit state on the same Valkey."""
    lab.app.st.session_state = {}


def test_on_a_real_cluster_two_travelers_asking_about_there_get_their_own_city(
    lab, app_on_valkey, valkey_server
):
    embedded = app_on_valkey(CITY_VECTORS, CityModel)
    sydney, tokyo = [], []

    answer_through_the_app(lab, SYDNEY, sydney)
    answer_through_the_app(lab, FOOD_THERE, sydney)
    another_traveler(lab)
    answer_through_the_app(lab, TOKYO, tokyo)
    answer_through_the_app(lab, FOOD_THERE, tokyo)

    assert sydney[3]["content"] == "answer about Sydney"
    assert tokyo[3]["content"] == "answer about Tokyo"
    skipped = 'skipped, "there" depends on this conversation'
    assert sydney[3]["calls"][0]["outcome"] == tokyo[3]["calls"][0]["outcome"] == skipped
    assert tokyo[3]["calls"][-1]["outcome"].endswith(
        ", not stored: the question skipped the shared cache"
    )
    assert FOOD_THERE not in embedded
    stored = {valkey_server.hget(key, "question") for key in valkey_server.scan_iter("cache:*")}
    assert stored == {SYDNEY.encode(), TOKYO.encode()}


def test_on_a_real_cluster_a_follow_up_without_there_still_gets_its_own_city(lab, app_on_valkey):
    app_on_valkey(CITY_VECTORS, CityModel)
    sydney, tokyo = [], []

    answer_through_the_app(lab, SYDNEY, sydney)
    answer_through_the_app(lab, FOOD, sydney)
    another_traveler(lab)
    answer_through_the_app(lab, TOKYO, tokyo)
    answer_through_the_app(lab, FOOD, tokyo)

    assert sydney[3]["content"] == "answer about Sydney"
    assert tokyo[3]["content"] == "answer about Tokyo"


def test_on_a_real_cluster_an_answer_shaped_by_a_private_turn_is_not_shared(lab, app_on_valkey):
    app_on_valkey(CITY_VECTORS, CityModel)
    first, second = [], []

    answer_through_the_app(lab, VEGETARIAN, first)
    answer_through_the_app(lab, FOOD_IN_SYDNEY, first)
    another_traveler(lab)
    answer_through_the_app(lab, FOOD_IN_SYDNEY, second)

    assert first[3]["content"] == "answer about Sydney for a vegetarian"
    assert first[3]["calls"][0]["outcome"] == "skipped, an earlier turn was about you"
    assert first[3]["calls"][-1]["outcome"].endswith(
        ", not stored: an earlier turn was about you"
    )
    assert second[1]["content"] == "answer about Sydney"


def test_on_a_real_cluster_a_turn_that_points_back_does_not_keep_the_next_question_out(
    lab, app_on_valkey, valkey_server
):
    """Only a turn about the traveler marks the conversation; these skip their own turn only."""
    app_on_valkey(CITY_VECTORS, CityModel)
    first, second = [], []

    for question in (SYDNEY, FOOD_THERE, FOOD, FOOD_IN_SYDNEY):
        answer_through_the_app(lab, question, first)
    another_traveler(lab)
    answer_through_the_app(lab, FOOD_IN_SYDNEY, second)

    outcomes = [turn["calls"][0]["outcome"] for turn in first[1::2]]
    assert outcomes[1] == 'skipped, "there" depends on this conversation'
    assert outcomes[2] == "skipped, no city from the travel knowledge is named"
    assert outcomes[3].startswith("miss, nearest stored question at similarity ")
    assert first[7]["calls"][-1]["outcome"].endswith(", stored in the cache")
    assert second[1]["calls"][0]["outcome"].startswith("hit, similarity 1.00, ")
    assert second[1]["content"] == "answer about Sydney"
    stored = {valkey_server.hget(key, "question") for key in valkey_server.scan_iter("cache:*")}
    assert stored == {SYDNEY.encode(), FOOD_IN_SYDNEY.encode()}


def test_on_a_real_cluster_a_new_conversation_shares_its_answers_again(
    lab, app_on_valkey, valkey_server
):
    app_on_valkey(CITY_VECTORS, CityModel)
    first, later = [], []
    answer_through_the_app(lab, VEGETARIAN, first)
    answer_through_the_app(lab, FOOD_IN_SYDNEY, first)

    lab.app.new_conversation()
    fresh = lab.app.st.session_state["transcript"]
    answer_through_the_app(lab, FOOD_IN_SYDNEY, fresh)
    another_traveler(lab)
    answer_through_the_app(lab, FOOD_IN_SYDNEY, later)

    assert fresh[1]["content"] == "answer about Sydney"
    assert fresh[1]["calls"][-1]["outcome"].endswith(", stored in the cache")
    assert later[1]["content"] == "answer about Sydney"
    assert later[1]["calls"][0]["outcome"].startswith("hit, similarity 1.00, ")
    [key] = valkey_server.scan_iter("cache:*")
    assert 0 < valkey_server.ttl(key) <= lab.cache.DEFAULT_TTL_SECONDS


class FailsFirst(CityModel):
    """Refuses the first request, as Amazon Bedrock does when throttling outlasts the retries."""

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        if self.answered == 0:
            self.answered += 1
            raise refused("ConverseStream")
        async for event in super().stream(messages, tool_specs, system_prompt, **kwargs):
            yield event


def test_on_a_real_cluster_a_failed_private_turn_leaves_nothing_private_behind(
    lab, app_on_valkey, valkey_server
):
    app_on_valkey(CITY_VECTORS, FailsFirst)
    transcript = []

    answer_through_the_app(lab, VEGETARIAN, transcript)
    failed = lab.app.st.error.call_args.args[0]
    nothing_stored = list(valkey_server.scan_iter("cache:*"))
    answer_through_the_app(lab, FOOD_IN_SYDNEY, transcript)

    assert failed.startswith("The answer failed: Amazon Bedrock")
    assert nothing_stored == []
    assert [turn["content"] for turn in transcript] == [FOOD_IN_SYDNEY, "answer about Sydney"]
    assert transcript[1]["calls"][-1]["outcome"].endswith(", stored in the cache")


@tool(name="search_travel_knowledge")
def found_one_sentence(query: str) -> dict:
    """Return one travel sentence, as the real tool does from PostgreSQL after a Titan call."""
    return {"results": [{**SENTENCE, "distance": 0.214}]}


class SearchingModel(StubModel):
    """Searches once for each question, then answers, as Claude does with the travel tool.

    The answer mentions a diet that the conversation still shows anywhere, in the traveler's
    words or in an earlier answer, as Claude would.
    """

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        last = messages[-1]["content"][0]
        yield {"messageStart": {"role": "assistant"}}
        if "text" in last:
            use = {"toolUseId": f"use-{len(messages)}", "name": "search_travel_knowledge"}
            yield {"contentBlockStart": {"start": {"toolUse": use}}}
            arguments = json.dumps({"query": last["text"]})
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": arguments}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        diet = " for a vegetarian" if "vegetarian" in json.dumps(messages) else ""
        yield {"contentBlockStart": {"start": {}}}
        yield {"contentBlockDelta": {"delta": {"text": f"answer{diet}"}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


# Each names a city and stands on its own, so each would use the shared cache in a new
# conversation. Seven tool turns of four messages each outlast the agent's 20-message window.
LATER_QUESTIONS = tuple(
    f"What is {city} known for?"
    for city in ("Tokyo", "London", "Paris", "Rome", "Seoul", "Oslo", "Lisbon")
)
LONG_VECTORS = {
    question: unit_vector(axis) for axis, question in enumerate((VEGETARIAN, *LATER_QUESTIONS))
}
EARLIER = "an earlier turn was about you"


def test_on_a_real_cluster_a_private_turn_keeps_the_conversation_out_past_the_window(
    lab, app_on_valkey, valkey_server, monkeypatch
):
    agent_module = sys.modules["agent"]
    monkeypatch.setattr(agent_module, "search_travel_knowledge", found_one_sentence)
    embedded = app_on_valkey(LONG_VECTORS, SearchingModel)
    first, second = [], []

    agent = answer_through_the_app(lab, VEGETARIAN, first)
    for question in LATER_QUESTIONS:
        answer_through_the_app(lab, question, first)
    another_traveler(lab)
    answer_through_the_app(lab, LATER_QUESTIONS[-1], second)

    assert len(LATER_QUESTIONS) >= 6
    assert VEGETARIAN not in lab.app.traveler_questions(agent.messages)
    assert len(agent.messages) <= agent_module.WINDOW_SIZE
    later = first[3::2]
    assert len(later) == len(LATER_QUESTIONS)
    assert [turn["content"] for turn in later] == ["answer for a vegetarian"] * len(later)
    assert {turn["calls"][0]["outcome"] for turn in later} == {f"skipped, {EARLIER}"}
    assert all(turn["calls"][1]["name"] == "search_travel_knowledge" for turn in later)
    assert all(turn["calls"][-1]["outcome"].endswith(f", not stored: {EARLIER}") for turn in later)
    assert second[1]["content"] == "answer"
    assert second[1]["calls"][0]["outcome"].startswith("miss, the cache holds no question yet, ")
    assert embedded == [LATER_QUESTIONS[-1]]
    stored = {
        valkey_server.hget(key, "question"): valkey_server.hget(key, "answer")
        for key in valkey_server.scan_iter("cache:*")
    }
    assert stored == {LATER_QUESTIONS[-1].encode(): b"answer"}


SYDNEY_AIRPORT = "How do I get from Sydney Airport to the city?"
OPTIONS = "What are my options for getting from Sydney Airport to the city?"
LANDING = "Once I land in Sydney, how do I get downtown?"
REVERSE = "How do I get from the city to Sydney Airport?"
# Titan Text Embeddings V2 gave these similarities to SYDNEY_AIRPORT (the README's table). The
# test cannot call Amazon Bedrock, so each vector is built to have exactly that similarity.
SYDNEY_VECTORS = {
    SYDNEY_AIRPORT: mixed(1.0, 1),
    OPTIONS: mixed(0.946, 2),
    LANDING: mixed(0.734, 3),
    REVERSE: mixed(0.977, 4),
}


def test_on_a_real_cluster_the_sydney_example_keeps_its_scores_and_never_reverses_the_trip(
    lab, app_on_valkey
):
    app_on_valkey(SYDNEY_VECTORS)
    transcript = []

    for question in (SYDNEY_AIRPORT, OPTIONS, LANDING, REVERSE):
        answer_through_the_app(lab, question, transcript)

    outcomes = [turn["calls"][0]["outcome"] for turn in transcript[1::2]]
    assert outcomes[0].startswith("miss, the cache holds no question yet, ")
    assert outcomes[1].startswith("hit, similarity 0.95, ")
    assert outcomes[2].startswith("miss, nearest stored question at similarity 0.73 (needs 0.90), ")
    assert outcomes[3].startswith("not reused, similarity 0.98 but the trip differs, ")
    assert [turn["content"] for turn in transcript[1::2]] == [
        "answer 1", "answer 1", "answer 2", "answer 3"
    ]
    assert lab.cache.DEFAULT_THRESHOLD == 0.90


def test_on_a_real_cluster_with_the_trip_check_off_the_opposite_trip_gets_the_wrong_answer(
    lab, app_on_valkey
):
    """The lab's unsafe teaching example, then the same question with the check back on."""
    app_on_valkey(SYDNEY_VECTORS)
    transcript = []
    answer_through_the_app(lab, SYDNEY_AIRPORT, transcript)

    lab.app.st.session_state[lab.app.TRIP_CHECK_KEY] = False
    unchecked_agent = answer_through_the_app(lab, REVERSE, transcript)
    lab.app.new_conversation()
    lab.app.st.session_state[lab.app.TRIP_CHECK_KEY] = True
    fresh = lab.app.st.session_state["transcript"]
    checked_agent = answer_through_the_app(lab, REVERSE, fresh)

    unchecked, checked = transcript[3], fresh[1]
    assert unchecked["calls"][0]["outcome"].startswith("hit, similarity 0.98, trip not checked, ")
    assert unchecked["content"] == transcript[1]["content"] == "answer 1"
    assert checked["calls"][0]["outcome"].startswith(
        "not reused, similarity 0.98 but the trip differs, "
    )
    assert checked["calls"][-1]["outcome"].endswith(", stored in the cache")
    assert checked_agent is not unchecked_agent
    assert texts(checked_agent.messages) == [REVERSE, checked["content"]]


def test_step_3_of_the_readme_starts_a_new_conversation_before_the_check_goes_back_on():
    step_3 = " ".join(
        (LAB_DIR / "README.md").read_text(encoding="utf-8").split("3. Start the chat app:")[1]
        .split()
    )
    wrong = step_3.index("`hit, similarity <n>, trip not checked, <t> ms`")
    back_on = step_3.index("turn the check back on")

    assert wrong < step_3.index("choose **New conversation**", wrong) < back_on


def test_the_captions_say_a_hit_skips_claude_and_new_wording_still_needs_titan(lab):
    readme = " ".join((LAB_DIR / "README.md").read_text(encoding="utf-8").split())

    assert "without the model" not in lab.app.CAPTION and "Claude" in lab.app.CAPTION
    assert "the model is not called" not in readme and "skips the model" not in readme
    assert "Claude is not called" in readme and "Titan still embeds the new wording" in readme


# --- the guards, with a scripted cache --------------------------------------------------------

def test_a_question_that_depends_on_the_conversation_skips_the_shared_cache(
    lab, live_labels, expander_labels
):
    cache = FakeCache(lab.hit, lookup_error=AssertionError("the cache was looked up"))

    outcome = run(lab, cache, question=FOOD_THERE)

    problem = '"there" depends on this conversation'
    assert outcome.text == "Take the train." and cache.stored == []
    assert outcome.calls[0]["result"] == {"skipped": problem}
    assert outcome.calls[0]["outcome"] == f"skipped, {problem}"
    assert outcome.calls[-1]["outcome"].endswith(
        ", not stored: the question skipped the shared cache"
    )
    assert "Checking the semantic cache" not in live_labels(outcome.box)
    assert live_labels(outcome.box)[0] == "Thinking"
    step = expander_labels(lab.app.st)[0][0]
    assert step == (
        f":gray[1] `semantic_cache` :gray[{streamlit_ui.escape(FOOD_THERE)}] "
        + streamlit_ui.badge("gray", f"skipped, {problem}")
    )
    lab.app.st.markdown.assert_any_call(streamlit_ui.escape(lab.app.SKIPPED_HELP))
    assert lab.app.SKIPPED_HELP.endswith(
        "The cache made no embedding for this question, and the answer is not stored."
    )
    assert "No embedding was made" not in lab.app.SKIPPED_HELP
    readme = " ".join((LAB_DIR / "README.md").read_text(encoding="utf-8").split())
    assert "The cache makes no embedding for it, and the answer is not stored." in readme
    assert "No embedding is made" not in readme


def test_after_a_turn_about_the_traveler_the_next_skips_the_lookup_and_the_store(lab):
    agent = FakeAgent()
    agent.messages = [said(VEGETARIAN), said("Noted.", "assistant")]
    cache = FakeCache(lab.far_miss, lookup_error=AssertionError("the cache was looked up"))

    outcome = run(lab, cache, agent)

    assert outcome.calls[0]["outcome"] == "skipped, an earlier turn was about you"
    assert outcome.calls[0]["result"] == {"skipped": "an earlier turn was about you"}
    assert cache.stored == []
    assert outcome.calls[-1]["outcome"].endswith(", not stored: an earlier turn was about you")


@pytest.mark.parametrize("question", [VEGETARIAN, "What food should I try there? I'm vegetarian."])
def test_a_turn_about_the_traveler_marks_the_conversation_until_a_new_one_starts(lab, question):
    cache = FakeCache(lab.far_miss)

    run(lab, cache, question=question)
    after = run(lab, FakeCache(lab.far_miss, lookup_error=AssertionError("looked up")))
    lab.app.new_conversation()
    fresh = run(lab, cache)

    assert after.calls[0]["outcome"] == "skipped, an earlier turn was about you"
    assert fresh.calls[0]["outcome"].startswith("miss, nearest stored question at similarity ")
    assert cache.stored == [(QUESTION, "Take the train.")]


@pytest.mark.parametrize("question", [FOOD_THERE, FOOD, "Is Tokyo cheaper than Seoul?"])
def test_a_turn_that_points_back_or_names_no_known_city_skips_the_cache_for_that_turn_only(
    lab, question
):
    skipped = run(lab, FakeCache(lab.far_miss, lookup_error=AssertionError("looked up")),
                  question=question)
    agent = FakeAgent()
    agent.messages = [said(question), said("Noted.", "assistant")]
    cache = FakeCache(lab.far_miss)

    after = run(lab, cache, agent)

    assert skipped.calls[0]["outcome"].startswith("skipped, ")
    assert after.calls[0]["outcome"].startswith("miss, nearest stored question at similarity ")
    assert cache.stored == [(QUESTION, "Take the train.")]


def test_a_failed_turn_about_the_traveler_does_not_mark_the_conversation(lab, monkeypatch):
    class Fails(FakeAgent):
        async def stream_async(self, question):
            raise RuntimeError("throttled")
            yield

    monkeypatch.setattr(streamlit_chat, "LiveAnswer", LabelsSeen)
    lab.app.st.session_state["cache"] = FakeCache(lab.far_miss)
    lab.app.ask(Fails(), VEGETARIAN, [])
    cache = FakeCache(lab.far_miss)

    outcome = run(lab, cache)

    assert outcome.calls[0]["outcome"].startswith("miss, nearest stored question at similarity ")
    assert cache.stored == [(QUESTION, "Take the train.")]


def test_tool_results_in_the_conversation_do_not_count_as_the_travelers_words(lab):
    agent = FakeAgent()
    agent.messages = [
        said(STORED),
        {"role": "user", "content": [{"toolResult": {"toolUseId": "1", "content": []}}]},
        said("Take the train.", "assistant"),
    ]
    cache = FakeCache(lab.far_miss)

    run(lab, cache, agent)

    assert lab.app.traveler_questions(agent.messages) == [STORED]
    assert cache.stored == [(QUESTION, "Take the train.")]


def opposite_trip(lab):
    """Return a lookup that found the stored question for the trip opposite to ``QUESTION``."""
    return lab.cache.LookupResult(True, 0.977, REVERSE, "Take the train to the airport.")


def test_a_hit_for_the_opposite_trip_is_not_reused_and_the_details_show_both_trips(
    lab, expander_labels
):
    cache = FakeCache(opposite_trip(lab))

    outcome = run(lab, cache)

    assert outcome.text == "Take the train."
    assert outcome.calls[0]["result"]["not_reused"] == "the trip differs"
    assert expander_labels(lab.app.st)[0][0].startswith(
        cache_label(":yellow-badge[not reused, similarity 0.98 but the trip differs, ")
    )
    lab.app.st.markdown.assert_any_call(streamlit_ui.escape(
        "Similarity alone would reuse the stored answer. The stored question goes from the city "
        "to Sydney Airport, and this one goes from the airport to Sydney city."
    ))
    assert cache.stored == [(QUESTION, "Take the train.")]


def test_with_the_trip_check_off_the_hit_is_reused_and_says_so(lab, expander_labels):
    lab.app.st.session_state[lab.app.TRIP_CHECK_KEY] = False

    outcome = run(lab, FakeCache(opposite_trip(lab)))

    assert outcome.text == "Take the train to the airport." and outcome.agent.questions == []
    assert expander_labels(lab.app.st)[0][0].startswith(
        cache_label(":green-badge[hit, similarity 0.98, trip not checked, ")
    )


@pytest.mark.parametrize(("question", "trip_check", "quoted"), [
    (FOOD_THERE, True, 'skipped, "there" depends on this conversation'),
    (
        "I'm vegetarian, what should I eat in Sydney?",
        True,
        'skipped, "I\'m" says something about you',
    ),
    (FOOD, True, "skipped, no city from the travel knowledge is named"),
    (QUESTION, True, "not reused, similarity <n> but the trip differs, <t> ms"),
    (
        "Once I land in Sydney, how do I get downtown?",
        True,
        "not reused, similarity <n> but one question names no trip, <t> ms",
    ),
    (QUESTION, False, "hit, similarity <n>, trip not checked, <t> ms"),
    (STORED, True, "skipped, an earlier turn was about you"),
], ids=[
    "back reference", "about you", "no city", "other trip", "one trip", "trip not checked",
    "earlier turn",
])
def test_step_3_of_the_readme_quotes_each_guarded_outcome(lab, question, trip_check, quoted):
    lab.app.st.session_state[lab.app.TRIP_CHECK_KEY] = trip_check
    earlier = [VEGETARIAN] if quoted.endswith("an earlier turn was about you") else []
    kept_out = lab.app.conversation_problem(question, earlier)
    _, cache_call = lab.app.shared_answer(
        FakeCache(opposite_trip(lab)), question, MagicMock(), kept_out
    )
    shown = re.sub(r"\d+ ms$", "<t> ms", cache_call["outcome"])
    step_3 = " ".join(
        (LAB_DIR / "README.md").read_text(encoding="utf-8").split("3. Start the chat app:")[1]
        .split()
    )

    assert re.sub(r"similarity 0\.\d\d\b", "similarity <n>", shown) == quoted
    assert f"`{quoted}`" in step_3


def test_the_sidebar_offers_the_trip_check_on_by_default_and_names_both_model_calls(
    lab, monkeypatch, shown_captions
):
    monkeypatch.delenv("VALKEY_HOST", raising=False)
    lab.app.st.button.return_value = False

    lab.app.main()

    st = lab.app.st
    st.toggle.assert_called_once_with(
        "Check the trip before reusing directions", value=True, key=lab.app.TRIP_CHECK_KEY
    )
    captions = shown_captions(st)
    assert lab.app.CACHE_HELP in captions and lab.app.TRIP_CHECK_HELP in captions
    assert "Titan embeds each question" in lab.app.CACHE_HELP
    assert "skips Claude" in lab.app.CACHE_HELP
    assert "unsafe teaching example" in lab.app.TRIP_CHECK_HELP


def test_while_valkey_is_down_a_question_that_skips_the_cache_never_reaches_it(
    lab, monkeypatch, flaky_cluster_client, endpoint
):
    looked_up = []

    class Recording(ExactCache):
        def lookup(self, question):
            looked_up.append(question)
            return super().lookup(question)

    client = flaky_cluster_client
    monkeypatch.setattr(lab.app, "valkey_client", lambda: client)
    monkeypatch.setattr(lab.app, "SemanticCache", lambda c: Recording(c, lab.cache.LookupResult))
    monkeypatch.setattr(sys.modules["agent"], "agent_model", lambda model_id: AnsweringModel())
    transcript = []

    answer_through_the_app(lab, SYDNEY, transcript)
    client.down = True
    answer_through_the_app(lab, FOOD_THERE, transcript)
    failed = lab.app.st.error.call_args.args[0]
    step = lab.app.st.expander.call_args.args[0]
    client.down = False
    answer_through_the_app(lab, FOOD_THERE, transcript)

    assert looked_up == [SYDNEY]
    assert step.endswith(
        streamlit_ui.badge("gray", 'skipped, "there" depends on this conversation')
    )
    assert failed.startswith(
        f"The answer failed: the app lost its connection to Valkey at {endpoint} "
    )
    assert [turn["content"] for turn in transcript] == [SYDNEY, "answer 1", FOOD_THERE, "answer 2"]


LONGEST_MS = 9999


@pytest.mark.parametrize("found", ["empty_miss", "far_miss", "hit"])
def test_every_cache_label_fits_the_badge_at_four_digit_milliseconds(lab, monkeypatch, found):
    monkeypatch.setattr(lab.app, "_milliseconds", lambda started: LONGEST_MS)
    outcomes = [lab.app.check_cache(FakeCache(getattr(lab, found)), QUESTION)[1]["outcome"]]
    for trip_check in (True, False):
        found_trip = FakeCache(lab.cache.LookupResult(True, 0.977, REVERSE, "Take the train."))
        _, cache_call = lab.app.check_cache(found_trip, QUESTION, trip_check=trip_check)
        outcomes.append(cache_call["outcome"])
    landing = lab.cache.LookupResult(True, 0.977, STORED, "Take the train.")
    outcomes.append(lab.app.check_cache(FakeCache(landing), LANDING)[1]["outcome"])

    assert all(str(LONGEST_MS) in outcome for outcome in outcomes)
    assert [outcome for outcome in outcomes if len(outcome) > streamlit_ui.LABEL_CHARS] == []


@pytest.mark.parametrize("question", [FOOD_THERE, FOOD, VEGETARIAN, STORED])
def test_every_skipped_label_and_its_store_outcome_fit_the_badge(lab, question):
    earlier = [VEGETARIAN] if question == STORED else []
    kept_out = lab.app.conversation_problem(question, earlier)
    _, cache_call = lab.app.shared_answer(FakeCache(lab.hit), question, MagicMock(), kept_out)
    stored = lab.app.store_answer(FakeCache(lab.hit), question, "answer", [], withheld=kept_out)

    assert len(cache_call["outcome"]) <= streamlit_ui.LABEL_CHARS
    assert len(f"answered in 99.9 s, {stored}") <= streamlit_ui.LABEL_CHARS


PERSONAL_IN_STEP_3 = "I'm vegetarian. What food should I try in Sydney?"


def test_step_3_of_the_readme_asks_the_question_about_you_last(lab):
    """A question that points back skips its own turn; one about you keeps the rest out."""
    step_3 = " ".join(
        (LAB_DIR / "README.md").read_text(encoding="utf-8").split("3. Start the chat app:")[1]
        .split("### If Valkey stops answering")[0].split()
    )
    order = [f'"{FOOD_THERE}"', f'"{FOOD_IN_SYDNEY}"', f'"{PERSONAL_IN_STEP_3}"', f'"{SYDNEY}"']

    positions = [step_3.find(quoted) for quoted in order]
    assert -1 not in positions and positions == sorted(positions), positions
    assert "skips the shared cache for that turn only" in step_3
    assert "The next question that names a city uses the cache again" in step_3
    assert "Ask it last" in step_3
    assert lab.app.shared_cache_problem(FOOD_THERE) and not lab.app.about_you(FOOD_THERE)
    assert lab.app.shared_cache_problem(FOOD_IN_SYDNEY) is None
    assert lab.app.about_you(PERSONAL_IN_STEP_3)
    assert lab.app.conversation_problem(SYDNEY, [PERSONAL_IN_STEP_3]) == (
        "an earlier turn was about you"
    )


def test_the_readme_examples_of_questions_that_do_not_count_behave_as_it_says(lab):
    shares = " ".join(
        (LAB_DIR / "README.md").read_text(encoding="utf-8").split("### What the app shares")[1]
        .split()
    )

    assert '"Do I need a visa for Tokyo?" is a question, not a statement' in shares
    assert lab.app.shared_cache_problem("Do I need a visa for Tokyo?") is None
    assert "The check does not compare how you travel" in shares


def test_a_hit_about_food_in_another_city_reaches_the_agent(lab):
    stored = lab.cache.LookupResult(True, 0.99, "What food is Sydney known for?", "Sydney food.")
    outcome = run(lab, FakeCache(stored), question="What food is Tokyo known for?")
    assert outcome.calls[0]["result"]["not_reused"] == "the cities differ"
    assert outcome.agent.questions == ["What food is Tokyo known for?"]
    lab.app.st.markdown.assert_any_call(
        "The questions name different cities. The agent will answer this one."
    )
