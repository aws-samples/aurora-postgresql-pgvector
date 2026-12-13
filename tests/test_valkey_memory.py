"""Tests for lab 5's Valkey session repository and the agent that uses it, on fakeredis."""

import copy
import json
import sys

import pytest
from botocore.exceptions import ClientError
from strands import tool
from strands.models import Model
from strands.types.exceptions import EventLoopException, SessionException
from strands.types.session import Session, SessionAgent, SessionMessage, SessionType
from valkey.exceptions import ValkeyClusterException

from workshop_common import valkey_connection, valkey_memory
from workshop_common.pins import CLAUDE_HAIKU

LAB = "05-valkey-cache-memory"
DAY_SECONDS = 24 * 60 * 60

TOOL_USE = {"toolUseId": "t1", "name": "search_travel_knowledge", "input": {"query": "Sydney"}}
TOOL_RESULT = {
    "toolUseId": "t1",
    "status": "success",
    "content": [{"text": json.dumps({"results": [{"id": 1}]})}, {"json": {"n": 1}}],
}
TOOL_TURN = [
    {"role": "user", "content": [{"text": "Tell me about Sydney"}]},
    {"role": "assistant", "content": [{"text": "Let me look."}, {"toolUse": TOOL_USE}]},
    {"role": "user", "content": [{"toolResult": TOOL_RESULT}]},
    {"role": "assistant", "content": [{"text": "Sydney has thermal spas."}]},
]


@pytest.fixture
def client(cluster_like_client):
    return cluster_like_client


@pytest.fixture
def memory():
    return valkey_memory


@pytest.fixture
def repository(memory, client):
    return memory.ValkeySessionRepository(client)


def make_session(session_id="s1"):
    return Session(session_id=session_id, session_type=SessionType.AGENT)


def make_agent(agent_id="travel-agent"):
    return SessionAgent(agent_id=agent_id, state={"k": "v"}, conversation_manager_state={})


def test_a_session_round_trips_and_an_unknown_one_reads_as_none(repository):
    session = make_session()

    assert repository.create_session(session) == session
    assert repository.read_session("s1") == session
    assert repository.read_session("missing") is None


def test_creating_a_session_twice_fails_without_overwriting_it(repository):
    repository.create_session(make_session())

    with pytest.raises(SessionException, match="Session s1 already exists"):
        repository.create_session(make_session())


def test_an_agent_round_trips_and_an_unknown_one_reads_as_none(repository):
    repository.create_session(make_session())
    agent = make_agent()

    repository.create_agent("s1", agent)

    assert repository.read_agent("s1", "travel-agent") == agent
    assert repository.read_agent("s1", "other") is None


def test_updating_an_agent_keeps_its_creation_time(repository):
    repository.create_session(make_session())
    original = make_agent()
    repository.create_agent("s1", original)
    changed = make_agent()
    changed.state = {"k": "new"}
    changed.created_at = "2000-01-01T00:00:00+00:00"

    repository.update_agent("s1", changed)

    stored = repository.read_agent("s1", "travel-agent")
    assert stored.state == {"k": "new"}
    assert stored.created_at == original.created_at


def test_updating_an_agent_that_does_not_exist_fails(repository):
    with pytest.raises(SessionException, match="Agent travel-agent in session s1 does not exist"):
        repository.update_agent("s1", make_agent())


def store_conversation(repository, messages=TOOL_TURN):
    repository.create_session(make_session())
    repository.create_agent("s1", make_agent())
    for index, message in enumerate(messages):
        repository.create_message(
            "s1", "travel-agent", SessionMessage.from_message(copy.deepcopy(message), index)
        )


def test_a_tool_use_conversation_comes_back_in_order_with_identical_content(repository):
    store_conversation(repository)

    listed = repository.list_messages("s1", "travel-agent")

    assert [item.message_id for item in listed] == [0, 1, 2, 3]
    assert [item.to_message() for item in listed] == TOOL_TURN
    assert repository.read_message("s1", "travel-agent", 1).message == TOOL_TURN[1]


def test_more_than_ten_messages_stay_in_numeric_order(repository):
    texts = [{"role": "user" if n % 2 == 0 else "assistant", "content": [{"text": str(n)}]}
             for n in range(12)]
    store_conversation(repository, texts)

    listed = repository.list_messages("s1", "travel-agent")

    assert [item.message_id for item in listed] == list(range(12))


def test_list_messages_pages_by_offset_and_limit(repository):
    store_conversation(repository)

    page = repository.list_messages("s1", "travel-agent", limit=2, offset=1)
    tail = repository.list_messages("s1", "travel-agent", offset=3)

    assert [item.message_id for item in page] == [1, 2]
    assert [item.message_id for item in tail] == [3]
    assert repository.list_messages("s1", "travel-agent", limit=2, offset=9) == []


def test_bytes_in_a_message_survive_the_json_round_trip(repository):
    picture = {"format": "png", "source": {"bytes": b"\x89P"}}
    image = {"role": "user", "content": [{"image": picture}]}
    store_conversation(repository, [image])

    assert repository.read_message("s1", "travel-agent", 0).message == image


def test_a_missing_message_reads_as_none(repository):
    store_conversation(repository)

    assert repository.read_message("s1", "travel-agent", 99) is None


def test_redacting_a_message_keeps_its_creation_time_and_replaces_its_content(repository):
    store_conversation(repository)
    original = repository.read_message("s1", "travel-agent", 3)
    redacted = SessionMessage.from_dict(original.to_dict())
    redacted.redact_message = {"role": "assistant", "content": [{"text": "[redacted]"}]}
    redacted.created_at = "2000-01-01T00:00:00+00:00"

    repository.update_message("s1", "travel-agent", redacted)

    stored = repository.read_message("s1", "travel-agent", 3)
    assert stored.to_message()["content"] == [{"text": "[redacted]"}]
    assert stored.created_at == original.created_at


def test_updating_a_message_that_does_not_exist_fails(repository):
    store_conversation(repository)

    with pytest.raises(SessionException, match="Message 9 does not exist"):
        repository.update_message(
            "s1", "travel-agent", SessionMessage.from_message(TOOL_TURN[0], 9)
        )


def test_listing_the_messages_of_an_unknown_agent_fails(repository):
    with pytest.raises(SessionException, match="Agent travel-agent in session s1 does not exist"):
        repository.list_messages("s1", "travel-agent")


def test_the_keys_follow_the_documented_layout_and_expire_after_24_hours(repository, client):
    store_conversation(repository)

    keys = {key.decode() for key in client.keys("*")}

    prefix = "session:s1:agent:travel-agent"
    assert keys == {
        "session:s1",
        prefix,
        f"{prefix}:messages",
        *(f"{prefix}:message:{n}" for n in range(4)),
    }
    for key in keys:
        assert 0 < client.ttl(key) <= DAY_SECONDS


def test_a_new_message_renews_the_expiry_of_the_whole_conversation(repository, client):
    store_conversation(repository)
    client.expire("session:s1:agent:travel-agent:message:0", 60)

    repository.create_message(
        "s1", "travel-agent", SessionMessage.from_message(TOOL_TURN[0], 4)
    )

    assert client.ttl("session:s1:agent:travel-agent:message:0") > DAY_SECONDS - 60


@pytest.mark.parametrize("bad", ["a:b", "a b", "", "a*"])
def test_an_id_that_could_collide_with_another_key_is_rejected(repository, bad):
    with pytest.raises(ValueError, match="session_id"):
        repository.read_session(bad)
    with pytest.raises(ValueError, match="agent_id"):
        repository.read_agent("s1", bad)


def test_the_repository_and_session_manager_are_the_strands_types(memory, repository):
    from strands.session import RepositorySessionManager, SessionRepository

    manager = RepositorySessionManager(session_id="s1", session_repository=repository)

    assert isinstance(repository, SessionRepository)
    assert manager.session.session_id == "s1"


class ScriptedModel(Model):
    """A model that plays back scripted turns and records the messages it was sent."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.requests = []

    def update_config(self, **model_config):
        return None

    def get_config(self):
        return {}

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        raise NotImplementedError
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.requests.append(copy.deepcopy(messages))
        for event in self.turns.pop(0):
            yield event


def text_turn(text):
    return [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockStart": {"start": {}}},
        {"contentBlockDelta": {"delta": {"text": text}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "end_turn"}},
    ]


def tool_turn(tool_use):
    return [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockStart": {"start": {"toolUse": {
            "toolUseId": tool_use["toolUseId"], "name": tool_use["name"]}}}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(tool_use["input"])}}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "tool_use"}},
    ]


@tool
def search_travel_knowledge(query: str, k: int = 5) -> dict:
    """Stand-in for the lab's knowledge base search."""
    return {"results": [{"id": 1, "content": f"about {query}"}]}


@pytest.fixture
def lab_agent(load_lab_module, monkeypatch):
    module = load_lab_module(LAB, "agent")
    monkeypatch.setattr(module, "search_travel_knowledge", search_travel_knowledge)
    return module


def role_and_content(messages):
    """Drop the bookkeeping Strands adds to saved messages (tracking ID, usage metadata)."""
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def use_model(lab_agent, monkeypatch, *turns):
    model = ScriptedModel(turns)
    monkeypatch.setattr(lab_agent, "agent_model", lambda model_id: model)
    return model


def test_the_agent_uses_haiku_with_the_search_tool_and_a_fixed_agent_id(
    lab_agent, client, monkeypatch
):
    from workshop_common.pins import CLAUDE_HAIKU

    chosen = []
    model = ScriptedModel([])
    monkeypatch.setattr(lab_agent, "agent_model", lambda model_id: chosen.append(model_id) or model)

    agent = lab_agent.build_agent("s1", client=client)

    assert chosen == [CLAUDE_HAIKU]
    assert agent.tool_names == ["search_travel_knowledge"]
    assert agent.agent_id == "travel-agent"


def test_a_tool_use_turn_is_saved_and_a_new_agent_in_the_same_session_sees_it(
    lab_agent, client, monkeypatch
):
    model = use_model(
        lab_agent, monkeypatch,
        tool_turn(TOOL_USE), text_turn("Sydney has thermal spas."), text_turn("It is warm."),
    )
    first = lab_agent.build_agent("s1", client=client)
    first("Tell me about Sydney")
    saved = copy.deepcopy(first.messages)

    second = lab_agent.build_agent("s1", client=client)

    assert [message["role"] for message in saved] == ["user", "assistant", "user", "assistant"]
    assert "toolUse" in saved[1]["content"][-1] and "toolResult" in saved[2]["content"][0]
    assert second.messages == saved
    second("And the weather?")
    sent = role_and_content(model.requests[-1])
    assert sent[:4] == role_and_content(saved)
    assert sent[-1]["content"] == [{"text": "And the weather?"}]


def test_a_different_session_starts_empty(lab_agent, client, monkeypatch):
    use_model(lab_agent, monkeypatch, text_turn("Hello."))
    lab_agent.build_agent("s1", client=client)("Hi")

    other = lab_agent.build_agent("s2", client=client)

    assert other.messages == []


# --- a conversation with a message missing ----------------------------------------------------

def test_listing_a_conversation_with_a_missing_message_names_the_gap(repository, client):
    store_conversation(repository)
    client.delete("session:s1:agent:travel-agent:message:2")

    with pytest.raises(SessionException, match=r"Message 2 of agent travel-agent in session s1"):
        repository.list_messages("s1", "travel-agent")


def test_a_page_that_misses_the_gap_still_lists(repository, client):
    store_conversation(repository)
    client.delete("session:s1:agent:travel-agent:message:3")

    page = repository.list_messages("s1", "travel-agent", limit=2)

    assert [item.message_id for item in page] == [0, 1]


# --- the same repository on a real cluster-mode Valkey (CI only) ------------------------------

def test_on_a_real_cluster_a_tool_use_conversation_round_trips_in_order(memory, valkey_server):
    repository = memory.ValkeySessionRepository(valkey_server)
    turns = TOOL_TURN * 3
    store_conversation(repository, turns)

    listed = repository.list_messages("s1", "travel-agent")

    assert [item.message_id for item in listed] == list(range(12))
    assert [item.to_message() for item in listed] == turns
    page = repository.list_messages("s1", "travel-agent", limit=2, offset=10)
    assert [item.message_id for item in page] == [10, 11]


def test_on_a_real_cluster_every_key_of_a_conversation_expires_within_a_day(memory, valkey_server):
    repository = memory.ValkeySessionRepository(valkey_server, ttl_seconds=600)
    store_conversation(repository)

    keys = list(valkey_server.scan_iter(match="session:s1*"))

    assert len(keys) == 7
    assert all(0 < valkey_server.ttl(key) <= 600 for key in keys)


def test_on_a_real_cluster_a_missing_message_is_an_error(memory, valkey_server):
    repository = memory.ValkeySessionRepository(valkey_server)
    store_conversation(repository)
    valkey_server.delete("session:s1:agent:travel-agent:message:1")

    with pytest.raises(SessionException, match="Message 1 of agent"):
        repository.list_messages("s1", "travel-agent")


def test_on_a_real_cluster_a_new_agent_in_the_same_session_sees_the_tool_turn(
    lab_agent, valkey_server, monkeypatch
):
    use_model(
        lab_agent, monkeypatch,
        tool_turn(TOOL_USE), text_turn("Sydney has thermal spas."), text_turn("It is warm."),
    )
    first = lab_agent.build_agent("s1", client=valkey_server)
    first("Tell me about Sydney")
    saved = copy.deepcopy(first.messages)

    second = lab_agent.build_agent("s1", client=valkey_server)

    assert second.messages == saved
    assert "toolUse" in saved[1]["content"][-1] and "toolResult" in saved[2]["content"][0]


# --- the cluster client and the command line --------------------------------------------------

@pytest.fixture
def recorded_cluster(lab_agent, monkeypatch):
    """Replace ``ValkeyCluster`` with a recorder, so no server is needed."""
    made = []
    monkeypatch.setattr(
        valkey_connection, "ValkeyCluster", lambda **kwargs: made.append(kwargs) or "c"
    )
    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    monkeypatch.delenv("VALKEY_PORT", raising=False)
    return made


def test_the_client_is_a_cluster_client_with_tls_and_both_timeouts(lab_agent, recorded_cluster):
    assert lab_agent.valkey_client() == "c"

    assert recorded_cluster == [{
        "host": "cache.example", "port": 6379, "ssl": True,
        "socket_connect_timeout": 5, "socket_timeout": 10,
    }]


def test_only_the_keyword_turns_tls_off_not_the_environment(
    lab_agent, recorded_cluster, monkeypatch
):
    monkeypatch.setenv("VALKEY_TLS", "false")
    monkeypatch.setenv("VALKEY_PORT", "6380")

    lab_agent.valkey_client()
    lab_agent.valkey_client(tls=False)

    calls = [(call["ssl"], call["port"]) for call in recorded_cluster]
    assert calls == [(True, 6380), (False, 6380)]


def test_a_missing_valkey_host_is_an_error_with_its_fix(lab_agent, monkeypatch):
    monkeypatch.delenv("VALKEY_HOST", raising=False)

    with pytest.raises(RuntimeError, match="VALKEY_HOST is not set"):
        lab_agent.valkey_client()


def test_a_turn_that_ends_on_an_unanswered_tool_use_prints_no_result(
    lab_agent, monkeypatch, capsys
):
    class StoppedAgent:
        messages = []

        def __call__(self, question):
            self.messages.append({"role": "assistant", "content": [{"toolUse": TOOL_USE}]})
            return "stopped"

    monkeypatch.setattr(lab_agent, "build_agent", lambda session: StoppedAgent())
    monkeypatch.setattr(sys, "argv", ["agent.py", "Tell me about Sydney"])

    lab_agent.main()

    printed = capsys.readouterr().out
    assert 'tool: search_travel_knowledge({"query": "Sydney"}) -> no result' in printed


def test_the_command_line_streams_the_answer_then_lists_the_tool_calls(
    lab_agent, monkeypatch, capsys, command_line_agent, one_tool_call
):
    found = '{"results": [{"title": "Airport Link"}]}'
    added = one_tool_call("search_travel_knowledge", {"query": "airport"}, found)
    agent = command_line_agent(added, "Take the train.")
    monkeypatch.setattr(lab_agent, "build_agent", lambda session: agent)
    monkeypatch.setattr(sys, "argv", ["agent.py", "--session", "trip", "Airport to city?"])

    lab_agent.main()

    assert capsys.readouterr().out.splitlines() == [
        "session trip: 0 earlier messages restored",
        "Take the train.",
        "",
        'tool: search_travel_knowledge({"query": "airport"}) -> 1 result',
    ]


# --- the command line while Valkey does not answer --------------------------------------------

def run_command_line(lab_agent, monkeypatch, question):
    monkeypatch.setattr(sys, "argv", ["agent.py", "--session", "trip", question])
    lab_agent.main()


@pytest.fixture
def flaky_valkey(lab_agent, flaky_cluster_client, monkeypatch):
    """Give the command line a fake cluster at ``cache.example:6379`` that can stop answering."""
    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    monkeypatch.delenv("VALKEY_PORT", raising=False)
    monkeypatch.setattr(lab_agent, "valkey_client", lambda: flaky_cluster_client)
    return flaky_cluster_client


def test_while_valkey_is_down_the_command_stops_with_the_endpoint_and_the_next_run_continues(
    lab_agent, flaky_valkey, monkeypatch, capsys
):
    use_model(lab_agent, monkeypatch, text_turn("Sydney has thermal spas."), text_turn("By ferry."))
    run_command_line(lab_agent, monkeypatch, "Tell me about Sydney")

    flaky_valkey.down = True
    with pytest.raises(SystemExit) as stopped:
        run_command_line(lab_agent, monkeypatch, "And how do I get around?")
    flaky_valkey.down = False
    run_command_line(lab_agent, monkeypatch, "And how do I get around?")

    assert stopped.value.code == 3
    printed = capsys.readouterr()
    reason = flaky_valkey.REASON
    assert printed.err.startswith(f"Could not reach Valkey at cache.example:6379: {reason}. ")
    assert "reachable node" not in printed.err and "VALKEY_HOST" in printed.err
    assert "allows TCP 6379 and 6380 from that host" in printed.err
    assert "Traceback" not in printed.err
    assert "session trip: 2 earlier messages restored" in printed.out
    assert printed.out.rstrip().endswith("By ferry.")


def test_valkey_failing_during_the_turn_stops_the_command_with_the_endpoint(
    lab_agent, flaky_valkey, monkeypatch, capsys
):
    class LosesValkey(ScriptedModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            flaky_valkey.down = True
            async for event in super().stream(messages, tool_specs, system_prompt, **kwargs):
                yield event

    model = LosesValkey([text_turn("Sydney has thermal spas.")])
    monkeypatch.setattr(lab_agent, "agent_model", lambda model_id: model)

    with pytest.raises(SystemExit) as stopped:
        run_command_line(lab_agent, monkeypatch, "Tell me about Sydney")

    assert stopped.value.code == 3
    assert capsys.readouterr().err.startswith("Could not reach Valkey at cache.example:6379: ")


def test_a_failure_that_is_not_from_valkey_is_raised_as_it_is(lab_agent, flaky_valkey, monkeypatch):
    def refuse(*args, **options):
        raise ValueError("not a Valkey error")

    class BreaksTheStore(ScriptedModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            monkeypatch.setattr(flaky_valkey, "execute_command", refuse)
            async for event in super().stream(messages, tool_specs, system_prompt, **kwargs):
                yield event

    model = BreaksTheStore([text_turn("Sydney has thermal spas.")])
    monkeypatch.setattr(lab_agent, "agent_model", lambda model_id: model)

    with pytest.raises(EventLoopException, match="not a Valkey error") as raised:
        run_command_line(lab_agent, monkeypatch, "Tell me about Sydney")

    assert isinstance(raised.value.__cause__, ValueError)


def test_a_missing_valkey_host_stops_the_command_with_its_fix_and_code_2(
    lab_agent, monkeypatch, capsys
):
    monkeypatch.delenv("VALKEY_HOST", raising=False)

    with pytest.raises(SystemExit) as stopped:
        run_command_line(lab_agent, monkeypatch, "Tell me about Sydney")

    assert stopped.value.code == 2
    assert capsys.readouterr().err == (
        "VALKEY_HOST is not set. Set it to the cache endpoint from Lab 5, task 1: in the terminal "
        "that started this command or app, stop it, run `export VALKEY_HOST=<endpoint>`, then "
        "start it again.\n"
    )


@pytest.mark.parametrize("port", ["abc", "70000", ""])
def test_an_invalid_valkey_port_stops_the_command_with_its_fix_and_code_2(
    lab_agent, monkeypatch, capsys, port
):
    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    monkeypatch.setenv("VALKEY_PORT", port)

    with pytest.raises(SystemExit) as stopped:
        run_command_line(lab_agent, monkeypatch, "Tell me about Sydney")

    assert stopped.value.code == 2
    assert capsys.readouterr().err == (
        f"VALKEY_PORT is '{port}', which is not a port number. Set it to the cache's port: "
        "in the terminal that started this command or app, stop it, run "
        "`export VALKEY_PORT=6379`, then start it again.\n"
    )


def test_a_missing_question_is_a_usage_error_with_code_2(lab_agent, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["agent.py", "--session", "trip"])

    with pytest.raises(SystemExit) as stopped:
        lab_agent.main()

    assert stopped.value.code == 2
    assert "the following arguments are required: question" in capsys.readouterr().err


def test_a_saved_conversation_that_cannot_be_loaded_stops_the_command_with_code_4(
    lab_agent, flaky_valkey, monkeypatch, capsys
):
    use_model(lab_agent, monkeypatch, text_turn("Sydney has thermal spas."))
    run_command_line(lab_agent, monkeypatch, "Tell me about Sydney")
    flaky_valkey.delete("session:trip:agent:travel-agent:message:1")

    with pytest.raises(SystemExit) as stopped:
        run_command_line(lab_agent, monkeypatch, "And how do I get around?")

    assert stopped.value.code == 4
    assert capsys.readouterr().err == (
        "The saved conversation cannot be loaded: Message 1 of agent travel-agent in session "
        "trip is missing (expired or deleted). Run the command with another --session to start "
        "a new conversation.\n"
    )


def test_a_session_error_caused_by_valkey_is_reported_as_a_valkey_failure(
    lab_agent, monkeypatch, capsys
):
    def build_agent(session_id):
        raise SessionException("cannot read the session") from ValkeyClusterException(
            "No targets were found to execute GET command on"
        )

    monkeypatch.setenv("VALKEY_HOST", "cache.example")
    monkeypatch.setattr(lab_agent, "build_agent", build_agent)

    with pytest.raises(SystemExit) as stopped:
        run_command_line(lab_agent, monkeypatch, "Tell me about Sydney")

    assert stopped.value.code == 3
    assert capsys.readouterr().err.startswith("Could not reach Valkey at cache.example:")


def test_a_runtime_error_that_is_not_a_missing_setting_is_raised_as_it_is(lab_agent, monkeypatch):
    def build_agent(session_id):
        raise RuntimeError("not a setting")

    monkeypatch.setattr(lab_agent, "build_agent", build_agent)

    with pytest.raises(RuntimeError, match="not a setting"):
        run_command_line(lab_agent, monkeypatch, "Tell me about Sydney")


def model_access_refused():
    return ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "No access to the model."}},
        "ConverseStream",
    )


def test_a_refused_model_stops_the_command_with_the_bedrock_fix_and_code_1(
    lab_agent, flaky_valkey, monkeypatch, bedrock_playing, capsys
):
    monkeypatch.setattr(
        lab_agent,
        "agent_model",
        lambda model_id: bedrock_playing(model_access_refused(), model_id=model_id),
    )

    with pytest.raises(SystemExit) as stopped:
        run_command_line(lab_agent, monkeypatch, "Tell me about Sydney")

    assert stopped.value.code == 1
    assert capsys.readouterr().err == (
        f"Amazon Bedrock in us-west-2 refused the call to {CLAUDE_HAIKU}: the AWS identity in use "
        "is not allowed to call it, or its credentials have expired (AccessDeniedException: No "
        f"access to the model). Fix: Allow the IAM role or user in use to invoke {CLAUDE_HAIKU} in "
        "us-west-2, then try again. If it uses temporary credentials, they may have expired. On "
        "the workshop box, the instance role supplies the credentials: in the terminal that "
        "started this command or app, stop it, run `unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY "
        "AWS_SESSION_TOKEN AWS_PROFILE`, then start it again. On your own computer, refresh your "
        "AWS credentials, then start it again the same way.\n"
    )


# --- the command line keeps memory apart from the app's shared cache --------------------------

def test_the_command_line_memory_exercise_never_touches_the_semantic_cache(
    lab_agent, monkeypatch, capsys, valkey_server
):
    use_model(
        lab_agent, monkeypatch, text_turn("Sydney has thermal spas."), text_turn("Dumplings.")
    )
    monkeypatch.setattr(lab_agent, "valkey_client", lambda: valkey_server)
    sent = []
    original = valkey_server.execute_command

    def record(*args, **options):
        sent.append(str(args[0]))
        return original(*args, **options)

    monkeypatch.setattr(valkey_server, "execute_command", record)

    for question in ("What is Sydney known for?", "What food should I try there?"):
        monkeypatch.setattr(sys, "argv", ["agent.py", "--session", "trip", question])
        lab_agent.main()

    assert "session trip: 2 earlier messages restored" in capsys.readouterr().out
    assert not any(name.upper().startswith("FT.") for name in sent)
    assert list(valkey_server.scan_iter("cache:*")) == []
    assert valkey_server.execute_command("FT._LIST") == []
    assert "cache" not in vars(lab_agent) and "SemanticCache" not in vars(lab_agent)
