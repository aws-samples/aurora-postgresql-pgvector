"""Tests for lab 5's semantic cache.

The search behavior needs a Valkey with the search module in cluster mode, so those tests run
against ``VALKEY_HOST`` through the lab's ``ValkeyCluster`` client (CI starts a
``valkey/valkey-bundle`` container as a single-node cluster) and skip when it is unset. The
tests that use a recording client run anywhere.
"""

import re
import time
from pathlib import Path

import fakeredis
import numpy as np
import pytest
from valkey import Valkey
from valkey.cluster import ValkeyCluster
from valkey.exceptions import ResponseError

LAB = "05-valkey-cache-memory"
LAB_DIR = Path(__file__).resolve().parent.parent / LAB
DIMENSIONS = 1024
INDEX = "semantic_cache"

QUESTION = "How do I get from the airport to Sydney city?"
PARAPHRASE = "What is the best way to travel from Sydney airport into the city?"
UNRELATED = "Which wines should I try in the Barossa Valley?"
FAINTLY_RELATED = "Is Sydney airport busy?"


def mixed(similarity: float, axis: int = 1) -> list[float]:
    """Return a unit vector whose cosine similarity to axis 0 is ``similarity``."""
    vector = np.zeros(DIMENSIONS, dtype=np.float32)
    vector[0] = similarity
    vector[axis] = np.sqrt(1 - similarity**2)
    return vector.tolist()


VECTORS = {
    QUESTION: mixed(1.0),
    PARAPHRASE: mixed(0.97),
    FAINTLY_RELATED: mixed(0.85),
    UNRELATED: mixed(0.0, axis=7),
}


@pytest.fixture
def cache_module(load_lab_module, monkeypatch):
    monkeypatch.syspath_prepend(str(LAB_DIR))
    module = load_lab_module(LAB, "cache")
    monkeypatch.setattr(module, "embed", VECTORS.__getitem__)
    return module


class ScriptedSearchClient(fakeredis.FakeValkey):
    """A fakeredis client whose ``FT.*`` commands are scripted and recorded."""

    def __init__(self, *, index_exists=False, search_reply=None):
        super().__init__()
        self.index_exists = index_exists
        self.search_reply = search_reply if search_reply is not None else [0]
        self.search_commands = []

    def pipeline(self, transaction=True, shard_hint=None):
        """Refuse transactions: search does not promise read-after-write inside MULTI/EXEC."""
        if transaction:
            raise ResponseError("this test client has no transactions")
        return super().pipeline(transaction=False, shard_hint=shard_hint)

    def execute_command(self, *args, **options):
        name = str(args[0])
        if not name.startswith("FT."):
            return super().execute_command(*args, **options)
        self.search_commands.append(args)
        if name == "FT.INFO" and not self.index_exists:
            raise ResponseError(f"Index with name '{INDEX}' not found in database 0")
        if name == "FT.CREATE":
            self.index_exists = True
        if name == "FT.SEARCH":
            return self.search_reply
        return "OK"


def search_reply(key, question, answer, distance):
    fields = [b"question", question.encode(), b"answer", answer.encode(),
              b"distance", str(distance).encode()]
    return [1, key.encode(), fields]


def test_the_index_is_created_with_the_documented_schema(cache_module):
    client = ScriptedSearchClient()

    cache_module.SemanticCache(client)

    create = [command for command in client.search_commands if command[0] == "FT.CREATE"]
    assert create == [(
        "FT.CREATE", INDEX, "ON", "HASH", "PREFIX", "1", "cache:", "SCHEMA",
        "question", "TEXT",
        "embedding", "VECTOR", "HNSW", "6", "TYPE", "FLOAT32", "DIM", "1024",
        "DISTANCE_METRIC", "COSINE",
    )]


def test_the_answer_is_stored_in_the_hash_and_returned_but_is_not_an_index_field(cache_module):
    client = ScriptedSearchClient()
    cache = cache_module.SemanticCache(client)

    key = cache.store(QUESTION, "Take the train.")
    cache.lookup(QUESTION)

    created = [command for command in client.search_commands if command[0] == "FT.CREATE"][0]
    searched = client.search_commands[-1]
    assert "answer" not in created
    assert client.hget(key, "answer") == b"Take the train."
    returned = searched[searched.index("RETURN"):][:5]
    assert returned == ("RETURN", "3", "question", "answer", "distance")


def test_an_existing_index_is_not_created_again(cache_module):
    client = ScriptedSearchClient(index_exists=True)

    cache_module.SemanticCache(client)
    cache_module.SemanticCache(client)

    assert [command[0] for command in client.search_commands] == ["FT.INFO", "FT.INFO"]


def test_another_process_creating_the_index_first_is_not_an_error(cache_module):
    class Racing(ScriptedSearchClient):
        def execute_command(self, *args, **options):
            if args[0] == "FT.CREATE":
                raise ResponseError("Index semantic_cache already exists")
            return super().execute_command(*args, **options)

    cache_module.SemanticCache(Racing())


def test_any_other_index_error_is_raised(cache_module):
    class Broken(ScriptedSearchClient):
        def execute_command(self, *args, **options):
            if args[0] == "FT.INFO":
                raise ResponseError("unknown command 'FT.INFO'")
            return super().execute_command(*args, **options)

    with pytest.raises(ResponseError, match="unknown command"):
        cache_module.SemanticCache(Broken())


def test_lookup_sends_a_one_nearest_search_on_the_question_embedding(cache_module):
    client = ScriptedSearchClient(index_exists=True)

    cache_module.SemanticCache(client).lookup(PARAPHRASE)

    command = client.search_commands[-1]
    assert command[:3] == ("FT.SEARCH", INDEX, "*=>[KNN 1 @embedding $vec AS distance]")
    assert command[3:5] == ("PARAMS", "2") and command[5] == "vec"
    assert np.frombuffer(command[6], dtype=np.float32).tolist() == pytest.approx(
        VECTORS[PARAPHRASE]
    )
    assert command[-2:] == ("DIALECT", "2")


@pytest.mark.parametrize("distance, hit", [(0.03, True), (0.10, True), (0.1001, False)])
def test_a_result_is_a_hit_when_similarity_reaches_the_threshold(cache_module, distance, hit):
    reply = search_reply("cache:abc", QUESTION, "Take the train.", distance)
    cache = cache_module.SemanticCache(ScriptedSearchClient(index_exists=True, search_reply=reply))

    found = cache.lookup(PARAPHRASE)

    assert found.hit is hit
    assert found.similarity == pytest.approx(1 - distance)
    assert found.question == QUESTION
    assert found.answer == ("Take the train." if hit else None)


def test_an_empty_cache_is_a_miss_with_no_similarity(cache_module):
    found = cache_module.SemanticCache(ScriptedSearchClient(index_exists=True)).lookup(PARAPHRASE)

    assert (found.hit, found.similarity, found.question, found.answer) == (False, None, None, None)


def test_a_threshold_outside_zero_to_one_is_rejected(cache_module):
    for bad in (0, -0.1, 1.5):
        with pytest.raises(ValueError, match="threshold"):
            cache_module.SemanticCache(ScriptedSearchClient(index_exists=True), threshold=bad)


def test_a_blank_question_is_rejected_before_any_search(cache_module, monkeypatch):
    def blank_check(text):
        if not text.strip():
            raise ValueError("cannot embed blank text")
        return VECTORS[text]

    monkeypatch.setattr(cache_module, "embed", blank_check)
    client = ScriptedSearchClient(index_exists=True)

    with pytest.raises(ValueError, match="blank"):
        cache_module.SemanticCache(client).lookup("  ")
    assert [command[0] for command in client.search_commands] == ["FT.INFO"]


def test_store_writes_a_hash_with_the_vector_and_an_expiry(cache_module):
    client = ScriptedSearchClient(index_exists=True)
    cache = cache_module.SemanticCache(client, ttl_seconds=120)

    key = cache.store(QUESTION, "Take the train.")

    assert key.startswith("cache:")
    stored = client.hgetall(key)
    assert stored[b"question"] == QUESTION.encode() and stored[b"answer"] == b"Take the train."
    assert np.frombuffer(stored[b"embedding"], dtype=np.float32).shape == (DIMENSIONS,)
    assert 0 < client.ttl(key) <= 120


def test_storing_the_same_question_again_replaces_the_entry(cache_module):
    client = ScriptedSearchClient(index_exists=True)
    cache = cache_module.SemanticCache(client)

    cache.store(QUESTION, "Take the train.")
    cache.store(QUESTION, "Take the bus.")

    assert len(client.keys("cache:*")) == 1
    assert client.hget(client.keys("cache:*")[0], "answer") == b"Take the bus."


def test_the_question_is_embedded_once_for_a_lookup_followed_by_a_store(cache_module, monkeypatch):
    calls = []
    monkeypatch.setattr(cache_module, "embed", lambda text: calls.append(text) or VECTORS[text])
    cache = cache_module.SemanticCache(ScriptedSearchClient(index_exists=True))

    cache.lookup(QUESTION)
    cache.store(QUESTION, "Take the train.")

    assert calls == [QUESTION]


INDEX_MISSING_TEXTS = [
    "Index with name 'semantic_cache' not found in database 0",
    "Index schema not found: semantic_cache",
    "unknown index name",
    "no such index",
]


class DropIndexRefuses(fakeredis.FakeValkey):
    """A fake Valkey whose ``FT.DROPINDEX`` always fails with the given message."""

    def __init__(self, message):
        super().__init__()
        self.message = message

    def execute_command(self, *args, **options):
        if args[0] == "FT.DROPINDEX":
            raise ResponseError(self.message)
        return super().execute_command(*args, **options)


@pytest.mark.parametrize("text", INDEX_MISSING_TEXTS)
def test_wiping_ignores_every_wording_of_a_missing_index(wipe_valkey, text):
    wipe_valkey(DropIndexRefuses(text))


def test_the_lab_recognises_the_valkey_search_1_2_1_missing_index_text(cache_module):
    """``src/index_schema.h:56-60`` at valkey-search 1.2.1 words every missing index this way."""
    text = "Index with name 'semantic_cache' not found in database 0".lower()

    assert any(part in text for part in cache_module.MISSING_INDEX_MESSAGES)


def test_wiping_does_not_hide_a_server_without_search(wipe_valkey):
    server = DropIndexRefuses("ERR unknown command 'FT.DROPINDEX', with args beginning with: ")

    with pytest.raises(ResponseError, match="unknown command"):
        wipe_valkey(server)


CLUSTER_INFO_REPLY = (
    b"cluster_state:ok\r\ncluster_slots_assigned:16384\r\ncluster_slots_ok:16384\r\n"
    b"cluster_known_nodes:1\r\ncluster_size:1\r\n"
)


def cluster_state(client) -> str:
    """Return ``cluster_state`` from ``CLUSTER INFO``, which the client parses into a dict."""
    return client.execute_command("CLUSTER INFO")["cluster_state"]


class ParsingClient:
    """Answers ``CLUSTER INFO`` the way ``ValkeyCluster`` does: raw reply, then its callback."""

    def execute_command(self, *args):
        callback = Valkey().response_callbacks[" ".join(args)]
        return callback(CLUSTER_INFO_REPLY)


def test_cluster_info_comes_back_as_a_dict_so_the_state_is_read_by_key():
    reply = ParsingClient().execute_command("CLUSTER INFO")

    assert isinstance(reply, dict)
    assert "cluster_state:ok" not in reply
    assert cluster_state(ParsingClient()) == "ok"


def test_the_server_runs_in_cluster_mode_and_the_client_speaks_the_cluster_protocol(
    valkey_server,
):
    assert isinstance(valkey_server, ValkeyCluster)
    assert cluster_state(valkey_server) == "ok"
    assert any(module[b"name"] == b"search" for module in valkey_server.module_list())


def test_a_paraphrase_above_the_threshold_hits(cache_module, valkey_server):
    cache = cache_module.SemanticCache(valkey_server)
    cache.store(QUESTION, "Take the airport train to Central.")

    found = cache.lookup(PARAPHRASE)

    assert found.hit
    assert found.answer == "Take the airport train to Central."
    assert found.question == QUESTION
    assert found.similarity == pytest.approx(0.97, abs=0.01)


def test_an_unrelated_question_misses_and_reports_how_far_it_was(cache_module, valkey_server):
    cache = cache_module.SemanticCache(valkey_server)
    cache.store(QUESTION, "Take the airport train to Central.")

    found = cache.lookup(UNRELATED)

    assert not found.hit and found.answer is None
    assert found.similarity == pytest.approx(0.0, abs=0.01)


def test_the_threshold_decides_between_hit_and_miss(cache_module, valkey_server):
    strict = cache_module.SemanticCache(valkey_server)
    loose = cache_module.SemanticCache(valkey_server, threshold=0.8)
    strict.store(QUESTION, "Take the airport train to Central.")

    assert not strict.lookup(FAINTLY_RELATED).hit
    assert loose.lookup(FAINTLY_RELATED).hit
    assert loose.lookup(FAINTLY_RELATED).similarity == pytest.approx(0.85, abs=0.01)


MEASURED_ROW = re.compile(
    r"^\| (?P<question>[^|]+?) \| (?P<score>0\.\d{3}) \| (?P<verdict>[^|]+?) \|$"
)


def test_the_readme_labels_each_measured_similarity_by_the_labs_threshold(cache_module):
    """The README's table of Titan V2 similarities says hit exactly where the threshold does."""
    readme = (LAB_DIR / "README.md").read_text()
    rows = [match.groupdict() for match in map(MEASURED_ROW.match, readme.splitlines()) if match]

    assert len(rows) >= 5
    assert {row["verdict"].split(",")[0] for row in rows} == {"hit", "miss"}
    for row in rows:
        hit = float(row["score"]) >= cache_module.DEFAULT_THRESHOLD
        assert row["verdict"].startswith("hit" if hit else "miss"), row
    assert f"(needs {cache_module.DEFAULT_THRESHOLD:.2f})" in readme
    assert "into town" not in readme


def test_a_stored_answer_has_a_time_to_live(cache_module, valkey_server):
    cache = cache_module.SemanticCache(valkey_server, ttl_seconds=600)

    key = cache.store(QUESTION, "Take the train.")

    assert 0 < valkey_server.ttl(key) <= 600


def test_the_index_is_created_once(cache_module, valkey_server):
    commands = []
    original = valkey_server.execute_command

    def spy(*args, **options):
        commands.append(str(args[0]))
        return original(*args, **options)

    valkey_server.execute_command = spy
    cache_module.SemanticCache(valkey_server)
    cache_module.SemanticCache(valkey_server)
    del valkey_server.execute_command

    assert commands.count("FT.CREATE") == 1
    assert [name.decode() for name in valkey_server.execute_command("FT._LIST")] == [INDEX]


# --- the Sydney example of the lab guide ---------------------------------------------------------

SYDNEY_AIRPORT = "How do I get from Sydney Airport to the city?"
OPTIONS = "What are my options for getting from Sydney Airport to the city?"
REVERSE = "How do I get from the city to Sydney Airport?"
SYDNEY_ROWS = {
    OPTIONS: ("0.95", True),
    "Once I land in Sydney, how do I get downtown?": ("0.73", False),
    REVERSE: ("0.98", True),
}


def readme_scores() -> dict[str, float]:
    """Return the README's measured similarity for each question in its table."""
    readme = (LAB_DIR / "README.md").read_text()
    rows = [match.groupdict() for match in map(MEASURED_ROW.match, readme.splitlines()) if match]
    return {row["question"]: float(row["score"]) for row in rows}


def test_the_guide_rounds_the_readmes_measured_sydney_scores_to_0_73_0_95_and_0_98():
    measured = readme_scores()

    assert {question: f"{measured[question]:.2f}" for question in SYDNEY_ROWS} == {
        question: shown for question, (shown, _) in SYDNEY_ROWS.items()
    }


def test_on_a_real_cluster_the_sydney_scores_hit_and_miss_by_similarity_alone(
    cache_module, valkey_server, monkeypatch
):
    """Vectors built to the README's Titan V2 scores; the trip check is the app's, not this."""
    measured = readme_scores()
    vectors = {SYDNEY_AIRPORT: mixed(1.0)}
    for axis, question in enumerate(SYDNEY_ROWS, start=2):
        vectors[question] = mixed(measured[question], axis=axis)
    monkeypatch.setattr(cache_module, "embed", vectors.__getitem__)
    cache = cache_module.SemanticCache(valkey_server)
    cache.store(SYDNEY_AIRPORT, "Take the airport train to Central.")

    found = {question: cache.lookup(question) for question in SYDNEY_ROWS}

    assert cache.threshold == cache_module.DEFAULT_THRESHOLD == 0.90
    for question, (shown, hit) in SYDNEY_ROWS.items():
        assert (f"{found[question].similarity:.2f}", found[question].hit) == (shown, hit)
    assert found[REVERSE].similarity > found[OPTIONS].similarity, (
        "no threshold may keep the paraphrase and refuse the reverse trip"
    )


def test_on_a_real_cluster_an_expired_answer_is_no_longer_found(cache_module, valkey_server):
    cache = cache_module.SemanticCache(valkey_server, ttl_seconds=1)
    key = cache.store(QUESTION, "Take the train.")

    deadline = time.monotonic() + 5
    while valkey_server.exists(key) and time.monotonic() < deadline:
        time.sleep(0.1)

    assert not valkey_server.exists(key)
    assert cache.lookup(PARAPHRASE).similarity is None
