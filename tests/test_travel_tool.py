"""Tests for the search_travel_knowledge tool, lab 5's knowledge base loader and its CSV."""

import collections
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import psycopg
import pytest
from conftest import LIBPQ_FAILURE, LIBPQ_FAILURE_SHOWN

from workshop_common.db import connect
from workshop_common.tools import travel
from workshop_common.tools.travel import search_travel_knowledge

DIMENSIONS = 1024
SCRATCH_DATABASE = "travel_tools_test"
LAB = "05-valkey-cache-memory"
CSV_PATH = Path(__file__).resolve().parent.parent / LAB / "travel_knowledge_base.csv"
CITIES = (
    "Sydney", "Tokyo", "London", "Paris", "New York", "Singapore", "Hong Kong", "Amsterdam",
    "Barcelona", "Rome", "Munich", "Zurich", "Copenhagen", "Oslo", "Seoul", "Bangkok",
    "Kuala Lumpur", "Vancouver", "Lisbon", "Madrid",
)
CATEGORIES = {
    "Destination", "Culture", "History", "Cuisine", "Activities", "Accommodation",
    "Transportation", "Travel Tips",
}
LINE_NAMES_WITH_DIGITS = ("Line 14", "Line 8", "M2", "L9", "T8")
MAX_WORDS = 30
CARDINALS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty "
    "ninety hundred thousand million billion dozen"
).split()
ORDINALS = (
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth "
    "thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth hundredth thousandth"
).split()
NUMBER_WORD = re.compile(
    rf"\b(?:(?:{'|'.join(CARDINALS)})s?|{'|'.join(ORDINALS)})\b", re.IGNORECASE
)
CENTURY_ORDINAL = rf"(?:twenty-)?(?:{'|'.join(ORDINALS[:20])})"
CENTURIES = re.compile(
    rf"\b{CENTURY_ORDINAL}(?: and {CENTURY_ORDINAL})*[- ]centur(?:y|ies)\b", re.IGNORECASE
)
# Proper names that hold an ordinal and have no other name: Sydney's founding fleet, wars,
# Canada's peoples and Manhattan avenues.
NAMES_WITH_ORDINALS = (
    "First Fleet", "First Opium War", "First World War", "Second World War", "First Nations",
    "Fifth Avenue", "Seventh Avenue",
)
# Each city's main airport as its rows name it.
MAIN_AIRPORTS = {
    "Sydney": ("Sydney Airport",), "Tokyo": ("Haneda Airport",),
    "London": ("Heathrow Airport",), "Paris": ("Charles de Gaulle Airport",),
    "New York": ("JFK Airport", "John F. Kennedy International Airport"),
    "Singapore": ("Changi Airport",),
    "Hong Kong": ("Hong Kong International Airport",), "Amsterdam": ("Schiphol Airport",),
    "Barcelona": ("Barcelona-El Prat Airport",), "Rome": ("Fiumicino Airport",),
    "Munich": ("Munich Airport",), "Zurich": ("Zurich Airport",),
    "Copenhagen": ("Copenhagen Airport",), "Oslo": ("Oslo Airport",),
    "Seoul": ("Incheon International Airport",), "Bangkok": ("Suvarnabhumi Airport",),
    "Kuala Lumpur": ("Kuala Lumpur International Airport",),
    "Vancouver": ("Vancouver International Airport",), "Lisbon": ("Lisbon Airport",),
    "Madrid": ("Madrid-Barajas Airport",),
}
# The central stations and districts where a city's airport rows end.
CENTRAL_STOPS = {
    "Sydney": ("Central Station",), "London": ("Paddington",),
    "Paris": ("Gare du Nord", "Châtelet-Les Halles"), "New York": ("Manhattan",),
    "Hong Kong": ("Hong Kong Station",), "Amsterdam": ("Amsterdam Centraal",),
    "Rome": ("Termini",), "Munich": ("Hauptbahnhof",), "Zurich": ("Hauptbahnhof",),
    "Copenhagen": ("Copenhagen Central Station",), "Oslo": ("Oslo Central Station",),
    "Seoul": ("Seoul Station",), "Kuala Lumpur": ("KL Sentral",), "Vancouver": ("Waterfront",),
    "Lisbon": ("Saldanha",), "Madrid": ("Atocha", "Nuevos Ministerios"),
}
RAIL = (
    r"trains?|rail|railway|railroad|metro|métro|subway|underground|mrt|rer|monorail|s-bahn"
    r"|airtrain|skytrain|trams?"
)
RAIL_SERVICE = re.compile(rf"\b(?:{RAIL})\b", re.IGNORECASE)
SERVICE = re.compile(
    rf"\b(?:{RAIL}|lines?|express|bus(?:es)?|coach(?:es)?|shuttle|taxis?)\b", re.IGNORECASE
)


def _axis(index: int) -> list[float]:
    vector = np.zeros(DIMENSIONS, dtype=np.float32)
    vector[index] = 1.0
    return vector.tolist()


def _hashed_embedding(text: str) -> list[float]:
    vector = np.random.default_rng(zlib.crc32(text.encode())).standard_normal(DIMENSIONS)
    return (vector / np.linalg.norm(vector)).astype(np.float32).tolist()


@pytest.fixture
def loader(load_lab_module):
    return load_lab_module(LAB, "load_travel_knowledge_base")


@pytest.fixture
def travel_db(conn, monkeypatch):
    """Create an empty scratch database and point the PG* settings at it."""
    conn.execute(f"DROP DATABASE IF EXISTS {SCRATCH_DATABASE} WITH (FORCE)")
    conn.execute(f"CREATE DATABASE {SCRATCH_DATABASE}")
    monkeypatch.setenv("PGDATABASE", SCRATCH_DATABASE)
    try:
        yield
    finally:
        conn.execute(f"DROP DATABASE IF EXISTS {SCRATCH_DATABASE} WITH (FORCE)")


@pytest.fixture
def knowledge(travel_db, loader, monkeypatch):
    """Load three rows whose embeddings are axes 0, 1 and 2; queries embed to axis 0."""
    vectors = {"alpha": _axis(0), "beta": _axis(1), "gamma": _axis(2)}
    monkeypatch.setattr(travel, "embed", lambda query: _axis(0))
    rows = [(1, "alpha", "History"), (2, "beta", "Food"), (3, "gamma", "Travel Tips")]
    with connect() as db:
        loader.load_rows(db, rows, embedder=vectors.__getitem__)


def test_results_come_back_nearest_first_with_their_category(knowledge):
    found = search_travel_knowledge("anything", k=2)

    assert [row["id"] for row in found["results"]] == [1, 2]
    assert found["results"][0] == {
        "id": 1, "content": "alpha", "category": "History", "distance": 0.0}
    assert found["results"][0]["distance"] < found["results"][1]["distance"]


@pytest.mark.parametrize("k, expected", [(0, 1), (-3, 1), (99, 3)])
def test_k_is_clamped_to_the_allowed_range(knowledge, k, expected):
    assert len(search_travel_knowledge("anything", k=k)["results"]) == expected


def test_a_blank_query_is_an_error_with_a_fix(knowledge):
    found = search_travel_knowledge("   ")

    assert found["error"] == "the query is blank"
    assert "fix" in found


def test_a_missing_table_names_the_loader_that_creates_it(travel_db, monkeypatch):
    monkeypatch.setattr(travel, "embed", lambda query: _axis(0))

    found = search_travel_knowledge("anything")

    assert found["error"] == "the travel_knowledge_base table does not exist"
    assert "load_travel_knowledge_base.py" in found["fix"]


def test_missing_database_settings_are_an_error_not_an_exception(monkeypatch):
    monkeypatch.delenv("PGHOST", raising=False)
    monkeypatch.setattr(travel, "embed", lambda query: _axis(0))

    found = search_travel_knowledge("anything")

    assert "PGHOST is not set" in found["error"]
    assert "pg-env.sh" in found["fix"]


def test_an_unreachable_database_is_an_error_not_an_exception(monkeypatch):
    monkeypatch.setenv("PGHOST", "127.0.0.1")
    monkeypatch.setenv("PGPORT", "1")
    monkeypatch.setenv("PGSSLMODE", "disable")
    monkeypatch.setattr(travel, "embed", lambda query: _axis(0))

    found = search_travel_knowledge("anything")

    assert found["error"].startswith("could not connect to the database")
    assert "PGHOST" in found["fix"]


def test_the_loader_reads_the_csv_id_content_and_category(loader):
    rows = loader.read_rows(CSV_PATH)

    assert len(rows) == 500
    assert rows[0] == (
        1,
        "Sydney is known for the Sydney Opera House, the Sydney Harbour Bridge and ocean beaches "
        "such as Bondi and Manly.",
        "Destination",
    )


def cities_named(sentence):
    return [city for city in CITIES if re.search(rf"\b{city}\b", sentence)]


@pytest.fixture
def facts(loader):
    return loader.read_rows(CSV_PATH)


def test_the_facts_have_ids_one_to_500_and_no_sentence_twice(facts):
    assert [row_id for row_id, _, _ in facts] == list(range(1, 501))
    assert len({content for _, content, _ in facts}) == 500


def test_every_fact_names_one_city_and_each_city_has_25(facts):
    named = [cities_named(content) for _, content, _ in facts]

    assert [content for (_, content, _), cities in zip(facts, named) if len(cities) != 1] == []
    assert collections.Counter(cities[0] for cities in named) == dict.fromkeys(CITIES, 25)


def test_the_facts_use_the_eight_categories(facts):
    assert {category for _, _, category in facts} == CATEGORIES


def without_line_names(sentence):
    for name in LINE_NAMES_WITH_DIGITS:
        sentence = re.sub(rf"\b{name}\b", "", sentence)
    return sentence


def test_the_facts_are_short_and_hold_no_numbers_dashes_or_symbols(facts):
    sentences = [content for _, content, _ in facts]

    assert [s for s in sentences if len(s.split()) > MAX_WORDS] == []
    assert [s for s in sentences if re.search(r"\d", without_line_names(s))] == []
    assert [s for s in sentences if max(map(ord, s)) >= 0x2000] == []


def without_centuries_and_named_ordinals(sentence):
    sentence = CENTURIES.sub("", sentence)
    for name in NAMES_WITH_ORDINALS:
        sentence = sentence.replace(name, "")
    return sentence


def test_the_facts_hold_no_number_words_except_centuries_and_names(facts):
    remainders = {content: without_centuries_and_named_ordinals(content) for _, content, _ in facts}

    assert [s for s, rest in remainders.items() if NUMBER_WORD.search(rest)] == []


def arrives_in_the_centre(city, sentence):
    """Say whether the sentence ends a trip at a named central stop or in the city's centre."""
    centre = rf"\b(?:to|into|in) (?:central {city}|downtown|the city centre|the city\b(?!'s))"
    named_stop = any(stop in sentence for stop in CENTRAL_STOPS.get(city, ()))
    return named_stop or re.search(centre, sentence) is not None


def takes_riders_from_the_airport_to_the_centre(city, sentence):
    """Say whether the sentence names the main airport, a way to travel and a central arrival."""
    names_airport = any(airport in sentence for airport in MAIN_AIRPORTS[city])
    return bool(
        names_airport and SERVICE.search(sentence) and arrives_in_the_centre(city, sentence)
    )


@pytest.mark.parametrize(
    "city, sentence",
    [
        ("Rome", "Rome Fiumicino Airport lies beside a railway line west of the city."),
        (
            "Hong Kong",
            "Hong Kong Station, the Airport Express terminus in Central, is linked by walkway "
            "to Central station on the MTR.",
        ),
        (
            "Singapore",
            "Changi Airport MRT station links Singapore Changi Airport to the city's rail "
            "network.",
        ),
        ("Rome", "The Leonardo Express train runs non-stop between Rome and Roma Termini station."),
    ],
    ids=["trivia", "airport-express", "the-citys", "no-airport-name"],
)
def test_a_row_that_stops_short_of_the_airport_or_the_centre_does_not_count(city, sentence):
    assert not takes_riders_from_the_airport_to_the_centre(city, sentence)


def test_every_city_has_two_facts_on_getting_from_its_airport_to_the_centre(facts):
    airport_links = collections.defaultdict(list)
    for _, content, category in facts:
        for city in cities_named(content):
            if category == "Transportation" and takes_riders_from_the_airport_to_the_centre(
                city, content
            ):
                airport_links[city].append(content)
    by_rail = {city for city, rows in airport_links.items() if any(map(RAIL_SERVICE.search, rows))}

    assert [city for city in CITIES if len(airport_links[city]) < 2] == []
    assert [city for city in CITIES if city not in by_rail] == []


def test_the_sydney_facts_answer_the_questions_on_the_lab_pages(facts):
    sydney = [(content, category) for _, content, category in facts if "Sydney" in content]

    assert any(c.startswith("Sydney is known for") for c, _ in sydney)
    assert any("Sydney Airport" in c and "Central Station" in c for c, _ in sydney)
    assert any(category == "Cuisine" for _, category in sydney)


def test_the_loader_embeds_the_content_with_the_embedder_and_upserts(travel_db, loader):
    rows = loader.read_rows(CSV_PATH)[:5]
    seen = []

    def embedder(text):
        seen.append(text)
        return _hashed_embedding(text)

    with connect() as db:
        assert loader.load_rows(db, rows, embedder=embedder) == 5
        assert loader.load_rows(db, rows, embedder=embedder) == 5
        count = db.execute("SELECT count(*) FROM travel_knowledge_base").fetchone()[0]
        index = db.execute(
            "SELECT 1 FROM pg_indexes WHERE indexname = 'travel_kb_embedding_hnsw_idx'"
        ).fetchone()
        stored = db.execute("SELECT vector_dims(embedding) FROM travel_knowledge_base").fetchone()

    assert seen[:5] == [row[1] for row in rows]
    assert count == 5 and index is not None and stored[0] == DIMENSIONS


def test_truncate_replaces_the_rows(travel_db, loader):
    rows = loader.read_rows(CSV_PATH)[:5]
    with connect() as db:
        loader.load_rows(db, rows, embedder=_hashed_embedding)
        loader.load_rows(db, rows[:2], embedder=_hashed_embedding, truncate=True)
        count = db.execute("SELECT count(*) FROM travel_knowledge_base").fetchone()[0]

    assert count == 2


def test_a_malformed_csv_row_names_the_file_and_line(loader, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text('1,"content only"\n')

    with pytest.raises(ValueError, match=r"bad\.csv line 1"):
        loader.read_rows(bad)


def test_a_csv_saved_with_a_byte_order_mark_loads(loader, tmp_path):
    saved_by_excel = tmp_path / "travel.csv"
    saved_by_excel.write_text("7,Sydney has ferries.,Transportation\n", encoding="utf-8-sig")

    assert loader.read_rows(saved_by_excel) == [(7, "Sydney has ferries.", "Transportation")]


@pytest.mark.parametrize(
    "text, problem",
    [
        ("\ufeffid,content,category\n", "line 1: the id 'id' is not a whole number"),
        ("1,Fine.,Destination\nseven,Fine.,Destination\n", "line 2: the id 'seven' is not"),
        ("1,Fine.,Destination\n-2,Fine.,Destination\n", "line 2: the id '-2' is not"),
        ('1,"",Destination\n', "line 1: the content is empty"),
        ("1,Fine.,Destination\n2,Fine.,  \n", "line 2: the category is empty"),
        ("1,Fine.,Destination\n2,Fine.\n", "line 2: expected 3 columns, found 2"),
    ],
    ids=["header-row", "word-id", "negative-id", "empty-content", "blank-category", "two-columns"],
)
def test_a_bad_row_names_the_file_the_line_and_the_problem(loader, tmp_path, text, problem):
    bad = tmp_path / "travel.csv"
    bad.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=re.escape(f"travel.csv {problem}")):
        loader.read_rows(bad)


def test_the_loader_hides_the_host_its_address_and_the_user_of_a_failed_connection(
    loader, monkeypatch, capsys
):
    def refuse():
        raise psycopg.OperationalError(LIBPQ_FAILURE)

    monkeypatch.setattr(loader, "connect", refuse)
    monkeypatch.setattr(sys, "argv", ["load_travel_knowledge_base.py"])

    with pytest.raises(SystemExit) as stopped:
        loader.main()

    assert stopped.value.code == 1
    assert capsys.readouterr().err == f"Could not reach the database: {LIBPQ_FAILURE_SHOWN}\n"


def test_the_loader_says_the_database_settings_are_missing_without_a_traceback(
    loader, monkeypatch, capsys
):
    monkeypatch.delenv("PGHOST", raising=False)
    monkeypatch.setattr(sys, "argv", ["load_travel_knowledge_base.py"])

    with pytest.raises(SystemExit) as stopped:
        loader.main()

    err = capsys.readouterr().err
    assert stopped.value.code == 1
    assert "PGHOST is not set" in err
    assert "Could not reach the database" not in err


def stored_ids(db):
    return [row[0] for row in db.execute("SELECT id FROM travel_knowledge_base ORDER BY id")]


def throttled_after(calls):
    """Return an embedder that fails with a throttle on call number ``calls`` + 1."""
    seen = []

    def embedder(text):
        if len(seen) == calls:
            raise RuntimeError("ThrottlingException")
        seen.append(text)
        return _hashed_embedding(text)

    return embedder


def test_a_failure_while_embedding_leaves_the_old_rows_when_truncating(travel_db, loader):
    rows = loader.read_rows(CSV_PATH)[:5]
    with connect() as db:
        loader.load_rows(db, rows[:2], embedder=_hashed_embedding)

        with pytest.raises(RuntimeError, match="ThrottlingException"):
            loader.load_rows(db, rows, embedder=throttled_after(3), truncate=True)

        assert stored_ids(db) == [1, 2]


def test_a_failure_while_embedding_stores_nothing_new(travel_db, loader):
    rows = loader.read_rows(CSV_PATH)[:5]
    with connect() as db:
        loader.load_rows(db, rows[:2], embedder=_hashed_embedding)

        with pytest.raises(RuntimeError, match="ThrottlingException"):
            loader.load_rows(db, rows, embedder=throttled_after(3))

        assert stored_ids(db) == [1, 2]


def test_a_failure_while_inserting_rolls_back_the_truncate(travel_db, loader):
    rows = loader.read_rows(CSV_PATH)[:5]

    def wrong_size_for_the_fourth_row(text):
        return [0.1] * 3 if text == rows[3][1] else _hashed_embedding(text)

    with connect() as db:
        loader.load_rows(db, rows[:2], embedder=_hashed_embedding)

        with pytest.raises(Exception, match="dimensions"):
            loader.load_rows(db, rows, embedder=wrong_size_for_the_fourth_row, truncate=True)

        assert stored_ids(db) == [1, 2]


@pytest.mark.parametrize("invalid", [[], [(1, "First", "Food"), (1, "Second", "Food")]])
def test_invalid_replacement_keeps_all_rows_and_makes_no_model_calls(knowledge, loader, invalid):
    with connect() as db:
        before = db.execute("SELECT id, content FROM travel_knowledge_base ORDER BY id").fetchall()
        with pytest.raises(ValueError, match="empty|duplicate"):
            loader.load_rows(db, invalid, embedder=lambda _: pytest.fail("embedded"), truncate=True)
        after = db.execute("SELECT id, content FROM travel_knowledge_base ORDER BY id").fetchall()
    assert before == after
