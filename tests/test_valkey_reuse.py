"""Tests for lab 5's guards on the shared semantic cache: what stays out, and the trip check.

These need neither Valkey nor a model: the guards read the words of the questions.
"""

import collections
import csv
from pathlib import Path

import pytest

LAB = "05-valkey-cache-memory"
CSV_PATH = Path(__file__).resolve().parent.parent / LAB / "travel_knowledge_base.csv"

SYDNEY_AIRPORT = "How do I get from Sydney Airport to the city?"
OPTIONS = "What are my options for getting from Sydney Airport to the city?"
LANDING = "Once I land in Sydney, how do I get downtown?"
FOOD_IN_SYDNEY = "What food should I try in Sydney?"
REVERSE = "How do I get from the city to Sydney Airport?"
FOOD_THERE = "What food should I try there?"
MELBOURNE = "How do I get from Melbourne Airport to the city?"


@pytest.fixture
def reuse(load_lab_module):
    return load_lab_module(LAB, "reuse")


def test_the_guard_knows_exactly_the_cities_of_the_travel_knowledge(reuse):
    with CSV_PATH.open(encoding="utf-8") as facts:
        named = [sorted(set(reuse.CITY.findall(content))) for _, content, _ in csv.reader(facts)]

    assert [cities for cities in named if len(cities) != 1] == []
    assert collections.Counter(cities[0] for cities in named) == dict.fromkeys(reuse.CITIES, 25)


@pytest.mark.parametrize("question", [
    SYDNEY_AIRPORT,
    OPTIONS,
    LANDING,
    FOOD_IN_SYDNEY,
    REVERSE,
    "What is Sydney known for?",
    "Is there a ferry in Sydney?",
    "Are there night trains from Tokyo to Seoul?",
    "There is a famous museum in Paris, which one?",
    "is it safe to drink tap water in kuala lumpur",
    "Do I need a visa for Tokyo?",
    "Do I have to tip in Tokyo?",
    "What is the best way to get around Sydney?",
    "What is there to do in Sydney?",
    "What's there to do in Sydney?",
], ids=lambda question: question[:40])
def test_a_question_that_stands_on_its_own_may_use_the_shared_cache(reuse, question):
    assert reuse.shared_cache_problem(question) is None


@pytest.mark.parametrize(("question", "problem"), [
    ("What food should I try there?", '"there" depends on this conversation'),
    ("How do I get there from Sydney Airport?", '"there" depends on this conversation'),
    ("Is it far from here to Sydney Airport?", '"here" depends on this conversation'),
    ("What else is in that city, Sydney?", '"that city" depends on this conversation'),
    ("And how do I get around Sydney?", '"And" depends on this conversation'),
    ("What about Tokyo?", '"What about" depends on this conversation'),
    ("Is the ferry good in Sydney too?", '"too" depends on this conversation'),
    ("Is it cheaper than Tokyo?", '"than" depends on this conversation'),
    ("Compare that with Tokyo.", '"Compare" depends on this conversation'),
    ("How does Tokyo compare?", '"compare" depends on this conversation'),
    ("Same question for Tokyo.", '"Same" depends on this conversation'),
    ("Is the same true in Tokyo?", '"same" depends on this conversation'),
    ("Is Tokyo good for food, versus Seoul?", '"versus" depends on this conversation'),
    ("Tokyo vs Seoul for a first trip?", '"vs" depends on this conversation'),
    ("I’m vegetarian, what should I eat in Sydney?", '"I\'m" says something about you'),
    ("We have two days in Rome, what should we see?", '"We have" says something about you'),
    ("Is our hotel near the Colosseum in Rome?", '"our" says something about you'),
    ("I don't eat meat. What is Sydney known for?", '"I don\'t" says something about you'),
    ("My wife uses a wheelchair, is the Sydney ferry easy?", '"My wife" says something about you'),
    ("We need a cheap hotel in Tokyo.", '"We need" says something about you'),
    ("Traveling with my kids, what should we do in Paris?", '"my kids" says something about you'),
    ("I can't walk far, how do I get around Rome?", '"I can\'t" says something about you'),
    ("No meat for me. What should I eat in Sydney?", '"for me" says something about you'),
    ("Where is halal food in London?", '"halal" says something about you'),
    ("What food should I try?", "no city from the travel knowledge is named"),
    ("What is Melbourne known for?", "no city from the travel knowledge is named"),
    (MELBOURNE, "no city from the travel knowledge is named"),
], ids=lambda value: value[:40])
def test_a_question_that_depends_on_the_conversation_or_on_you_stays_out(reuse, question, problem):
    assert reuse.shared_cache_problem(question) == problem


def test_a_pronoun_in_a_question_that_names_a_city_still_reaches_the_cache(reuse):
    """A known limit, stated in the README: "it" cannot be told from "is it safe ..." by words."""
    readme = " ".join((CSV_PATH.parent / "README.md").read_text(encoding="utf-8").split())

    assert reuse.shared_cache_problem("Is it far from Sydney Airport?") is None
    assert '"it" in a question that names a city, such as "Is it far from Sydney Airport?"' in (
        readme
    )


def test_only_an_earlier_turn_about_the_traveler_keeps_a_turn_out_of_the_cache(reuse):
    """A turn that points back or names no known city skips the cache for that turn only."""
    assert reuse.conversation_problem(FOOD_IN_SYDNEY, []) is None
    assert reuse.conversation_problem(FOOD_IN_SYDNEY, [SYDNEY_AIRPORT, OPTIONS]) is None
    assert reuse.conversation_problem(FOOD_IN_SYDNEY, [SYDNEY_AIRPORT, FOOD_THERE]) is None
    assert reuse.conversation_problem(
        FOOD_IN_SYDNEY, [SYDNEY_AIRPORT, "What food should I try?"]
    ) is None
    assert reuse.conversation_problem(FOOD_IN_SYDNEY, ["Is Tokyo cheaper than Seoul?"]) is None
    assert reuse.conversation_problem(FOOD_IN_SYDNEY, ["I'm vegetarian."]) == (
        reuse.SKIPPED_EARLIER
    )
    assert reuse.conversation_problem(
        FOOD_IN_SYDNEY, ["What food should I try there? I'm vegetarian."]
    ) == reuse.SKIPPED_EARLIER
    assert reuse.conversation_problem(FOOD_THERE, []) == reuse.SKIPPED_QUESTION
    assert reuse.SKIPPED_EARLIER == "an earlier turn was about you"


def test_a_turn_about_the_traveler_the_window_no_longer_holds_still_keeps_the_conversation_out(
    reuse,
):
    assert reuse.conversation_problem(
        FOOD_IN_SYDNEY, [SYDNEY_AIRPORT], personal_before=True
    ) == reuse.SKIPPED_EARLIER
    assert reuse.conversation_problem(FOOD_THERE, [], personal_before=True) == (
        reuse.SKIPPED_QUESTION
    )


@pytest.mark.parametrize(("question", "about_you"), [
    ("I'm vegetarian.", '"I\'m" says something about you'),
    ("What food should I try there? I'm vegetarian.", '"I\'m" says something about you'),
    ("We need wheelchair access in Tokyo.", '"We need" says something about you'),
    (FOOD_THERE, None),
    ("What food should I try?", None),
    ("Is Tokyo cheaper than Seoul?", None),
    ("Do I need a visa for Tokyo?", None),
])
def test_about_you_names_only_what_the_traveler_says_about_themselves(reuse, question, about_you):
    assert reuse.about_you(question) == about_you


@pytest.mark.parametrize("question", [
    OPTIONS,
    "How do I get from the airport to Sydney city?",
    "How do I get to the city from Sydney Airport?",
    "Is it easy to get to the city from Sydney Airport?",
    "From Sydney Airport, how do I get to the city by train?",
    "What is the best way to travel from Sydney airport into the city centre?",
    "how do i get from sydney airport to downtown",
    "How do I get from Sydney International Airport to the city?",
    "How do I get from Sydney Airport to the city late at night?",
    "How do I get from Sydney's airport to the city early in the morning?",
    "How do I get from Sydney Airport to the city by taxi?",
], ids=lambda question: question[:40])
def test_the_same_trip_in_other_words_is_reused(reuse, question):
    assert reuse.trip(question) == reuse.trip(SYDNEY_AIRPORT)
    assert reuse.reuse_problem(question, SYDNEY_AIRPORT) is None


@pytest.mark.parametrize(("question", "stored"), [
    (REVERSE, SYDNEY_AIRPORT),
    ("How do I get to Sydney Airport?", "How do I get to Sydney city?"),
    ("How do I get to Sydney Airport?", SYDNEY_AIRPORT),
    ("Which train goes to the city in Tokyo?", "Which train goes to the airport in Tokyo?"),
    (SYDNEY_AIRPORT, REVERSE),
    (MELBOURNE, SYDNEY_AIRPORT),
    ("How do I get from Seoul to Tokyo?", "How do I get from Tokyo to Seoul?"),
    (
        "How do I get from Tokyo Airport to Seoul Airport?",
        "How do I get from Seoul Airport to Tokyo Airport?",
    ),
    ("How do I get from Sydney Airport to the Opera House?", SYDNEY_AIRPORT),
    (
        "How do I get from Narita Airport to central Tokyo?",
        "How do I get from Haneda Airport to central Tokyo?",
    ),
    (
        "How do I get from Tokyo Station to Narita Airport?",
        "How do I get from Tokyo Station to Haneda Airport?",
    ),
    (
        "How do I get from Charles de Gaulle Airport to central Paris?",
        "How do I get from Orly Airport to central Paris?",
    ),
    (
        "How do I get from Heathrow Airport to central London?",
        "How do I get from Gatwick Airport to central London?",
    ),
    (
        "How do I get from JFK Airport to Manhattan in New York?",
        "How do I get from Newark Airport to Manhattan in New York?",
    ),
    (
        "How do I get from Incheon International Airport to central Seoul?",
        "How do I get from Gimpo International Airport to central Seoul?",
    ),
    (
        "How do I get from the airport hotel to Sydney Airport?",
        "How do I get from Sydney Airport to the airport hotel?",
    ),
], ids=lambda value: value[:40])
def test_another_trip_is_not_reused_however_similar_it_sounds(reuse, question, stored):
    assert reuse.reuse_problem(question, stored) == reuse.OTHER_TRIP


def test_the_trip_keeps_the_words_of_the_question_for_the_details(reuse):
    assert reuse.trip(REVERSE).text == "from the city to Sydney Airport"
    assert reuse.trip("How long does it take to fly to Tokyo from Sydney?").text == (
        "from Sydney to Tokyo"
    )
    assert reuse.trip("How do I get to Sydney Airport?").text == "to Sydney Airport"
    assert reuse.trip(LANDING) is None and reuse.trip(FOOD_IN_SYDNEY) is None


def test_a_named_airport_and_the_city_centre_keep_their_words(reuse):
    narita = reuse.trip("How do I get from Narita Airport to central Tokyo?")

    assert narita.origin == reuse.Place("tokyo", "narita airport")
    assert narita.destination == reuse.Place("tokyo", "city")
    assert reuse.trip("How do I get to the city late at night in Sydney?").destination == (
        reuse.Place("sydney", "city")
    )


def test_a_trip_to_the_same_place_with_no_start_is_the_same_trip(reuse):
    fastest = "What is the fastest way to get to Sydney Airport?"

    assert reuse.reuse_problem(fastest, "How do I get to the airport in Sydney?") is None


def test_directions_that_cannot_be_compared_are_not_reused(reuse):
    assert reuse.reuse_problem(LANDING, SYDNEY_AIRPORT) == reuse.ONE_TRIP
    assert reuse.reuse_problem(SYDNEY_AIRPORT, LANDING) == reuse.ONE_TRIP


def test_questions_that_name_no_trip_are_not_held_back_by_the_trip_check(reuse):
    assert reuse.reuse_problem("What food is Sydney known for?", FOOD_IN_SYDNEY) is None


def test_two_directions_questions_with_no_readable_trip_rely_on_similarity_alone(reuse):
    """A known limit, stated in the README: the check compares only trips it can read."""
    leaving = "Once downtown in Sydney, how do I reach the airport?"
    readme = " ".join((CSV_PATH.parent / "README.md").read_text(encoding="utf-8").split())

    assert reuse.shared_cache_problem(LANDING) is None
    assert reuse.shared_cache_problem(leaving) is None
    assert reuse.trip(LANDING) is None and reuse.trip(leaving) is None
    assert reuse.reuse_problem(leaving, LANDING) is None
    assert f'"{LANDING}" and "{leaving}", are compared by similarity alone' in readme


@pytest.mark.parametrize("question", [
    "What food is Tokyo known for?",
    "What food should I try in Sydney and London?",
])
def test_a_hit_for_a_different_city_does_not_reuse_a_food_answer(reuse, question):
    assert reuse.shared_cache_problem(question) is None
    assert reuse.reuse_problem(question, FOOD_IN_SYDNEY) == "the cities differ"


def test_cities_match_regardless_of_case_spacing_and_order(reuse):
    first = "What food should I try in New York and Sydney?"
    second = "What food is SYDNEY and New   York known for?"
    assert reuse.reuse_problem(first, second) is None


# The first is what the agent wrote on a test event, in the third turn, and the cache stored it.
@pytest.mark.parametrize("answer", [
    "The knowledge base gives the same main option again, plus one payment detail.",
    "As I mentioned, take the T8 line to Central.",
    "You asked about the airport earlier. The T8 line runs both ways.",
    "Your previous question covered the train.",
])
def test_a_later_answer_that_points_back_is_not_shared(reuse, answer):
    assert reuse.answer_problem(answer, [SYDNEY_AIRPORT]) == reuse.ANSWER_REFERS_BACK


@pytest.mark.parametrize(("answer", "earlier"), [
    ("Tap on with a bank card, then tap again when you leave.", []),
    ("Try yum cha in Chinatown and a meat pie.", [SYDNEY_AIRPORT]),
    ("The same T8 trains continue around the City Circle.", [SYDNEY_AIRPORT]),
])
def test_an_answer_that_stands_on_its_own_is_shared(reuse, answer, earlier):
    assert reuse.answer_problem(answer, earlier) is None
