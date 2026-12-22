"""When the app may use the shared semantic cache, and when it may reuse a stored answer.

``cache.SemanticCache`` matches questions by similarity alone, and every session shares it. That
is the lab's teaching example: at the 0.90 threshold it returns the answer for the trip from
Sydney Airport to the city when someone asks for the opposite trip. The app adds these guards:

- ``shared_cache_problem`` keeps a question out of the shared cache, both the lookup and the
  store, when it depends on the conversation or on the traveler. The agent answers it from its
  own memory, and the cache makes no embedding for it.
- ``conversation_problem`` also keeps out every later turn of a conversation that had a turn
  about the traveler (``about_you``), lookup and store, because the agent's answers can draw on
  what the traveler said. A turn that only points back or names no known city skips the cache
  for that turn alone.
- ``answer_problem`` keeps an answer out of the store when it points back at an earlier turn,
  such as "the same option again": the next traveler never saw that turn.
- ``reuse_problem`` checks that the questions name the same known cities. For directions,
  it also compares the trips, so a hit is reused only when
  both go from the same place to the same place. It does not compare how the traveler goes.

The guards read the words of the question, not its meaning, so they can be wrong both ways.
They know the 20 cities of ``travel_knowledge_base.csv``, short lists of words that point back,
compare or describe the traveler, and trips written "from A to B", "to B from A" or "get to B".
A personal detail or a reference to the conversation in other words, such as "it" in a question
that names a city, still reaches the shared cache, and two directions questions with no trip the
check can read are compared by similarity alone. The README's "What the app shares" lists these
limits.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

CITIES = (
    "Sydney", "Tokyo", "London", "Paris", "New York", "Singapore", "Hong Kong", "Amsterdam",
    "Barcelona", "Rome", "Munich", "Zurich", "Copenhagen", "Oslo", "Seoul", "Bangkok",
    "Kuala Lumpur", "Vancouver", "Lisbon", "Madrid",
)
CITY = re.compile(rf"\b(?:{'|'.join(CITIES)})\b", re.IGNORECASE)
# "there" counts unless it only says something exists, as in "Is there a ferry?" or "What's
# there to do in Sydney?". A comparison or "same" needs something said before to compare with.
BACK_REFERENCE = re.compile(
    r"(?<!\bis )(?<!\bare )(?<!\bwas )(?<!\bwere )(?<!'s )\bthere\b"
    r"(?!'s| (?:is|are|was|were|will)\b)"
    r"|\bhere\b"
    r"|\b(?:that|this) (?:city|place|town|area|country|trip|hotel|one|way)\b"
    r"|\bsame\b"
    r"|\b(?:than|compare|compared|compares|comparing|comparison|versus|vs)\b"
    r"|^(?:and|also|then|so|what about|how about)\b"
    r"|\b(?:too|as well|instead)$",
    re.IGNORECASE,
)
# "I" or "we" stating something, unless a question word comes first, as in "Do I need a visa?".
QUESTION_FIRST = "".join(
    f"(?<!\\b{word} )"
    for word in ("do", "does", "did", "can", "could", "should", "would", "will", "shall", "may",
                 "might", "must", "am", "are", "have")
)
ABOUT_YOU = re.compile(
    rf"{QUESTION_FIRST}\b(?:i|we)(?:'m|'re|'ve|'ll|'d| (?:am|are|was|were|have|had|will|would"
    r"|do not|don't|did not|didn't|can't|cannot|won't|need|want|like|love|hate|prefer|eat"
    r"|drink|use|travel|walk))\b"
    r"|\bmy (?:wife|husband|partner|kids?|child|children|son|daughter|baby|family|friends?"
    r"|parents?|mum|mom|dad|budget|name|age|birthday|hotel|flight|booking|address|phone|email)\b"
    r"|\b(?:our|for me|for us|allergic|allergy|allergies|vegetarian|vegan|gluten|halal|kosher"
    r"|pregnant|wheelchair|disabled|disability|diabetic)\b",
    re.IGNORECASE,
)
# Words an answer uses to point back at an earlier turn of its conversation.
ANSWER_POINTS_BACK = re.compile(
    r"\b(?:again|earlier|previous|previously|already|as before)\b"
    r"|\b(?:you|i) (?:just |also )?(?:asked|mentioned|said|told|gave|described|listed)\b"
    r"|\b(?:last|first) (?:question|answer|message)\b",
    re.IGNORECASE,
)
ANSWER_REFERS_BACK = "the answer refers to this conversation"
NO_CITY = "no city from the travel knowledge is named"
SKIPPED_QUESTION = "the question skipped the shared cache"
SKIPPED_EARLIER = "an earlier turn was about you"
OTHER_TRIP = "the trip differs"
OTHER_CITIES = "the cities differ"
ONE_TRIP = "one question names no trip"
FROM_TO = re.compile(r"\bfrom (?P<origin>.+?) (?:to|into|towards?) (?P<destination>.+)", re.I)
TO_FROM = re.compile(
    r"\b(?:to|into) (?P<destination>(?:(?!\b(?:to|into)\b).)+?) from (?P<origin>.+)", re.I
)
MOVES = (
    "get", "gets", "getting", "go", "goes", "going", "run", "runs", "travel", "travelling",
    "traveling", "head", "heading",
    "walk", "walking", "drive", "driving", "fly", "flying", "ride", "riding", "commute",
    "transfer", "return", "returning", "come", "coming", "train", "trains", "bus", "buses",
    "ferry", "ferries", "taxi", "taxis", "shuttle", "route", "directions",
)
TO_ONLY = re.compile(rf"\b(?:{'|'.join(MOVES)})(?: back)? (?:to|into) (?P<destination>.+)", re.I)
END_OF_PLACE = re.compile(
    r"[,.?!;:]| (?:by|on|at|in|with|for|and|or|via|using|without|after|before|when|if|during"
    r"|late|early|tonight|today|tomorrow|now|quickly|cheaply|safely)\b",
    re.IGNORECASE,
)
ARTICLES = re.compile(r"\b(?:the|a|an)\b|'s\b", re.IGNORECASE)
CITY_CENTRE = {
    "", "city", "city centre", "city center", "centre", "center", "downtown", "town", "cbd",
    "town centre", "town center", "central business district", "central",
}
# The city's airport when nothing else names it; "Narita Airport" keeps its name.
AIRPORT = {"airport", "international airport"}


@dataclass(frozen=True)
class Place:
    """One end of a trip: the city it is in, when known, and what kind of place it is.

    Attributes:
        city: The knowledge base city, lowercase, or None when the question does not say.
        kind: ``airport`` for the city's airport named by the city alone, ``city`` for the city
            or its centre, or the place's own words, such as ``narita airport``.
    """

    city: str | None
    kind: str


@dataclass(frozen=True)
class Trip:
    """Where a directions question starts and ends; ``text`` is how the question put it.

    ``origin`` is None for a question that names only where it goes, such as "How do I get to
    Sydney Airport?".
    """

    origin: Place | None
    destination: Place
    text: str = field(compare=False)


def _plain(question: str) -> str:
    """Return the question on one line, with straight apostrophes and no closing punctuation."""
    text = " ".join(question.replace("’", "'").split())
    return text.rstrip("?!. ")


def shared_cache_problem(question: str) -> str | None:
    """Return why the question must stay out of the shared cache, or None when it may use it.

    A question may use the shared cache when it names a city from the travel knowledge, does not
    point back at the conversation ("there", "that city", a leading "and") and says nothing
    about the traveler ("I'm", "we have", "our").
    """
    text = _plain(question)
    found = BACK_REFERENCE.search(text)
    if found:
        return f'"{found.group()}" depends on this conversation'
    personal = about_you(question)
    if personal:
        return personal
    if not CITY.search(text):
        return NO_CITY
    return None


def about_you(question: str) -> str | None:
    """Return why the question says something about the traveler, or None when it does not."""
    found = ABOUT_YOU.search(_plain(question))
    return f'"{found.group()}" says something about you' if found else None


def conversation_problem(
    question: str, earlier: Iterable[str], personal_before: bool = False
) -> str | None:
    """Return why this turn must stay out of the shared cache, lookup and store, or None.

    A turn stays out when its question does (``SKIPPED_QUESTION``) or when an earlier turn of the
    conversation said something about the traveler (``SKIPPED_EARLIER``): the agent saw that
    turn, so its answers can be personal. An earlier turn that only pointed back or named no
    known city does not keep this one out.

    Args:
        question: The traveler's question.
        earlier: The traveler's earlier questions that the agent still holds.
        personal_before: True when an earlier turn of this conversation was about the traveler,
            even one that the agent's window has since dropped.
    """
    if shared_cache_problem(question):
        return SKIPPED_QUESTION
    if personal_before or any(about_you(said) for said in earlier):
        return SKIPPED_EARLIER
    return None


def answer_problem(answer: str, earlier: Iterable[str]) -> str | None:
    """Return why the answer must not be stored in the shared cache, or None when it may be.

    An answer in the first turn has nothing to point back at, so "tap again" there is only
    advice. In a later turn the same words can mean the conversation, so the answer stays out: a
    false match costs one more model call, a miss shows a traveler a turn they never had.

    Args:
        answer: The agent's final text.
        earlier: The traveler's earlier questions in this conversation.
    """
    if any(True for _ in earlier) and ANSWER_POINTS_BACK.search(answer):
        return ANSWER_REFERS_BACK
    return None


def _cities(question: str) -> list[str]:
    """Return the distinct known cities, ignoring case, extra spaces and order."""
    return sorted({city.lower() for city in CITY.findall(_plain(question))})


def _place(words: str, cities: list[str]) -> Place:
    """Return the place ``words`` name; a place with no city takes the question's only city."""
    named = CITY.search(words)
    city = named.group().lower() if named else (cities[0] if len(cities) == 1 else None)
    rest = " ".join(ARTICLES.sub(" ", CITY.sub(" ", words)).lower().split())
    if rest in AIRPORT:
        return Place(city, "airport")
    return Place(city, "city" if rest in CITY_CENTRE else rest)


def _end(found: re.Match, name: str) -> str | None:
    """Return the words of one end of the trip, up to where the place stops, or None."""
    words = found.groupdict().get(name)
    return END_OF_PLACE.split(words, maxsplit=1)[0].strip() if words else None


def trip(question: str) -> Trip | None:
    """Return the trip a directions question asks about, or None when it names none it can read.

    It reads "from A to B", "to B from A", and a move to a place with no start, such as "get to
    B" or "the train to B".
    """
    text = _plain(question)
    found = FROM_TO.search(text) or TO_FROM.search(text) or TO_ONLY.search(text)
    if found is None:
        return None
    origin, destination = _end(found, "origin"), _end(found, "destination")
    cities = _cities(text)
    return Trip(
        _place(origin, cities) if origin else None,
        _place(destination, cities),
        f"from {origin} to {destination}" if origin else f"to {destination}",
    )


def reuse_problem(question: str, stored_question: str) -> str | None:
    """Return why the stored answer must not be reused for ``question``, or None when it may.

    A trip must match the stored question's trip, from the same place to the same place; when
    only one of the two names a trip, they cannot be compared, so the answer is not reused. Two
    questions with no readable trip still have to name the same set of known cities. How
    the traveler goes ("by taxi", "by train") is not compared.
    """
    asked, kept = trip(question), trip(stored_question)
    if asked != kept:
        return OTHER_TRIP if asked and kept else ONE_TRIP
    if _cities(question) != _cities(stored_question):
        return OTHER_CITIES
    return None
