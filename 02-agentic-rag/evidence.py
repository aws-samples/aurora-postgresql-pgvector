"""What the lab 2 app shows with an answer: its citations as links, their passages and a map.

``cite`` turns the citations of a finished answer into links to the passages the tools returned.
``panel_html`` draws those passages, each over a map of its search, as plain HTML elements for
``st.html``, which removes SVG and scripts. A citation is a link to ``#<id>``, and CSS shows the
passage with that id (``:target``), so choosing one needs no script and no Streamlit rerun, and
cannot stop an answer. ``evidence.css`` holds the look and the motion. Nothing here imports
Streamlit, and every text from a document or the model is HTML-escaped.
"""

import math
import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import PurePosixPath

BRACKET = re.compile(r"\s*\[([^\[\]]+)\](?!\()")
CHUNKS = re.compile(
    r"([^;]*?),?\s*\bchunks?\s+(\d+(?:\s*(?:,|and|&|,\s*and)\s*\d+)*)", re.IGNORECASE
)
URI = re.compile(r"^(?:s3|https?)://\S+$")
LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
SENTENCE_END = re.compile(r"(?<=[.?!])\s+")
WORD = re.compile(r"[a-z0-9_]+")
COMMON_WORDS = frozenset(
    "a an and are as at be by can for from in is it its of on or that the this to up with you "
    "your so".split()
)
LONG_SENTENCE = 40
WINDOW = 25
MAP_WIDTH = 540
QUESTION_AT = (36, 125)
RETURNED = (115, 400)
OTHERS = (445, 530)
# The rows passages take in turn. With MIN_GAP between ranks, two labels on one row are 72 apart.
HEIGHTS = (98, 214, 40, 156)
MIN_GAP = 18
FIELD_SIZE = (900, 330)
# Where the start screen puts each document's dots: centre x, centre y and radius.
FIELD_SPOTS = ((235, 150, 132), (490, 180, 66), (380, 285, 34), (90, 290, 34))
KNOWLEDGE_BASE_SPOT = (705, 150, 104)
KNOWLEDGE_BASE_DOTS = 46
MAX_DOTS = 120
CITED_NOTE = "The closest wording is marked. Does it support the claim?"
NOT_CITED_NOTE = "The answer cites no passage. This is the nearest one the search returned."
CHOSEN_LINK = "background: #FF9500 !important; color: #1B0E04 !important;"


@dataclass(frozen=True)
class Passage:
    """One passage a retriever returned.

    Attributes:
        key: Identifies the passage within a turn.
        source: The chunk's file name, or the Knowledge Base passage's URI (None without one).
        label: What its button and the map call it, such as ``Chunk 22`` or ``Passage 1``.
        content: The passage text.
        value: Its cosine distance or its relevance score, or None when there is none.
        nearness: The value turned so that a smaller number is a better match, or None.
        call: The index of the tool call that returned it.
        in_aurora: Whether it is a chunk of ``rag.documents``, not a Knowledge Base passage.
    """

    key: str
    source: str | None
    label: str
    content: str
    value: float | None
    nearness: float | None
    call: int
    in_aurora: bool = False

    @property
    def name(self) -> str:
        """The file name alone, without a URI's bucket and path."""
        return PurePosixPath(self.source).name if self.source else "Knowledge Base"


@dataclass(frozen=True)
class Citation:
    """A citation of a returned passage: its link's id, the passage and the claim that cites it."""

    id: str
    passage: Passage
    claim: str


@dataclass(frozen=True)
class Answer:
    """A finished answer: its Markdown with linked citations, those, and what its tools returned."""

    text: str
    citations: tuple[Citation, ...]
    found: tuple[Passage, ...]


def read_answers(transcript: Sequence[dict]) -> list[Answer]:
    """Return each answer of the transcript. An answer may cite a passage of an earlier one."""
    answers: list[Answer] = []
    known: list[Passage] = []
    for number, turn in enumerate(turn for turn in transcript if turn["role"] == "assistant"):
        found = passages(turn.get("calls", []))
        text, citations = cite(turn["content"], found + known, number)
        answers.append(Answer(text, tuple(citations), tuple(found)))
        known = found + known
    return answers


def passages(calls: Sequence[dict]) -> list[Passage]:
    """Return each passage the calls returned, once, in the order the tools returned them."""
    found: dict[str, Passage] = {}
    for index, call in enumerate(calls):
        for rank, hit in enumerate(call["result"].get("results", []), start=1):
            passage = _chunk(hit, index) if "chunk_no" in hit else _kb_passage(hit, index, rank)
            found.setdefault(passage.key, passage)
    return list(found.values())


def _chunk(hit: dict, call: int) -> Passage:
    distance = hit["distance"]
    return Passage(
        key=f"{hit['source']}#{hit['chunk_no']}",
        source=hit["source"],
        label=f"Chunk {hit['chunk_no']}",
        content=hit["content"],
        value=distance,
        nearness=distance,
        call=call,
        in_aurora=True,
    )


def _kb_passage(hit: dict, call: int, rank: int) -> Passage:
    score = hit.get("score")
    return Passage(
        key=f"{hit.get('source_uri')}#{hit['content']}",
        source=hit.get("source_uri"),
        label=f"Passage {rank}",
        content=hit["content"],
        value=score,
        nearness=None if score is None else 1 - score,
        call=call,
    )


def nearest(found: Iterable[Passage]) -> list[Passage]:
    """Return the passages from the best match to the worst, those without a score last."""
    return sorted(found, key=_nearness)


# --- the answer's citations --------------------------------------------------------------------


def cite(answer: str, found: Sequence[Passage], turn: int) -> tuple[str, list[Citation]]:
    """Return ``answer`` with a link in place of each citation, and what the links show.

    A citation of a passage no tool returned becomes a red label that says so, not a link.

    Args:
        answer: The finished answer, in Markdown.
        found: The passages the conversation's tools returned, the latest turn's first.
        turn: The answer's place in the conversation, which keeps the links' ids unique.
    """
    shown: list[str] = []
    citations: list[Citation] = []
    for block in _blocks(answer):
        if block.lstrip().startswith("```"):
            shown.append(block)
            continue
        claim = BRACKET.sub("", block)
        linked: set[str] = set()

        def link(match: re.Match, claim: str = claim, linked: set[str] = linked) -> str:
            cited = _resolve(match.group(1).strip(), claim, found)
            labels = []
            for label, passage in cited:
                key = passage.key if passage else label
                if key in linked:
                    continue
                linked.add(key)
                if passage is None:
                    labels.append(f":red-badge[{label}: no search returned it]")
                    continue
                citations.append(Citation(f"t{turn}-{len(citations) + 1}", passage, claim))
                labels.append(f"[{label}](#{citations[-1].id})")
            return "".join(f" {label}" for label in labels) if cited else match.group(0)

        shown.append(BRACKET.sub(link, block))
    return "".join(shown), citations


def _blocks(answer: str) -> list[str]:
    """Return the paragraphs, list items and code blocks of ``answer``, line breaks included."""
    blocks: list[str] = []
    fenced = False
    new = True
    for line in answer.splitlines(keepends=True):
        starts = not fenced and (new or bool(LIST_ITEM.match(line)))
        if not blocks or (line.strip() and starts):
            blocks.append(line)
        else:
            blocks[-1] += line
        if line.lstrip().startswith("```"):
            fenced = not fenced
        new = not line.strip()
    return blocks


def _resolve(inner: str, claim: str, found: Sequence[Passage]) -> list[tuple[str, Passage | None]]:
    """Return the label and passage of each thing a bracket cites, or nothing.

    A bracket can hold ``source, chunk N``, several of them, or a source URI. A URI has many
    passages, so it stands for the one that shares the most words with the claim.
    """
    if URI.match(inner):
        same = [passage for passage in found if passage.source == inner]
        if not same:
            return [(PurePosixPath(inner).name, None)]
        best = max(same, key=lambda passage: _overlap(passage.content, claim))
        return [(best.label, best)]
    cited = []
    source = ""
    for match in CHUNKS.finditer(inner):
        source = match.group(1).strip(" ,") or source
        for number in re.findall(r"\d+", match.group(2)):
            key = f"{source}#{number}"
            passage = next((passage for passage in found if passage.key == key), None)
            cited.append((f"Chunk {number}", passage))
    return cited if source else []


def _words(text: str) -> set[str]:
    return set(WORD.findall(text.lower())) - COMMON_WORDS


def _overlap(text: str, claim: str) -> float:
    """Return how much of ``claim``'s wording ``text`` shares, for its length."""
    words = _words(text)
    return len(words & _words(claim)) / math.sqrt(len(words)) if words else 0.0


def _sentences(content: str) -> list[str]:
    """Return the passage's sentences on one line each, a long one (a table) cut into windows."""
    sentences = []
    for sentence in SENTENCE_END.split(" ".join(content.split())):
        words = sentence.split(" ")
        step = WINDOW if len(words) > LONG_SENTENCE else len(words)
        sentences += [" ".join(words[at : at + step]) for at in range(0, len(words), step)]
    return sentences


# --- the evidence as HTML ------------------------------------------------------------------------


def panel_html(answers: Sequence[Answer], *, stored: int = 0, intro: bool = False) -> str:
    """Return the sources of the conversation, of which CSS shows one at a time.

    That is the one whose link was chosen last, else the latest answer's first citation, else
    (it cites nothing) the nearest passage its searches returned.

    Args:
        answers: The conversation's answers, the latest last.
        stored: How many chunks ``rag.documents`` holds.
        intro: Whether the latest answer is new, so its search and its passage play in.
    """
    latest = answers[-1]
    first = latest.citations[0].id if latest.citations else None
    sources = []
    if first is None and latest.found:
        body = _source(nearest(latest.found)[0], None, latest, stored=stored, intro=intro)
        sources.append(f"<section class='source first'>{body}</section>")
    for answer in answers:
        for citation in answer.citations:
            is_first = citation.id == first
            # The answer whose search returned the passage: this one, or the latest one before it.
            origin = next(
                other for other in (answer, *reversed(answers)) if citation.passage in other.found
            )
            body = _source(
                citation.passage, citation.claim, origin, stored=stored, intro=intro and is_first
            )
            sources.append(
                f"<span class='anchor' id='{citation.id}'></span>"
                f"<section class='source {'first' if is_first else ''}'>{body}</section>"
            )
    return f"<div class='sources'>{''.join(sources)}</div>{_link_style(answers, first)}"


def _source(
    passage: Passage, claim: str | None, answer: Answer, *, stored: int, intro: bool
) -> str:
    """Return a passage over the map of the search of ``answer`` that returned it."""
    returned = [other for other in answer.found if other.call == passage.call]
    others = max(0, stored - len(returned)) if passage.in_aurora else 0
    cited = {citation.passage.key for citation in answer.citations}
    note = CITED_NOTE if claim else NOT_CITED_NOTE
    return sheet_html(passage, claim, note) + map_html(
        returned, passage, cited, others=others, intro=intro
    )


def _link_style(answers: Sequence[Answer], first: str | None) -> str:
    """Return the CSS that marks the link of the source on show."""
    ids = [citation.id for answer in answers for citation in answer.citations]
    page = '[data-testid="stApp"]'
    chosen = [f'{page}:has(#{link}:target) a[href="#{link}"]' for link in ids]
    if first is not None:
        chosen.append(f'{page}:not(:has(.anchor:target)) a[href="#{first}"]')
    return f"<style>{','.join(chosen)}{{{CHOSEN_LINK}}}</style>" if chosen else ""


def sheet_html(passage: Passage, claim: str | None, note: str) -> str:
    """Return the passage as a page: the sentence closest to ``claim`` marked, with its context.

    The mark compares words only, so it shows where to look. It does not prove the claim.

    Args:
        passage: The passage to show.
        claim: The claim that cites it, or None when no claim does: then nothing is marked.
        note: The line under the passage, unless the claim shares no word with it.
    """
    sentences = _sentences(passage.content)
    scores = [_overlap(sentence, claim or "") for sentence in sentences]
    shown = [escape(sentence) for sentence in sentences]
    best = scores.index(max(scores))
    if scores[best]:
        shown[best] = f"<mark>{shown[best]}</mark>"
        nearby = shown[max(0, best - 1) : best + 2]
    else:
        nearby = shown[:3]
    if claim and not scores[best]:
        note = "No sentence here shares the claim's words. Read the whole passage."
    title = f"<strong>{escape(passage.name)}</strong>, {passage.label.lower()}"
    whole = "" if len(nearby) == len(shown) else (
        f"<details><summary>Whole passage</summary><p>{' '.join(shown)}</p></details>"
    )  # fmt: skip
    return (
        f"<article class='sheet'><h4>{title}</h4><p>{' '.join(nearby)}</p>"
        f"<p class='note'>{escape(note)}</p>{whole}</article>"
    )


def map_html(
    returned: Sequence[Passage],
    picked: Passage | None,
    cited: Iterable[str],
    *,
    others: int = 0,
    intro: bool = False,
) -> str:
    """Return one search as a map: the question on the left and better matches nearer to it.

    The passages' order and spacing follow their distance (or score). The chunks the search left
    out are all farther away, so they share a band on the right in no particular order.

    Args:
        returned: The passages one search returned.
        picked: The passage the page shows.
        cited: The keys of the passages the answer cites.
        others: How many stored chunks the search did not return.
        intro: Whether to play the search: a wave, then each passage from the nearest on.
    """
    ordered = nearest(returned)
    cited = set(cited)
    beams, dots = [], []
    for rank, (passage, x) in enumerate(zip(ordered, _positions(ordered))):
        y = HEIGHTS[rank % len(HEIGHTS)]
        kind = "picked" if passage == picked else "cited" if passage.key in cited else ""
        delay = f"--d:{0.35 + rank * 0.16:.2f}s"
        if passage.key in cited:
            beams.append(_beam(x, y, kind, delay))
        value = "" if passage.value is None else f"<em>{passage.value:.3f}</em>"
        dots.append(
            f"<div class='hit {kind}' style='left:{x / MAP_WIDTH:.1%};top:{y}px;{delay}'><i></i>"
            f"<span>{escape(passage.label)}</span>{value}</div>"
        )
    label = escape("Nearest first: " + ", ".join(passage.label for passage in ordered), quote=True)
    return (
        "<p class='caption'>What this search returned. Closer to <b>?</b> is a better match.</p>"
        f"<div class='map {'intro' if intro else ''}' role='img' aria-label='{label}'>{_waves()}"
        f"{_other_dots(others)}{''.join(beams)}<b class='question'>?</b>{''.join(dots)}</div>"
    )


def searching_html(stored: int) -> str:
    """Return the map while the agent works: every stored chunk, and a wave that repeats."""
    return (
        "<div class='map searching' role='img' aria-label='Searching the documents'>"
        f"{_waves()}{_other_dots(stored, across=(110, 530))}<b class='question'>?</b></div>"
    )


def _waves() -> str:
    return "".join(f"<b class='wave' style='--d:{turn * 0.25:.2f}s'></b>" for turn in range(3))


def _nearness(passage: Passage) -> float:
    return math.inf if passage.nearness is None else passage.nearness


def _positions(ordered: Sequence[Passage]) -> list[float]:
    """Return each passage's x over ``RETURNED``: by nearness, ``MIN_GAP`` apart, or by rank."""
    start, end = RETURNED
    values = [_nearness(passage) for passage in ordered]
    if math.inf in values or values[-1] == values[0]:
        values = [float(rank) for rank in range(len(ordered))]
    span = (values[-1] - values[0]) or 1.0
    places: list[float] = []
    for rank, value in enumerate(values):
        place = start + (value - values[0]) / span * (end - start)
        after = places[-1] + MIN_GAP if places else start
        room_left = end - (len(values) - 1 - rank) * MIN_GAP
        places.append(min(max(place, after), room_left))
    return places


def _beam(x: float, y: float, kind: str, delay: str) -> str:
    across, down = x - QUESTION_AT[0], y - QUESTION_AT[1]
    angle = math.degrees(math.atan2(down, across))
    return (
        f"<b class='beam {kind}' style='width:{math.hypot(across, down) / MAP_WIDTH:.1%};"
        f"rotate:{angle:.1f}deg;{delay}'></b>"
    )


def _other_dots(count: int, across: tuple[int, int] = OTHERS) -> str:
    place = random.Random(4)
    return "".join(
        f"<i class='other' style='left:{place.uniform(*across) / MAP_WIDTH:.1%};"
        f"top:{place.uniform(15, 235):.0f}px'></i>"
        for _ in range(min(count, MAX_DOTS))
    )


def document_class(source: str) -> str:
    """Return the CSS class of a document's dots, which a suggested question lights up."""
    name = source.lower()
    return next((known for known in ("aurora", "bedrock") if known in name), "other-document")


def field_html(counts: dict[str, int]) -> str:
    """Return the start screen's picture: a dot per stored chunk, grouped by document.

    The Knowledge Base manages its own chunks, so its rings are a symbol, not a count.

    Args:
        counts: The number of chunks of each document in ``rag.documents``, the largest first.
    """
    groups = [
        _dots(document_class(source), count, spot, PurePosixPath(source).stem)
        for (source, count), spot in zip(counts.items(), FIELD_SPOTS)
    ]
    groups.append(_dots("kb", KNOWLEDGE_BASE_DOTS, KNOWLEDGE_BASE_SPOT, "Knowledge Base"))
    stored = ", ".join(f"{source} {count}" for source, count in counts.items())
    label = escape(f"Stored chunks by document: {stored}", quote=True)
    return f"<div class='field' role='img' aria-label='{label}'>{''.join(groups)}</div>"


def _dots(kind: str, count: int, spot: tuple[int, int, int], name: str) -> str:
    """Return a group of dots in a sunflower spiral around ``spot``, with its name below."""
    place = random.Random(name)
    centre_x, centre_y, radius = spot
    width, height = FIELD_SIZE
    shown = min(count, MAX_DOTS)
    dots = []
    for number in range(shown):
        out, angle = radius * math.sqrt((number + 0.5) / shown), number * 2.39996
        x = centre_x + out * math.cos(angle) + place.uniform(-5, 5)
        y = centre_y + out * math.sin(angle) + place.uniform(-5, 5)
        dots.append(
            f"<i style='left:{x / width:.1%};top:{y / height:.1%};--s:{place.uniform(6, 11):.0f}px;"
            f"--d:{place.uniform(0, 5):.1f}s;--in:{out / 160:.2f}s'></i>"
        )
    below = (centre_y + radius + 26) / height
    return (
        f"<div class='{kind}'>{''.join(dots)}<span style='left:{centre_x / width:.1%};"
        f"top:{below:.1%}'>{escape(name)}</span></div>"
    )
