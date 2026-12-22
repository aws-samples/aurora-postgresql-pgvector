"""The lab 2 page: the citations of an answer, the passages they open, and the conversation."""

import re
import sys
from pathlib import Path

import pytest
import streamlit
from streamlit.testing.v1 import AppTest

from workshop_common.tools import rag

ROOT = Path(__file__).resolve().parent.parent
LAB = "02-agentic-rag"
AURORA = "Amazon Aurora FAQs.pdf"
NOTES = "s3://knowledgebase-1/postgresql-16-US.pdf"
SIX_WAYS = "Each 10 GB chunk of your volume is replicated six ways, across three AZs."


@pytest.fixture
def evidence(load_lab_module):
    return load_lab_module(LAB, "evidence")


def search(*hits: dict) -> dict:
    return {"name": "search_documents", "input": {"query": "q"}, "result": {"results": list(hits)}}


def chunk(number: int, distance: float = 0.3, content: str = SIX_WAYS) -> dict:
    return {"source": AURORA, "chunk_no": number, "content": content, "distance": distance}


def kb(content: str, score: float | None = 0.7, uri: str | None = NOTES) -> dict:
    return {"content": content, "source_uri": uri, "score": score}


def turn(question: str, answer: str, *calls: dict) -> list[dict]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer, "calls": list(calls)},
    ]


# --- citations -----------------------------------------------------------------------------------


def test_each_citation_becomes_a_link_and_keeps_its_claim(evidence):
    found = evidence.passages([search(chunk(22), chunk(9))])
    answer = (
        f"Aurora keeps **six copies** [{AURORA}, chunk 22].\n\n"
        f"- **Cost:** it is bundled [{AURORA}, chunk 9].\n"
        "- Nothing to cite here.\n"
    )

    text, citations = evidence.cite(answer, found, 0)

    assert text == (
        "Aurora keeps **six copies** [Chunk 22](#t0-1).\n\n"
        "- **Cost:** it is bundled [Chunk 9](#t0-2).\n"
        "- Nothing to cite here.\n"
    )
    assert [(c.id, c.passage.label) for c in citations] == [
        ("t0-1", "Chunk 22"),
        ("t0-2", "Chunk 9"),
    ]
    assert citations[1].claim == "- **Cost:** it is bundled.\n"


@pytest.mark.parametrize(
    "citation",
    [
        f"[{AURORA}, chunk 22] [{AURORA}, chunk 9]",
        f"[{AURORA}, chunk 22; {AURORA}, chunk 9]",
        f"[{AURORA}, chunks 22 and 9]",
        f"[{AURORA}, chunks 22, 9]",
        f"[{AURORA}, chunk 22, chunk 9]",
        f"[{AURORA}, chunk 22] [{AURORA}, chunk 9] [{AURORA}, chunk 22]",
    ],
)
def test_the_ways_a_model_cites_two_chunks_all_give_two_links(evidence, citation):
    found = evidence.passages([search(chunk(22), chunk(9))])

    text, citations = evidence.cite(f"Six copies {citation}.", found, 3)

    assert text == "Six copies [Chunk 22](#t3-1) [Chunk 9](#t3-2)."
    assert len(citations) == 2


def test_a_citation_no_search_returned_is_a_red_label_not_a_link(evidence):
    found = evidence.passages([search(chunk(22))])

    text, citations = evidence.cite(f"Six [{AURORA}, chunk 99].", found, 0)

    assert text == "Six :red-badge[Chunk 99: no search returned it]."
    assert citations == []


def test_a_uri_citation_takes_the_passage_that_shares_the_claims_words(evidence):
    found = evidence.passages([search(kb("Logical replication."), kb("VACUUM has PROCESS_MAIN."))])

    text, [citation] = evidence.cite(f"VACUUM gains `PROCESS_MAIN` [{NOTES}].", found, 0)

    assert citation.passage.content == "VACUUM has PROCESS_MAIN."
    assert text == "VACUUM gains `PROCESS_MAIN` [Passage 2](#t0-1)."


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "\n\nOne line",
        "1. a\n2. b\n",
        "See [the docs](https://example.com) and [note].\n",
        f"```sql\nSELECT a[1]; -- [{AURORA}, chunk 22]\n\nSELECT 2;\n```\nDone.",
    ],
)
def test_an_answer_without_citations_is_shown_as_written(evidence, answer):
    assert evidence.cite(answer, evidence.passages([search(chunk(22))]), 0) == (answer, [])


def test_an_answer_can_cite_a_passage_of_an_earlier_one(evidence):
    transcript = [
        *turn("How many?", f"Six [{AURORA}, chunk 22].", search(chunk(22))),
        *turn("Say it again", f"Six ways [{AURORA}, chunk 22]."),
    ]

    first, second = evidence.read_answers(transcript)

    assert second.citations[0].passage == first.citations[0].passage
    assert [first.citations[0].id, second.citations[0].id] == ["t0-1", "t1-1"]


# --- the passage and the map ---------------------------------------------------------------------


def test_the_sentence_closest_to_the_claim_is_marked(evidence):
    content = f"Can I share a snapshot? Yes, you can.\n{SIX_WAYS} Storage is self-healing."
    [passage] = evidence.passages([search(chunk(22, content=content))])

    page = evidence.sheet_html(passage, "Aurora replicates each segment six ways", "Note.")

    excerpt, whole = page.split("<details>")
    assert re.findall("<mark>(.*?)</mark>", excerpt) == [SIX_WAYS]
    assert re.findall("<mark>(.*?)</mark>", whole) == [SIX_WAYS]
    assert "Note." in page and "chunk 22" in page


def test_a_claim_that_shares_no_word_marks_nothing_and_says_so(evidence):
    [passage] = evidence.passages([search(chunk(22))])

    page = evidence.sheet_html(passage, "Bananas ripen", "Note.")

    assert "<mark>" not in page and "shares the claim&#x27;s words" in page


def test_a_passage_no_claim_cites_is_not_marked(evidence):
    [passage] = evidence.passages([search(chunk(22))])

    page = evidence.sheet_html(passage, None, "The answer cites no passage.")

    assert "<mark>" not in page and "The answer cites no passage." in page


def test_document_text_and_names_are_escaped(evidence):
    hit = chunk(1, content="<img src=x onerror=alert(1)> six") | {"source": "<b>.pdf"}
    [passage] = evidence.passages([search(hit)])

    drawn = evidence.sheet_html(passage, "six", "") + evidence.field_html({"<b>.pdf": 3})

    assert "<img" not in drawn and "<b>.pdf" not in drawn


def test_the_map_places_a_nearer_passage_nearer_to_the_question(evidence):
    found = evidence.passages([search(chunk(1, 0.5), chunk(2, 0.2), chunk(3, 0.3))])

    drawn = evidence.map_html(found, found[1], [found[1].key], others=94)

    places = dict(re.findall(r"left:([\d.]+)%[^<]*<i></i><span>(Chunk \d)", drawn))
    by_place = [places[place] for place in sorted(places, key=float)]
    assert by_place == ["Chunk 2", "Chunk 3", "Chunk 1"]
    assert "Nearest first: Chunk 2, Chunk 3, Chunk 1" in drawn
    assert drawn.count("class='other'") == 94 and drawn.count("class='beam") == 1


@pytest.mark.parametrize("distances", [[0.3] * 10, [0.3, 0.31, 0.311, 0.312, 0.313, 0.314, 0.9]])
def test_close_matches_keep_their_labels_apart_on_the_map(evidence, distances):
    found = evidence.passages([search(*(chunk(n, d) for n, d in enumerate(distances)))])

    drawn = evidence.map_html(found, None, [])

    spots = re.findall(r"class='hit ' style='left:([\d.]+)%;top:(\d+)px", drawn)
    points = [(float(left) * 5.4, int(top)) for left, top in spots]
    assert len(points) == len(distances) and max(x for x, _ in points) <= 401
    for index, (x, y) in enumerate(points):
        assert all(abs(x - a) >= 70 or abs(y - b) >= 50 for a, b in points[:index])


def test_passages_without_a_score_still_draw_in_the_order_returned(evidence):
    found = evidence.passages([search(kb("a", None), kb("b", None), kb("c", 0.4))])

    drawn = evidence.map_html(found, None, [])

    assert drawn.count("class='hit") == 3 and "nan" not in drawn and "inf" not in drawn


def test_the_panel_opens_on_the_latest_answers_first_citation(evidence):
    transcript = [
        *turn("How many?", f"Six [{AURORA}, chunk 22].", search(chunk(22))),
        *turn("Cost?", f"Bundled [{AURORA}, chunk 9] [{AURORA}, chunk 8].",
              search(chunk(9), chunk(8))),
    ]  # fmt: skip

    panel = evidence.panel_html(evidence.read_answers(transcript), stored=97, intro=True)

    [first] = re.findall(r"id='([\w-]+)'></span><section class='source first'", panel)
    assert first == "t1-1"
    assert re.findall(r"class='anchor' id='([\w-]+)'", panel) == ["t0-1", "t1-1", "t1-2"]
    assert panel.count("class='map intro'") == 1
    for link in ("t0-1", "t1-1", "t1-2"):
        assert f':has(#{link}:target) a[href="#{link}"]' in panel


def test_a_reused_passage_shows_the_search_that_returned_it(evidence):
    transcript = [
        *turn("How many?", f"Six [{AURORA}, chunk 22].", search(chunk(22), chunk(9), chunk(8))),
        *turn("Cost?", "It is bundled.", search(chunk(1))),
        *turn("Say it again", f"Six [{AURORA}, chunk 22]."),
    ]

    panel = evidence.panel_html(evidence.read_answers(transcript), stored=97)

    reused = panel.split("id='t2-1'")[1]
    assert "Nearest first: Chunk 22, Chunk 9, Chunk 8" in reused
    assert reused.count("class='other'") == 94


def test_an_answer_that_cites_nothing_opens_the_nearest_passage_unmarked(evidence):
    transcript = turn("VACUUM?", "Not in the documents.", search(chunk(7, 0.7), chunk(65, 0.69)))

    panel = evidence.panel_html(evidence.read_answers(transcript))

    assert "chunk 65" in panel and "<mark>" not in panel
    assert evidence.NOT_CITED_NOTE in panel


@pytest.mark.parametrize("calls", [[], [search()], [search() | {"result": {"error": "x"}}]])
def test_an_answer_with_no_passages_draws_an_empty_panel(evidence, calls):
    answers = evidence.read_answers(turn("VACUUM?", "No.", *calls))

    assert evidence.panel_html(answers) == "<div class='sources'></div>"


# --- the page in real Streamlit ------------------------------------------------------------------


@pytest.fixture
def page(monkeypatch):
    """Run the lab's app with a finished conversation in its transcript."""
    names = ("app", "agent", "ingest", "evidence")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.delenv("KB_ID", raising=False)
    monkeypatch.setattr(rag, "document_counts", lambda: {"counts": {AURORA: 81}})

    def run(*transcript: dict) -> AppTest:
        app = AppTest.from_file(str(ROOT / LAB / "app.py"), default_timeout=30)
        app.session_state["transcript"] = list(transcript)
        app.run()
        assert not app.exception, [error.value for error in app.exception]
        return app

    yield run
    for name in names:
        sys.modules.pop(name, None)


def finished(*hits: dict) -> dict:
    return search(*hits) | {"outcome": f"{len(hits)} results", "ms": 40}


def drawn_html(app: AppTest) -> str:
    return "".join(html.proto.body for html in app.get("html"))


def test_the_conversation_shows_every_turn_with_links_to_its_sources(page):
    app = page(
        *turn("How many?", f"Six [{AURORA}, chunk 22].", finished(chunk(22))),
        *turn("Cost?", f"Bundled [{AURORA}, chunk 9].", finished(chunk(9))),
    )

    shown = [text.value for text in app.markdown]
    assert "Six [Chunk 22](#t0-1)." in shown and "Bundled [Chunk 9](#t1-1)." in shown
    assert [message.name for message in app.chat_message] == ["user", "assistant"] * 2
    assert "id='t0-1'" in drawn_html(app) and "id='t1-1'" in drawn_html(app)


def test_a_question_already_asked_is_not_suggested_again(page):
    app = page(*turn("How many copies of my data does Aurora keep?", "Six."))

    suggested = [button.label for button in app.button if str(button.key).startswith("next-")]
    assert len(suggested) == 3 and not any("How many copies" in label for label in suggested)


def test_the_start_screen_shows_the_documents_and_the_suggestions(page):
    app = page()

    assert "class='field'" in drawn_html(app) and "81" in drawn_html(app)
    assert len([button for button in app.button if str(button.key).startswith("start-")]) == 4


# --- the stylesheet ------------------------------------------------------------------------------


def test_every_streamlit_name_the_stylesheet_uses_is_in_the_installed_streamlit():
    """A Streamlit upgrade that renames a part would drop its styling without an error."""
    style = (ROOT / LAB / "evidence.css").read_text()
    scripts = Path(streamlit.__file__).parent / "static" / "static" / "js"
    shipped = "".join(path.read_text(errors="ignore") for path in scripts.glob("*.js"))

    names = set(re.findall(r'data-testid="(\w+)"', style))
    missing = {name for name in names if name not in shipped}

    assert len(names) > 10 and not missing


def test_all_motion_stops_for_people_who_ask_for_less():
    style = (ROOT / LAB / "evidence.css").read_text()

    reduced = style.split("prefers-reduced-motion: reduce")[1]
    assert "animation: none" in reduced and "transition: none" in reduced
