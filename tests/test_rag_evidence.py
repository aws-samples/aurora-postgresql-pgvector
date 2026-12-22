"""The lab 2 evidence view: the claims of an answer, the passages they cite, and the page."""

import re
from pathlib import Path

import pytest
import streamlit
from streamlit.testing.v1 import AppTest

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


def cited(blocks) -> list[tuple[str, list[str]]]:
    return [(block.text.strip(), [c.label for c in block.citations]) for block in blocks]


# --- claims --------------------------------------------------------------------------------------


def test_each_cited_paragraph_and_list_item_is_a_claim_without_its_citation(evidence):
    found = evidence.passages([search(chunk(22), chunk(9))])
    answer = (
        f"Aurora keeps **six copies** [{AURORA}, chunk 22].\n\n"
        f"- **Cost:** it is bundled [{AURORA}, chunk 9].\n"
        "- Nothing to cite here.\n"
    )

    assert cited(evidence.claims(answer, found)) == [
        ("Aurora keeps **six copies**.", ["Chunk 22"]),
        ("**Cost:** it is bundled.", ["Chunk 9"]),
        ("- Nothing to cite here.", []),
    ]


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
def test_the_ways_a_model_cites_two_chunks_all_give_two_buttons(evidence, citation):
    found = evidence.passages([search(chunk(22), chunk(9))])

    [block] = evidence.claims(f"Six copies {citation}.", found)

    assert [c.passage.label for c in block.citations] == ["Chunk 22", "Chunk 9"]
    assert "[" not in block.text


def test_a_citation_no_search_returned_has_no_passage(evidence):
    [block] = evidence.claims(f"Six [{AURORA}, chunk 99].", evidence.passages([search(chunk(22))]))

    assert [(c.label, c.passage) for c in block.citations] == [("Chunk 99", None)]


def test_a_uri_citation_takes_the_passage_that_shares_the_claims_words(evidence):
    found = evidence.passages([search(kb("Logical replication."), kb("VACUUM has PROCESS_MAIN."))])

    [block] = evidence.claims(f"VACUUM gains `PROCESS_MAIN` [{NOTES}].", found)

    assert block.citations[0].passage.content == "VACUUM has PROCESS_MAIN."


def test_links_brackets_and_code_are_not_citations(evidence):
    answer = (
        "See [the docs](https://example.com) and [note].\n\n"
        f"```sql\nSELECT a[1]; -- [{AURORA}, chunk 22]\n\nSELECT 2;\n```\n"
    )

    [block] = evidence.claims(answer, evidence.passages([search(chunk(22))]))

    assert block.text == answer and block.citations == ()


@pytest.mark.parametrize("answer", ["", "\n\n", "One line", "1. a\n2. b\n"])
def test_an_answer_without_citations_is_kept_as_written(evidence, answer):
    assert "".join(block.text for block in evidence.claims(answer, [])) == answer.strip("\n") + (
        "\n" if answer.strip() and answer.endswith("\n") else ""
    )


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


# --- the page in real Streamlit ------------------------------------------------------------------


@pytest.fixture
def page(monkeypatch):
    """Run the lab's app with a finished turn in its transcript."""
    from workshop_common.tools import rag

    for name in ("app", "agent", "ingest", "evidence"):
        monkeypatch.delitem(__import__("sys").modules, name, raising=False)
    monkeypatch.delenv("KB_ID", raising=False)
    monkeypatch.setattr(rag, "document_counts", lambda: {"counts": {AURORA: 81}})

    def run(*turns: tuple[str, str, list[dict]]) -> AppTest:
        app = AppTest.from_file(str(ROOT / LAB / "app.py"), default_timeout=30)
        app.session_state["transcript"] = [
            turn
            for question, answer, calls in turns
            for turn in (
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer, "calls": calls},
            )
        ]
        app.run()
        assert not app.exception, [error.value for error in app.exception]
        return app

    yield run
    for name in ("app", "agent", "ingest", "evidence"):
        __import__("sys").modules.pop(name, None)


def finished(*hits: dict) -> dict:
    return search(*hits) | {"outcome": f"{len(hits)} results", "ms": 40}


def sheet(app: AppTest) -> str:
    return next(html.proto.body for html in app.get("html") if "class='sheet'" in html.proto.body)


def test_choosing_a_citation_shows_its_passage(page):
    other = chunk(9, 0.4, "Replication is bundled into the price.")
    answer = f"Six ways [{AURORA}, chunk 22].\n\nIt is bundled [{AURORA}, chunk 9]."
    app = page(("How many?", answer, [finished(chunk(22), other)]))
    assert "chunk 22" in sheet(app)

    next(button for button in app.button if button.label == "Chunk 9").click().run()

    assert not app.exception
    assert "chunk 9" in sheet(app) and "<mark>Replication is bundled" in sheet(app)


def test_a_citation_no_search_returned_cannot_be_opened(page):
    app = page(("How many?", f"Six [{AURORA}, chunk 99].", [finished(chunk(22))]))

    [button] = [button for button in app.button if button.label == "Chunk 99"]
    assert button.disabled and "Do not trust the claim" in button.help


def test_an_answer_can_cite_a_passage_of_an_earlier_turn(page):
    app = page(
        ("How many?", f"Six [{AURORA}, chunk 22].", [finished(chunk(22))]),
        ("Say it again", f"Six ways [{AURORA}, chunk 22].", []),
    )

    assert "chunk 22" in sheet(app)
    assert [box.label for box in app.expander][-2:][0].startswith("Earlier in this conversation: 1")


@pytest.mark.parametrize("calls", [[], [finished()], [search() | {"outcome": "error: x",
    "result": {"error": "no table", "fix": "Run ingest.py."}}]])  # fmt: skip
def test_an_answer_with_no_passage_draws_without_an_evidence_column(page, calls):
    app = page(("How many?", "The documents do not say.", calls))

    assert not [html for html in app.get("html") if "class='sheet'" in html.proto.body]


def test_a_question_already_asked_is_not_suggested_again(page):
    app = page(("How many copies of my data does Aurora keep?", "Six.", []))

    suggested = [button.label for button in app.button if str(button.key).startswith("next-")]
    assert len(suggested) == 3 and not any("How many copies" in label for label in suggested)


# --- the stylesheet ------------------------------------------------------------------------------


def test_every_streamlit_name_the_stylesheet_uses_is_in_the_installed_streamlit():
    """A Streamlit upgrade that renames a part would drop its styling without an error."""
    style = (ROOT / LAB / "evidence.css").read_text()
    scripts = Path(streamlit.__file__).parent / "static" / "static" / "js"
    shipped = "".join(path.read_text(errors="ignore") for path in scripts.glob("*.js"))

    names = set(re.findall(r'data-testid="(\w+)"', style)) | {"stMain"}
    missing = {name for name in names if name not in shipped}

    assert len(names) > 10 and not missing


def test_all_motion_stops_for_people_who_ask_for_less():
    style = (ROOT / LAB / "evidence.css").read_text()

    reduced = style.split("prefers-reduced-motion: reduce")[1]
    assert "animation: none" in reduced and "transition: none" in reduced
