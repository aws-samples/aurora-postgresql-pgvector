"""Each lab's steps drawn by real Streamlit (AppTest), for every kind of outcome a step can have.

The app tests replace Streamlit with a recording double, which accepts any argument. These run
the lab's own ``show_tool_calls`` in a Streamlit script, so a value Streamlit cannot draw (rows
a table cannot hold, for example) fails here as it would in the browser.
"""

import importlib
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from workshop_common.streamlit_ui import escape

ROOT = Path(__file__).resolve().parent.parent
LAB_MODULES = (
    "app", "agent", "ingest", "evidence", "cache", "reuse", "orchestrator", "specialists",
)  # fmt: skip
FAILED = {"error": "the server refused the call", "fix": "Check the setting, then ask again."}
CITED_PRODUCT = "product 42: Quiet Keyboard"
UNCITED_PRODUCT = "product 7: Loud Keyboard"


def step(name: str, arguments: dict, result: dict, outcome: str) -> dict:
    """Return a finished tool call as the chat loop stores it."""
    return {"name": name, "input": arguments, "result": result, "outcome": outcome, "ms": 42}


def chunk(distance: float) -> dict:
    return {"source": "Aurora.pdf", "chunk_no": 3, "distance": distance, "content": "Six copies"}


LAB_STEPS = {
    "02-agentic-rag": [
        step("search_documents", {"query": "copies"}, {"results": [chunk(0.18)]}, "1 result"),
        step("search_documents", {"query": "nothing"}, {"results": []}, "0 results"),
        step("search_documents", {"query": "copies"}, FAILED, f"error: {FAILED['error']}"),
        step(
            "retrieve_from_knowledge_base",
            {"query": "storage"},
            {
                "results": [
                    {"content": "Storage grows.", "source_uri": "s3://kb/a.pdf", "score": 0.71},
                    {"content": "No score.", "source_uri": None, "score": None},
                ]
            },
            "2 results",
        ),
    ],
    "03-aurora-ml": [
        step(
            "search_movies",
            {"query": "heist"},
            {"results": [{"id": 1, "title": "Heat", "distance": 0.2, "overview": "A heist."}]},
            "1 result",
        ),
        step(
            "recommend_movies",
            {"query": "heist"},
            {"results": [{"id": 1, "title": "Heat", "distance": 0.2}, {"id": 2, "title": "Up"}]},
            "2 results",
        ),
        step("search_movies", {"query": "nothing"}, {"results": []}, "0 results"),
        step(
            "summarize_reviews",
            {"movie_id": 1},
            {"title": "Heat", "summary": "Tense *and* long."},
            "summary",
        ),
        step("summarize_reviews", {"movie_id": 9}, FAILED, f"error: {FAILED['error']}"),
    ],
    "04-mcp-data-agent": [
        step(
            "run_query",
            {"sql": "SELECT region, revenue FROM orders_by_region"},
            {"rows": [{"region": "west", "revenue": 10.5}, {"region": "east", "revenue": "n/a"}]},
            "2 rows",
        ),
        step("run_query", {"sql": "SELECT 1 WHERE false"}, {"rows": []}, "0 rows"),
        step(
            "run_query",
            {"sql": "SELECT * FROM lake_orders"},
            {"rows": [{"category": "Books"}, 5, "x"]},
            "3 rows",
        ),
        step("run_query", {"sql": "SELEC"}, FAILED, f"error: {FAILED['error']}"),
        step(
            "get_table_schema",
            {"table_name": "orders_by_region"},
            {"rows": [{"column": "region", "type": "text"}]},
            "1 row",
        ),
    ],
    "05-valkey-cache-memory": [
        step(
            "semantic_cache",
            {"query": "Airport to city?"},
            {"hit": True, "similarity": 0.97, "matched_question": "Airport to Sydney?"},
            "hit, similarity 0.97, 8 ms",
        ),
        step(
            "semantic_cache",
            {"query": "Busy airport?"},
            {"hit": False, "similarity": 0.85, "nearest_question": "Is Sydney airport busy?"},
            "miss, nearest stored question at similarity 0.85 (needs 0.90), 9 ms",
        ),
        step(
            "semantic_cache",
            {"query": "First question"},
            {"hit": False, "similarity": None},
            "miss, the cache holds no question yet, 5 ms",
        ),
        step("semantic_cache", {"query": "q"}, FAILED, f"error: {FAILED['error']}"),
        step(
            "search_travel_knowledge",
            {"query": "airport"},
            {"results": [{"category": "transport", "content": "Take the train.", "distance": 0.2}]},
            "1 result",
        ),
        step("search_travel_knowledge", {"query": "none"}, {"results": []}, "0 results"),
        step("search_travel_knowledge", {"query": "q"}, FAILED, f"error: {FAILED['error']}"),
        step("agent", {"query": "q"}, {"seconds": 2.5}, "answered in 2.5 s, stored"),
    ],
    "06-capstone-multi-agent": [
        step(
            "ask_catalog",
            {"question": "Which keyboard is quiet?"},
            {
                "answer": "The *Quiet* Keyboard.",
                "tool_calls": [
                    {"name": "search_products", "input": {"query": "quiet"}, "outcome": "1 result"},
                    {"name": "search_products", "input": {}, "outcome": "0 results"},
                    {"name": "run_query", "input": {"sql": "SELEC"}, "outcome": "error: syntax"},
                ],
                "cited": [CITED_PRODUCT],
                "candidates": [CITED_PRODUCT, UNCITED_PRODUCT],
            },
            "3 tool calls, 1 cited, 2 candidates",
        ),
        step("ask_knowledge", {"question": "What is Aurora?"}, FAILED, f"error: {FAILED['error']}"),
        step(
            "ask_analytics",
            {"question": "Revenue?"},
            {"answer": "None found.", "tool_calls": [], "cited": [], "candidates": []},
            "0 tool calls, 0 cited, 0 candidates",
        ),
        {"name": "turn", "input": {}, "result": {}, "outcome": "2.0 s including the specialists"},
    ],
}


def draw_twice(calls: list[dict]) -> None:
    """The AppTest script: draw the steps as a replayed turn, then as a live one."""
    import app

    app.show_tool_calls(calls)
    app.show_tool_calls(calls, live=True)


@pytest.fixture
def lab_on_path(request, monkeypatch):
    """Put the lab directory first on ``sys.path`` with no other lab's modules loaded."""
    lab = request.param
    for name in LAB_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(ROOT / lab))
    yield lab
    for name in LAB_MODULES:
        sys.modules.pop(name, None)


@pytest.mark.parametrize("lab_on_path", list(LAB_STEPS), indirect=True)
def test_every_kind_of_step_draws_in_real_streamlit_live_and_replayed(lab_on_path):
    calls = LAB_STEPS[lab_on_path]
    steps = [call for call in calls if call["name"] != "turn"]

    app = AppTest.from_function(draw_twice, args=(calls,), default_timeout=30).run()

    assert not app.exception, [error.value for error in app.exception]
    assert len(app.expander) == 2 * len(steps)


@pytest.mark.parametrize("lab_on_path", ["06-capstone-multi-agent"], indirect=True)
def test_a_capstone_step_draws_what_the_answer_cites_apart_from_what_it_only_retrieved(
    lab_on_path,
):
    calls = LAB_STEPS[lab_on_path]
    lab_app = importlib.import_module("app")
    orchestrator = importlib.import_module("orchestrator")
    for call in calls[:-1]:
        assert call["outcome"] == orchestrator.describe_specialist(call["result"])

    app = AppTest.from_function(draw_twice, args=(calls,), default_timeout=30).run()

    assert not app.exception, [error.value for error in app.exception]
    shown = [element.value for element in app.markdown]
    for title, label in ((lab_app.CITED, CITED_PRODUCT), (lab_app.UNCITED, UNCITED_PRODUCT)):
        heading = f":gray[:small[{title}]]"
        assert shown.count(heading) == 2, (title, shown)
        assert shown[shown.index(heading) + 1] == f"- {escape(label)}"
