"""Tests for participant-facing text that the workshop pages quote: questions, names, files."""

import json
import re
from pathlib import Path

import pytest

from workshop_common.tools.products import HNSW_EF_SEARCH

REPO = Path(__file__).resolve().parent.parent
LAB2_QUESTION = "Which VACUUM options are new in PostgreSQL 16?"


@pytest.mark.parametrize("relative", ["02-agentic-rag/README.md", "02-agentic-rag/agent.py"])
def test_lab_2_asks_the_question_the_release_notes_answer(relative):
    text = (REPO / relative).read_text(encoding="utf-8")

    assert f'--kb "{LAB2_QUESTION}"' in text
    assert "What does VACUUM do" not in text
    assert "What does the VACUUM command do" not in text


def test_the_lab_2_readme_calls_the_pdf_the_postgresql_16_release_notes():
    text = (REPO / "02-agentic-rag/README.md").read_text(encoding="utf-8")

    assert "the PostgreSQL 16 release notes" in text
    for paragraph in text.split("\n\n"):
        if "postgresql-16-US.pdf" in paragraph:
            assert "PostgreSQL 16 release notes" in " ".join(paragraph.split()), paragraph


def test_the_lab_1_text_states_the_ef_search_the_tool_sets():
    notebook = json.loads(
        (REPO / "01-pgvector-fundamentals/pgvector-fundamentals.ipynb").read_text(encoding="utf-8")
    )
    markdown = " ".join(
        " ".join("".join(cell["source"]).split())
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    readme = (REPO / "01-pgvector-fundamentals/README.md").read_text(encoding="utf-8")

    stated = re.findall(r"sets `hnsw\.ef_search` to (\d+)", markdown)
    stated += re.findall(r"SET LOCAL hnsw\.ef_search = (\d+)", readme)

    assert len(stated) == 3, stated
    assert set(stated) == {str(HNSW_EF_SEARCH)}
