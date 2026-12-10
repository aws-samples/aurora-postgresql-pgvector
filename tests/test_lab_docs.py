"""Tests for participant-facing text that the workshop pages quote: questions, names, files."""

from pathlib import Path

import pytest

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
