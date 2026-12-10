"""Tests for workshop_common.chunking."""

import pytest

from workshop_common.chunking import chunk_text


@pytest.mark.parametrize("text", ["", "   \n\n  "])
def test_empty_or_blank_text_gives_no_chunks(text):
    assert chunk_text(text) == []


def test_short_text_is_one_chunk():
    assert chunk_text("A short note.") == ["A short note."]


def test_long_text_chunks_stay_within_size_and_overlap_by_150():
    text = "x" * 2500
    chunks = chunk_text(text)
    assert [len(chunk) for chunk in chunks] == [1000, 1000, 800]
    assert chunks[0][-150:] == chunks[1][:150]
    assert chunks[1][-150:] == chunks[2][:150]
    assert chunks[0] + chunks[1][150:] + chunks[2][150:] == text


def test_paragraph_break_is_preferred_over_a_mid_word_cut():
    first = "alpha " * 100
    second = "bravo " * 100
    chunks = chunk_text(f"{first.strip()}\n\n{second.strip()}", size=800, overlap=100)
    assert chunks[0] == first.strip()
    assert all(len(chunk) <= 800 for chunk in chunks)


def test_word_boundary_is_preferred_over_a_mid_word_cut():
    text = " ".join(f"word{n:03d}" for n in range(300))
    chunks = chunk_text(text, size=100, overlap=20)
    assert all(len(chunk) <= 100 for chunk in chunks)
    words = set(text.split())
    assert all(chunk.split()[0] in words or chunk[0] == " " for chunk in chunks[1:])
    assert all(chunk.split()[-1] in words for chunk in chunks)


@pytest.mark.parametrize("size, overlap", [(0, 0), (100, 100), (100, -1), (100, 150)])
def test_invalid_size_or_overlap_fails_fast(size, overlap):
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("text", size=size, overlap=overlap)


def test_whitespace_gap_never_yields_an_empty_chunk():
    chunks = chunk_text("a" + " " * 2000 + "b")
    assert chunks and all(chunk for chunk in chunks)
