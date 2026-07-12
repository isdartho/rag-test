"""Unit tests for src/chunker.py : basic_char_split_with_overlap.

The chunker is pure string logic (no I/O), so these are isolated unit tests
covering every branch of the function: the happy-path overlapping window, the
short-input fast paths, and the invalid-overlap error path.
"""

import pytest

from chunker import basic_char_split_with_overlap


# ---------------------------------------------------------------------------
# Empty / short-input fast paths
# ---------------------------------------------------------------------------

def test_returns_empty_list_for_empty_input():
    assert basic_char_split_with_overlap("") == []


def test_returns_single_chunk_when_input_shorter_than_chunk_size():
    text = "short"
    assert basic_char_split_with_overlap(text, chunk_size=20, chunk_overlap=5) == [text]


def test_returns_single_chunk_when_input_equal_to_chunk_size():
    text = "x" * 10
    assert basic_char_split_with_overlap(text, chunk_size=10, chunk_overlap=3) == [text]


# ---------------------------------------------------------------------------
# Overlapping-window happy path
# ---------------------------------------------------------------------------

def test_splits_long_text_into_multiple_overlapping_chunks():
    # 25 chars, size 10, overlap 2 -> windows step by 8
    text = "abcdefghijklmnopqrstuvwxy"
    chunks = basic_char_split_with_overlap(text, chunk_size=10, chunk_overlap=2)

    assert chunks == [
        "abcdefghij",
        "ijklmnopqr",
        "qrstuvwxy",
    ]


def test_output_chunks_have_requested_size_except_final():
    text = "x" * 100
    chunk_size, overlap = 15, 4
    chunks = basic_char_split_with_overlap(text, chunk_size=chunk_size, chunk_overlap=overlap)

    assert len(chunks) > 1
    assert all(len(c) == chunk_size for c in chunks[:-1])
    assert 0 < len(chunks[-1]) <= chunk_size


def test_final_chunk_ends_at_end_of_input():
    text = "0123456789ABCDEF"  # 16 chars
    chunks = basic_char_split_with_overlap(text, chunk_size=10, chunk_overlap=2)
    assert chunks[-1].endswith(text[-(len(chunks[-1])):])


def test_concatenated_chunks_are_prefix_of_input_and_final_matches_end():
    # The sliding window is lossy (overlap is duplicated), but the first chunk
    # must be the exact input prefix and the last chunk the exact input suffix.
    text = "the quick brown fox jumps over the lazy dog"
    chunks = basic_char_split_with_overlap(text, chunk_size=12, chunk_overlap=3)

    assert chunks[0] == text[:12]
    assert text.endswith(chunks[-1])


def test_overlap_region_is_shared_between_adjacent_chunks():
    text = "abcdefghijklmnopqrstuvwxyz"
    overlap = 5
    chunks = basic_char_split_with_overlap(text, chunk_size=10, chunk_overlap=overlap)

    for prev, nxt in zip(chunks, chunks[1:]):
        assert prev[-overlap:] == nxt[:overlap]


# ---------------------------------------------------------------------------
# Boundary: overlap == chunk_size - 1 (single new char per window)
# ---------------------------------------------------------------------------

def test_single_char_advance_when_overlap_is_one_less_than_chunk_size():
    text = "abcdef"
    chunks = basic_char_split_with_overlap(text, chunk_size=3, chunk_overlap=2)

    # Each step advances by 1 char; every pair shares a 2-char overlap.
    assert chunks[0] == "abc"
    assert chunks[1] == "bcd"
    assert chunks[2] == "cde"
    assert chunks[3] == "def"


# ---------------------------------------------------------------------------
# Whitespace / non-alnum content should be handled like any other chars
# ---------------------------------------------------------------------------

def test_handles_whitespace_and_newlines_neutraly():
    text = "line one\nline two\nline three\n"
    chunks = basic_char_split_with_overlap(text, chunk_size=14, chunk_overlap=4)
    assert text.startswith(chunks[0])
    assert text.endswith(chunks[-1])


# ---------------------------------------------------------------------------
# Defaults from config are usable
# ---------------------------------------------------------------------------

def test_defaults_produce_overlapping_chunks_for_long_text():
    text = "y" * 1500  # well over the 500-char default chunk size
    chunks = basic_char_split_with_overlap(text)
    assert len(chunks) > 1
    assert all(len(c) == 500 for c in chunks[:-1])


# ---------------------------------------------------------------------------
# Error path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chunk_size,chunk_overlap", [(10, 10), (10, 11), (5, 100)])
def test_raises_when_overlap_is_not_less_than_chunk_size(chunk_size, chunk_overlap):
    with pytest.raises(Exception, match="chunk_overlap cannot be >= chunk size"):
        basic_char_split_with_overlap("some text", chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_error_is_raised_before_any_processing_of_empty_input_when_overlap_invalid():
    # Invalid overlap must be rejected even when there is nothing to chunk.
    with pytest.raises(Exception):
        basic_char_split_with_overlap("", chunk_size=5, chunk_overlap=5)
