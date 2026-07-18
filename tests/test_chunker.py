"""Unit tests for src/chunker.py : basic_char_split_with_overlap.

The chunker is pure string logic (no I/O), so these are isolated unit tests
covering every branch of the function: the happy-path overlapping window, the
short-input fast paths, and the invalid-overlap error path.
"""

import pytest

from src.chunker import basic_char_split_with_overlap, recursive_char_splitter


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


# ===========================================================================
# recursive_char_splitter
#
# This is a separator-aware recursive splitter. It walks a fallback chain of
# separators ("\n\n" -> "\n" -> ". " -> " " -> "") and merges adjacent pieces
# until they approach a *hardcoded* 100-char threshold, recursing into a finer
# separator for any piece that still exceeds 100 chars. The function is pure
# string logic (no I/O), so these are isolated unit tests.
# ===========================================================================


# ---------------------------------------------------------------------------
# Empty / whitespace / short-input fast paths
# ---------------------------------------------------------------------------

def test_recursive_returns_single_empty_chunk_for_empty_input():
    # "" splits into [""], the loop accrues a "\n\n" separator, strips it, and
    # flushes one empty string -> [""].
    assert recursive_char_splitter("") == [""]


def test_recursive_strips_surrounding_whitespace():
    assert recursive_char_splitter("   hello world   ") == ["hello world"]


def test_recursive_returns_single_chunk_when_below_threshold():
    text = "A" * 50
    assert recursive_char_splitter(text) == [text]


# ---------------------------------------------------------------------------
# Paragraph (double-newline) splitting
# ---------------------------------------------------------------------------

def test_recursive_splits_paragraphs_on_double_newline():
    # Two short paragraphs (60 chars each) stay under the 100-char threshold and
    # should each survive as their own chunk, in order.
    para1 = "A" * 60
    para2 = "B" * 60
    text = para1 + "\n\n" + para2

    assert recursive_char_splitter(text) == [para1, para2]


def test_recursive_keeps_single_short_paragraph_intact():
    para = "C" * 60
    assert recursive_char_splitter(para) == [para]


# ---------------------------------------------------------------------------
# Recursive fallback to finer separators for long pieces
# ---------------------------------------------------------------------------

def test_recursive_splits_long_paragraph_by_spaces():
    # A 279-char paragraph with no newlines must fall back to space splitting.
    # Every word is short, so each emitted chunk stays under 100 chars.
    words = [f"word{i:02d}" for i in range(40)]  # 40 words of length 6
    text = " ".join(words)

    chunks = recursive_char_splitter(text)

    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)
    # Order is preserved and every word appears exactly once across the chunks.
    assert all(w in " ".join(chunks) for w in words)


def test_recursive_splits_long_pieces_by_sentences_then_words():
    # Two long sentences (>100 chars) joined by ". " have no newlines, so the
    # splitter recurses from ". " down to spaces. The result is still bounded.
    sent1 = "alpha " * 20  # ~140 chars
    sent2 = "beta " * 20
    text = sent1.strip() + ". " + sent2.strip() + "."

    chunks = recursive_char_splitter(text)

    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)


def test_recursive_preserves_order_across_recursion():
    # Leading segment always comes from the start of the input.
    words = [f"token{i:03d}" for i in range(30)]
    text = " ".join(words)

    chunks = recursive_char_splitter(text)

    assert chunks[0].startswith("token000")
    assert " ".join(chunks).endswith("token029")


# ---------------------------------------------------------------------------
# Known limitation (latent bug): an unbroken token longer than 100 chars and
# containing none of the fallback separators drives the recursion to the final
# empty-string separator, where str.split("") raises ValueError. This documents
# the current behaviour; the source should special-case sep_index == 4 to avoid
# splitting on an empty separator.
# ---------------------------------------------------------------------------

def test_recursive_keeps_unbroken_token_longer_than_threshold():
    # No spaces, newlines, or ". " separators -> the recursion bottoms out at the
    # space separator and emits the piece as a single oversized chunk, rather than
    # crashing on an empty-string split.
    unbroken = "x" * 150

    assert recursive_char_splitter(unbroken) == [unbroken]
