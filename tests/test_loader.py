"""Unit tests for src/loader.py : load_document and load_text_document.

``load_document`` dispatches by file extension and *swallows* exceptions (it
prints and returns ``None``). ``load_text_document`` does raw file I/O. These
tests cover the happy path, the unsupported-extension path (which yields
``None`` rather than raising), and missing/empty file behaviour.
"""

from pathlib import Path

import pytest

from src.loader import load_document, load_text_document


# ---------------------------------------------------------------------------
# load_text_document — raw file I/O
# ---------------------------------------------------------------------------

def test_load_text_document_reads_file_contents(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_text("hello world")

    assert load_text_document(str(p)) == "hello world"


def test_load_text_document_preserves_multiline_content(tmp_path):
    p = tmp_path / "doc.txt"
    content = "line one\nline two\nline three\n"
    p.write_text(content)

    assert load_text_document(str(p)) == content


def test_load_text_document_reads_empty_file(tmp_path):
    p = tmp_path / "empty.txt"
    p.write_text("")

    assert load_text_document(str(p)) == ""


def test_load_text_document_propagates_missing_file_error(tmp_path):
    missing = tmp_path / "does_not_exist.txt"

    with pytest.raises(FileNotFoundError):
        load_text_document(str(missing))


# ---------------------------------------------------------------------------
# load_document — extension dispatch
# ---------------------------------------------------------------------------

def test_load_document_reads_txt_file(tmp_path):
    p = tmp_path / "report.txt"
    p.write_text("Roman aqueducts moved water efficiently.")

    assert load_document(str(p)) == "Roman aqueducts moved water efficiently."


def test_load_document_returns_none_for_unsupported_extension(tmp_path):
    p = tmp_path / "slides.md"
    p.write_text("# heading\nmarkdown body")

    # Unsupported extensions are caught and swallowed -> None, not an exception.
    assert load_document(str(p)) is None


def test_load_document_returns_none_for_missing_file(tmp_path):
    missing = tmp_path / "gone.txt"

    assert load_document(str(missing)) is None


def test_load_document_passes_file_to_text_loader(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("content")

    # Sanity check that the .txt branch funnels into load_text_document output.
    assert load_document(str(p)) == load_text_document(str(p))


@pytest.mark.parametrize("suffix", [".txt", ".TXT", ".Txt"])
def test_load_document_is_case_sensitive_on_extension(tmp_path, suffix):
    """Python's ``match`` on suffix is case-sensitive, so only lowercase '.txt'
    reaches the text branch; any other casing falls through to the error path."""
    p = tmp_path / f"file{suffix}"
    p.write_text("data")

    if suffix == ".txt":
        assert load_document(str(p)) == "data"
    else:
        assert load_document(str(p)) is None


def test_load_document_uses_path_stem_and_suffix_for_logging(tmp_path, capsys):
    p = tmp_path / "myfile.txt"
    p.write_text("body")

    load_document(str(p))

    captured = capsys.readouterr()
    assert "myfile" in captured.out
    assert ".txt" in captured.out
