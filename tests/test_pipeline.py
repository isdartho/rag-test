"""Unit tests for src/pipeline.py : the RAG orchestration class.

``RAG`` ties ingestion and querying together. ``ingest`` branches on file-vs-dir;
``ask`` delegates to ``generator.generate_response``; ``_purge_memory`` deletes
the collection. We patch the collaborators (``load_document_to_store``,
``generate_response``, ``delete_collection``) so no I/O or network happens.
"""

from pathlib import Path
from unittest import mock

from src import pipeline
from src.pipeline import RAG


def test_ingest_loads_single_file(tmp_path):
    f = tmp_path / "one.txt"
    f.write_text("content")

    with mock.patch("src.pipeline.load_document_to_store") as store:
        RAG().ingest(str(f))

    store.assert_called_once_with(str(f))


def test_ingest_loads_every_file_in_a_directory(documents_dir):
    with mock.patch("src.pipeline.load_document_to_store") as store:
        RAG().ingest(documents_dir)

    # The temp dir holds two .txt files AND one .md file. `ingest` iterates over
    # every file (it doesn't filter by extension) and hands each to the loader.
    assert store.call_count == 3


def test_ingest_reports_number_of_files_loaded(documents_dir, capsys):
    with mock.patch("src.pipeline.load_document_to_store"):
        RAG().ingest(documents_dir)

    out = capsys.readouterr().out
    assert "Loaded 3 file(s)" in out


def test_ask_delegates_to_generate_response():
    with mock.patch("src.pipeline.generate_response", return_value="The answer.") as gen:
        RAG().ask("what is it?")

    gen.assert_called_once_with("what is it?")


def test_ask_returns_none_like_the_source_method():
    # The production `ask` only prints the answer and returns nothing; this test
    # pins that current behaviour so a future change is intentional.
    with mock.patch("src.pipeline.generate_response", return_value="ok"):
        assert RAG().ask("q") is None


def test_ask_logs_the_question(capsys):
    with mock.patch("src.pipeline.generate_response", return_value="ok"):
        RAG().ask("a question?")

    assert "a question?" in capsys.readouterr().out


def test_purge_memory_deletes_collection():
    with mock.patch("src.pipeline.delete_collection") as del_coll:
        RAG()._purge_memory()

    del_coll.assert_called_once()
