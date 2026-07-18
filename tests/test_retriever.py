"""Unit tests for src/retriever.py : query_documents.

``query_documents`` calls ``collection.query`` and flattens the nested
``results["documents"]`` list-of-lists into a flat list of chunks. We patch the
shared ``collection`` object (provided by ``conftest`` as a MagicMock) and drive
its ``query`` return value.
"""

from unittest import mock

from src import retriever
from src.retriever import query_documents


def _query_result(doc_lists):
    """Mimic a Chroma ``query`` response: ``documents`` is a list of lists."""
    return {"documents": doc_lists}


def test_query_documents_flattens_nested_documents():
    retriever.collection.query.return_value = _query_result(
        [["chunk A", "chunk B"], ["chunk C"]]
    )

    result = query_documents("question?")

    assert result == ["chunk A", "chunk B", "chunk C"]


def test_query_documents_passes_question_and_default_n_results():
    retriever.collection.query.return_value = _query_result([["x"]])

    query_documents("what is roman concrete?")

    _, kwargs = retriever.collection.query.call_args
    assert kwargs["query_texts"] == "what is roman concrete?"
    assert kwargs["n_results"] == 2


def test_query_documents_honors_custom_n_results():
    retriever.collection.query.return_value = _query_result([["a", "b", "c", "d"]])

    query_documents("q", n_results=4)

    assert retriever.collection.query.call_args.kwargs["n_results"] == 4


def test_query_documents_returns_empty_list_when_no_documents():
    retriever.collection.query.return_value = _query_result([[]])

    assert query_documents("nothing here") == []


def test_query_documents_single_result_stays_single_element():
    retriever.collection.query.return_value = _query_result([["only one"]])

    assert query_documents("q", n_results=1) == ["only one"]
