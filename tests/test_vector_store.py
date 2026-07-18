"""Unit tests for src/vector_store.py.

``load_document_to_store`` loads a file, chunks it, and upserts one entry per
chunk into the shared ``collection``. We patch the loader to return in-memory
text and ``embedder.get_embeddings`` to return a fake vector, so no disk/network
is touched. We also cover the ``None``-data skip path, ``delete_collection``, and
``list_all_chromadb``.
"""

from unittest import mock

import pytest

from src import vector_store
from src.vector_store import delete_collection, list_all_chromadb, load_document_to_store


@pytest.fixture(autouse=True)
def reset_collection_upsert():
    """The shared ``collection`` mock persists across tests (built once at
    import), so reset its call record before each test to keep counts local."""
    vector_store.collection.upsert.reset_mock()
    yield


# ---------------------------------------------------------------------------
# load_document_to_store
# ---------------------------------------------------------------------------

def test_load_document_to_store_upserts_one_entry_per_chunk(patch_embeddings):
    with mock.patch("src.vector_store.load_document", return_value="a" * 1200):
        load_document_to_store("big.txt")

    # Default chunk size is 500 with 100 overlap -> 3 windows for 1200 chars.
    upsert_calls = vector_store.collection.upsert.call_args_list
    assert len(upsert_calls) == 3
    for call in upsert_calls:
        kwargs = call.kwargs
        assert len(kwargs["ids"]) == 1
        assert len(kwargs["documents"]) == 1
        assert len(kwargs["embeddings"]) == 1
        assert kwargs["embeddings"][0] == patch_embeddings.return_value


def test_load_document_to_store_uses_stem_based_ids(patch_embeddings):
    with mock.patch("src.vector_store.load_document", return_value="x" * 1200):
        load_document_to_store("data/docs/roman_history.txt")

    ids = [c.kwargs["ids"][0] for c in vector_store.collection.upsert.call_args_list]
    assert ids == ["roman_history_0", "roman_history_1", "roman_history_2"]


def test_load_document_to_store_skips_document_when_loader_returns_none(patch_embeddings):
    with mock.patch("src.vector_store.load_document", return_value=None):
        load_document_to_store("unsupported.pdf")

    vector_store.collection.upsert.assert_not_called()


def test_load_document_to_store_logs_chunk_count(patch_embeddings, capsys):
    with mock.patch("src.vector_store.load_document", return_value="z" * 1200):
        load_document_to_store("log.txt")

    assert "3" in capsys.readouterr().out


def test_load_document_to_store_short_text_produces_single_upsert(patch_embeddings):
    with mock.patch("src.vector_store.load_document", return_value="short doc"):
        load_document_to_store("short.txt")

    assert vector_store.collection.upsert.call_count == 1


def test_load_document_to_store_passes_chunk_text_to_embedder(patch_embeddings):
    with mock.patch("src.vector_store.load_document", return_value="a" * 700):
        load_document_to_store("emb.txt")

    # First chunk is the 500-char prefix of the input.
    patch_embeddings.assert_any_call("a" * 500)


# ---------------------------------------------------------------------------
# delete_collection
# ---------------------------------------------------------------------------

def test_delete_collection_calls_client():
    delete_collection()

    vector_store.chroma_client.delete_collection.assert_called_once_with(
        name=vector_store.col_name
    )


# ---------------------------------------------------------------------------
# list_all_chromadb
# ---------------------------------------------------------------------------

def test_list_all_chromadb_requests_documents_metadatas_embeddings():
    vector_store.collection.get.return_value = {
        "ids": ["x_0"],
        "documents": ["d"],
        "metadatas": [{}],
        "embeddings": [[1, 2]],
    }

    list_all_chromadb()

    vector_store.collection.get.assert_called_once_with(
        include=["documents", "metadatas", "embeddings"]
    )
