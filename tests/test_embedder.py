"""Unit tests for src/embedder.py : get_embeddings.

``get_embeddings`` calls the live OpenAI-compatible ``client.embeddings.create``
endpoint. We replace ``embedder.client`` with a MagicMock so no network call is
made, then assert the request shape, the returned vector, the char-count log, and
error passthrough.
"""

from unittest import mock

import pytest

from src import embedder
from src.embedder import get_embeddings


def _fake_embedding_response(vector):
    """Build a fake OpenAI embeddings response object (``response.data[0].embedding``)."""
    data_item = mock.MagicMock()
    data_item.embedding = vector
    response = mock.MagicMock()
    response.data = [data_item]
    return response


def test_get_embeddings_returns_vector_from_response():
    with mock.patch.object(embedder, "client") as client:
        client.embeddings.create.return_value = _fake_embedding_response([0.01, 0.02, 0.99])

        result = get_embeddings("some text")

    assert result == [0.01, 0.02, 0.99]


def test_get_embeddings_passes_text_and_model_to_client():
    with mock.patch.object(embedder, "client") as client:
        client.embeddings.create.return_value = _fake_embedding_response([1, 2, 3])

        get_embeddings("Roman concrete recipe")

        client.embeddings.create.assert_called_once()
        _, kwargs = client.embeddings.create.call_args
    assert kwargs["input"] == "Roman concrete recipe"
    assert kwargs["model"] == "gemini/gemini-embedding-2"


def test_get_embeddings_logs_character_count(capsys):
    with mock.patch.object(embedder, "client") as client:
        client.embeddings.create.return_value = _fake_embedding_response([1])

        get_embeddings("abcde")

    assert "5" in capsys.readouterr().out


def test_get_embeddings_propagates_api_errors():
    with mock.patch.object(embedder, "client") as client:
        client.embeddings.create.side_effect = RuntimeError("upstream 500")

        with pytest.raises(RuntimeError, match="upstream 500"):
            get_embeddings("will fail")
