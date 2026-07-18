"""Shared pytest fixtures and import-time isolation for the RAG test suite.

Several ``src`` modules construct live clients (OpenAI, ChromaDB) at *import*
time, and ``pdfread.py`` eagerly opens a hardcoded PDF path. To keep tests fast,
hermetic, and offline we:

* Stub ``chromadb.PersistentClient`` *before* any ``src`` module is imported so
  the real on-disk vector store is never created.
* Provide factories for fake embeddings and a temporary documents directory.

Because ``pyproject.toml`` puts the project root on ``sys.path``, ``src`` is
importable as a package and every test uses absolute imports like
``from src.chunker import ...``.
"""

import sys
from pathlib import Path
from unittest import mock

import pytest


# ---------------------------------------------------------------------------
# Import-time isolation: stub Chroma before importing any src module.
# ---------------------------------------------------------------------------

def _make_fake_chroma_client():
    """Return a MagicMock standing in for a ``chromadb.PersistentClient``.

    ``get_or_create_collection`` hands back a fresh mock so each module that
    reads ``collection`` at import time gets an isolated, swappable object.
    """
    client = mock.MagicMock(name="ChromaPersistentClient")
    client.get_or_create_collection.return_value = mock.MagicMock(name="Collection")
    return client


# Patch chromadb before any src module imports it. ``autospec=False`` keeps the
# mock permissive (any attribute access works), which is what the modules need.
_PERSISTENT_CLIENT_PATCH = mock.patch(
    "chromadb.PersistentClient",
    return_value=_make_fake_chroma_client(),
    autospec=False,
)
_PERSISTENT_CLIENT_PATCH.start()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_embedding():
    """Return a deterministic fake embedding vector (the shape Chroma expects)."""
    return [0.1, 0.2, 0.3, 0.4]


@pytest.fixture
def patch_embeddings(fake_embedding):
    """Patch ``get_embeddings`` as seen *by vector_store* to return a fake vector.

    ``vector_store`` does ``from src.embedder import get_embeddings``, so we must
    patch the name on the ``src.vector_store`` module (not ``src.embedder``) to isolate
    ``load_document_to_store`` from the live OpenAI embeddings endpoint.
    """
    with mock.patch("src.vector_store.get_embeddings", return_value=fake_embedding) as m:
        yield m


@pytest.fixture
def documents_dir(tmp_path):
    """Create a temp dir with a few .txt documents and an unsupported file.

    Returns the directory path (str). The .txt files contain simple prose so the
    chunker produces multiple chunks for longer content.
    """
    docs = tmp_path / "documents"
    docs.mkdir()
    (docs / "alpha.txt").write_text(
        "The aqueducts of Rome carried water across great distances. "
        "Roman engineers built them with impressive precision and durability."
    )
    (docs / "beta.txt").write_text(
        "Concrete allowed the Romans to build domes and vaults. "
        "Their material science was far ahead of its time."
    )
    (docs / "notes.md").write_text("# Not a supported document\nSome markdown text.")
    return str(docs)


# Keep a handle so the patch isn't garbage-collected before collection finishes.
@pytest.fixture(scope="session", autouse=True)
def _keep_chroma_patch():
    yield
