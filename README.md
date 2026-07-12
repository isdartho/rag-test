# rag-test

A minimal **Retrieval-Augmented Generation (RAG)** pipeline in Python. It loads
text documents, splits them into overlapping chunks, embeds the chunks with an
OpenAI-compatible embedding model, stores them in a local [ChromaDB](https://www.trychroma.com/)
vector store, and answers questions by retrieving relevant chunks and passing
them as context to a chat model.

> This is a learning/experimentation project. The end-to-end pipeline lives in
> `main.py`; the `src/` package contains a modular refactor of the same pieces.

## How it works

```
documents/*.txt ─▶ chunk (overlap) ─▶ embed ─▶ ChromaDB
                                                   │
                          question ─▶ retrieve top-k chunks ─▶ prompt + chat model ─▶ answer
```

1. **Load** — read `.txt` documents from a directory.
2. **Chunk** — split each document into overlapping character windows.
3. **Embed** — generate embeddings for each chunk via an OpenAI-compatible API.
4. **Store** — upsert chunk text + embeddings into a persistent Chroma collection.
5. **Query** — embed the question, retrieve the most similar chunks, and ask the
   chat model to answer using only that context.

## Requirements

- Python **≥ 3.14**
- [uv](https://docs.astral.sh/uv/) for dependency management
- An OpenAI-compatible API endpoint (the code is configured for a Gemini-compatible
  gateway, but any OpenAI-style base URL works)

## Setup

```bash
# Install dependencies (creates .venv automatically)
uv sync
```

Create a `.env` file in the project root:

```dotenv
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://your-openai-compatible-endpoint/v1
OPENAI_MODEL=your-chat-model
OPENAI_EMBEDDING_MODEL=your-embedding-model
CHROMA_DB_PERSIST_PATH=chroma_store
CHROMA_DB_COLLECTION=doc_col
```

| Variable                 | Description                                        |
| ------------------------ | -------------------------------------------------- |
| `OPENAI_API_KEY`         | API key for the OpenAI-compatible provider         |
| `OPENAI_BASE_URL`        | Base URL of the OpenAI-compatible endpoint         |
| `OPENAI_MODEL`           | Chat model used to generate answers                |
| `OPENAI_EMBEDDING_MODEL` | Model used to embed documents and queries          |
| `CHROMA_DB_PERSIST_PATH` | Directory where the Chroma store is persisted      |
| `CHROMA_DB_COLLECTION`   | Name of the Chroma collection                      |

## Usage

Place your `.txt` documents in a directory (e.g. `data/documents/`) and run the
pipeline:

```bash
uv run python main.py
```

`main.py` ingests the documents into the vector store, then runs a built-in list
of sample questions and prints the generated answers.

> **Note:** `main.py` currently reads from `./documents` and persists to
> `chroma_store`. Adjust the paths in `main.py` (or your `.env`) to point at the
> `data/` directory if you keep documents there.

## Project structure

```
rag-test/
├── main.py              # End-to-end RAG pipeline (ingest + query loop)
├── src/                 # Modular refactor of the pipeline
│   ├── config.py        # Loads settings from environment variables
│   ├── loader.py        # Reads text documents from disk
│   ├── chunker.py       # Character-based chunking with overlap
│   ├── embedder.py      # OpenAI embedding client + embedding function
│   ├── vector_store.py  # ChromaDB persistent client + collection
│   └── pdfread.py       # PDF text extraction (PyPDF2) — experimental
├── tests/               # Pytest unit tests
├── data/
│   ├── documents/       # Sample source documents (.txt, .pdf)
│   └── chroma_store/    # Persisted vector store (generated)
├── pyproject.toml
└── uv.lock
```

## Testing

Tests are written with `pytest`:

```bash
# Run the full suite
uv run pytest

# Run with coverage
uv run pytest --cov=chunker --cov-report=term-missing
```

Test configuration lives in `pyproject.toml` (`[tool.pytest.ini_options]`), which
adds `src/` to the path so modules import cleanly.

## Dependencies

- **chromadb** — local persistent vector database
- **openai** — client for the OpenAI-compatible chat + embedding API
- **langchain-text-splitters** — `RecursiveCharacterTextSplitter` used in `main.py`
- **pypdf2** — PDF text extraction
- **python-dotenv** — loads configuration from `.env`

## License

See [LICENSE](LICENSE).
