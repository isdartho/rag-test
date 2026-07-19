# RAG Chat (rag-test)

A terminal-based **Retrieval-Augmented Generation (RAG)** chat application built with Python and [Textual](https://textual.textualize.io/). It loads text and PDF documents, splits them into chunks, embeds them using an OpenAI-compatible API, stores them in a local persistent [ChromaDB](https://www.trychroma.com/) vector store, and provides an interactive terminal user interface to query the document store and manage ingestion.

### Application Screenshot
![RAG Chat TUI Screenshot](media/rag_chat_screen.png)

---

## Features

- **Interactive TUI Chat**: A terminal-based user interface using Textual featuring styled text bubbles for **Question:** and **Answer:** with custom styling.
- **Asynchronous Execution**: Queries and document ingestion run in background thread workers so the user interface remains completely responsive and interactive during network or database operations.
- **Dynamic In-Memory File Counter**: A clickable button displaying the count of files indexed in the database (loaded directly from your persistent ChromaDB store at startup). Click the button to output the sorted list of loaded files directly into the chat.
- **Slash Commands**:
  - `/ingest <path>`: Ingest and index a new file or directory of documents directly from the chat prompt dynamically.
- **Visual Feedback**: The input area is disabled and shows a `Thinking...` / `Ingesting...` status during background tasks to prevent overlapping requests.

---

## How It Works

![RAG Chat Flow](media/basic_rag_pipeline.png)


1. **Ingest**: Provide a file or directory path using the `/ingest` command.
2. **Chunk**: Split document text into overlapping windows.
3. **Embed**: Generate embeddings for chunks using an OpenAI-compatible API.
4. **Store**: Index embeddings and texts into a persistent ChromaDB database.
5. **Query**: Ask a question. The system embeds the query, retrieves the most similar chunks from ChromaDB, builds a prompt, and streams/generates the answer from the LLM.

---

## Requirements

- Python **≥ 3.10**
- [uv](https://docs.astral.sh/uv/) for dependency management
- An OpenAI-compatible API endpoint (such as OpenAI, Gemini, LocalAI, etc.)

---

## Setup

1. **Install dependencies**:
   ```bash
   uv sync
   ```

2. **Configure your environment**:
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

---

## Usage

Start the RAG Chat application:
```bash
uv run python main.py
```

### Interactions:
- **Chat**: Type any question and press `Enter` to ask.
- **Ingest Documents**: Ingest new files or folders on the fly:
  ```text
  /ingest ./data/documents/rag.pdf
  ```
- **List Indexed Files**: Click the **`[X] File(s) Loaded`** button next to the input prompt to list all documents currently in the vector store.
- **Exit**: Use `Ctrl+Q` or `Ctrl+C` to quit the app.

---

## Project Structure

```
rag-test/
├── main.py              # Textual TUI Application Entry Point
├── src/                 # RAG Core Pipeline Modules
│   ├── config.py        # Settings loader from environment
│   ├── loader.py        # Document text reader (.txt, .pdf, etc)
│   ├── chunker.py       # Text chunking algorithm
│   ├── embedder.py      # OpenAI Embedding Client setup
│   ├── generator.py     # Prompt compiler and LLM chat client
│   ├── pipeline.py      # Main RAG orchestration class
│   └── vector_store.py  # ChromaDB persistent storage interface
├── tests/               # Pytest unit tests
├── data/
│   ├── documents/       # Sample source documents
│   └── chroma_store/    # Persisted vector store (generated)
├── pyproject.toml
└── uv.lock
```

---

## Testing

Run tests with `pytest`:
```bash
# Run full suite
uv run pytest

# Run with coverage
uv run pytest --cov=chunker --cov-report=term-missing
```

---

## License

See [LICENSE](LICENSE).
