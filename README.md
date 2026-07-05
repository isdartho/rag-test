# RAG Test Project

This project demonstrates a Retrieval-Augmented Generation (RAG) system using ChromaDB as the vector store and OpenAI's embedding and language models.

## Project Overview

The application loads text documents from the `documents` directory, splits them into chunks, generates embeddings using OpenAI's embedding model, and stores them in a ChromaDB collection. It then asks a series of predefined questions (covering various topics like history, science, economics, etc.) and uses the vector store to retrieve relevant context for generating answers.

## Features

- Loads and processes text documents from a specified directory
- Splits text into chunks for efficient retrieval
- Generates embeddings using OpenAI's embedding model
- Stores embeddings in a ChromaDB vector store for efficient similarity search
- Retrieves relevant context for a set of predefined questions
- Uses OpenAI's language model to generate answers based on the retrieved context

## Setup

1.  **Clone the repository** (if you haven't already)
2.  **Install dependencies**:
    ```bash
    uv sync
    ```
    *This project uses `uv` for dependency management. Ensure you have [uv](https://docs.astral.sh/uv/) installed.*
3.  **Configure environment variables**:
    Create a `.env` file in the root directory with the following variables:
    ```
    OPENAI_API_KEY=your_openai_api_key
    OPENAI_BASE_URL=your_openai_base_url (if using a proxy or custom endpoint)
    OPENAI_MODEL=your_openai_model (e.g., gpt-4o)
    OPENAI_EMBEDDING_MODEL=your_openai_embedding_model (e.g., text-embedding-3-small)
    ```
    *You can copy the `.env` file if an example is provided, or create one based on the example above.*

## Usage

Run the main script to ingest the documents and answer the questions:

```bash
python main.py
```

The script will:
1.  Load documents from the `documents` directory.
2.  Split each document into chunks (500 characters with 100 character overlap).
3.  Generate embeddings for each chunk using the specified OpenAI embedding model.
4.  Store the chunks and their embeddings in a ChromaDB collection named `doc_col`.
5.  Iterate through a predefined list of questions.
6.  For each question, retrieve the most relevant document chunks from the vector store.
7.  Use the retrieved context and the OpenAI language model to generate an answer.
8.  Print the question and the generated answer to the console.

## Project Structure

- `documents/`: Directory containing the source text files (`.txt`) for ingestion.
- `chroma_store/`: Directory where ChromaDB stores its data (created automatically).
- `main.py`: The main script that orchestrates the document loading, embedding, storage, and question answering.
- `.env`: Environment variables for OpenAI API configuration.
- `.gitignore`: Specifies files and directories to be ignored by Git.
- `pyproject.toml` & `uv.lock`: Dependency management files for `uv`.
- `README.md`: This file.

## Dependencies

- `chromadb`
- `openai`
- `python-dotenv`

See `pyproject.toml` for specific version constraints.

## Notes

- The `questions` list in `main.py` contains a diverse set of questions on various topics. Feel free to modify this list to test with your own questions.
- The chunk size and overlap can be adjusted in the `split_text` function within `main.py`.
- Ensure you have a valid OpenAI API key and sufficient quota for embedding and completion requests.
- The ChromaDB persistence directory (`chroma_store`) will be created in the project root on the first run.

## License

This project is for educational and demonstration purposes. Please refer to the LICENSE file in the repository for licensing information.