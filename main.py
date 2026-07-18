from src.pipeline import RAG

if __name__ == "__main__":
    rag = RAG()
    rag.ingest("./data/documents/rag.pdf")
    rag.ask("Explain Retrieval Granularity.")
