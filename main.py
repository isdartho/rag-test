from src.pipeline import RAG

if __name__ == "__main__":
    rag = RAG()
    # rag.ingest("./data/documents/")
    rag.ask("What specific material ingredient allowed Roman concrete to set underwater and achieve its exceptional durability?")
