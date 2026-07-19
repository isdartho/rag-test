from src.config import _CHROMA_DB_PATH, _CHROMA_DB_COLLECTION
from src.embedder import embed_function, get_embeddings
from src.chunker import basic_char_split_with_overlap
from src.loader import load_document
import chromadb
from pathlib import Path

chroma_client = chromadb.PersistentClient(path=_CHROMA_DB_PATH)
col_name = _CHROMA_DB_COLLECTION
collection = chroma_client.get_or_create_collection(name=col_name, embedding_function=embed_function)

def load_document_to_store(file_path: str):
    try:
        data = None
        file_name = Path(file_path).stem
        data = load_document(file_path)
        if data == None:
            raise Exception(f"File: {file_name} skipped.")
        splits = basic_char_split_with_overlap(data)
        for i, chunk in enumerate(splits):
            collection.upsert(
                ids=[f"{file_name}_{i}"],
                documents=[chunk],
                embeddings=[get_embeddings(chunk)]
            )
        print(f"Stored {len(splits)} chunks(s) in vectorDB")
    except Exception as e:
        print(f"Error loading the document: {e}")

def delete_collection():
    chroma_client.delete_collection(name=col_name)

def list_all_chromadb():
    all_objects = collection.get(
        include=["documents", "metadatas", "embeddings"]
    )

    # Access the structured results
    print("IDs:", all_objects["ids"])
    print("Documents:", all_objects["documents"])
    print("Metadata:", all_objects["metadatas"])
    print("Embeddings:", all_objects["embeddings"])

def list_all_files():
    all_files = collection.get(
        include=["documents"]
    )
    return [file_ids.rsplit("_", maxsplit=1)[0] for file_ids in all_files["ids"]]