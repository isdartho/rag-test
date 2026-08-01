from src.vector_store import collection

def query_documents(question, n_results=2, max_distance=0.35):
    query_input = [question] if isinstance(question, str) else question
    results = collection.query(query_texts=query_input, n_results=n_results)
    
    documents = results.get("documents", [[]])[0]
    distances = results.get("distances", [[]])[0]
    
    relevant_chunks = [
        doc for doc, dist in zip(documents, distances) if dist <= max_distance
    ]
    return relevant_chunks