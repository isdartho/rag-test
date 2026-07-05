import os
from dotenv import load_dotenv
import chromadb
from openai import OpenAI
from chromadb.utils import embedding_functions
import time

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
model = os.getenv("OPENAI_MODEL")
embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL")

ef = embedding_functions.OpenAIEmbeddingFunction(api_key=api_key, model_name=embedding_model)

chroma_cl = chromadb.PersistentClient(path="chroma_store")
col_name = "doc_col"
col = chroma_cl.get_or_create_collection(name=col_name, embedding_function=ef)

client = OpenAI(base_url=base_url, api_key=api_key)

questions = [
    "What term did Einstein use to refer to the phenomenon of quantum entanglement?",
    "Why must most current quantum processors be housed in dilution refrigerators, and what specific problem does this prevent?",
    "Which architect is credited with the development of linear perspective during the Renaissance?",
    "How does the document describe the difference between the 'sfumato' and 'chiaroscuro' techniques?",
    "What is the primary energy source for the food web in deep-sea hydrothermal vent ecosystems, and how is it produced?",
    "Describe the symbiotic relationship between giant tube worms and chemosynthetic bacteria as explained in the text.",
    "What unconventional monetary policy tool do central banks use when traditional interest rate cuts hit the 'zero lower bound'?",
    "According to the text, what are the two main risks or consequences of failing to properly balance the expansion or tightening of the money supply?",
    "What are the main limitations of using lithium-ion batteries for grid-scale, long-duration energy storage?",
    "How does compressed air energy storage (CAES) utilize surplus power to generate electricity later?",
    "What specific material ingredient allowed Roman concrete to set underwater and achieve its exceptional durability?",
    "Why were Roman roads engineered with multi-layered foundations and sloped sides?"
]

def delete_collection(collection):
    chroma_cl.delete_collection(name=collection)
    
def list_all_chromadb():
    all_objects = col.get(
        include=["documents", "metadatas", "embeddings"]
    )

    # Access the structured results
    print("IDs:", all_objects["ids"])
    print("Documents:", all_objects["documents"])
    print("Metadata:", all_objects["metadatas"])
    print("Embeddings:", all_objects["embeddings"])

def split_text(text, chunk_size=1000, chunk_overlap=200):
    # print(f"Length: {len(text)}")
    chunks = []
    ctr = 0
    start = 0
    end = chunk_size
    while end < len(text):
        chunk = text[start:end]
        # print(f"start:{start}, end:{end}")
        # print(f"chunk: {chunk}\n\n")
        chunks.append(chunk)
        start = end - chunk_overlap
        end = len(text) if (end + chunk_size) > len(text) else end + chunk_size - chunk_overlap
    
    return chunks

def load_text_documents_into_vector_store(directory):
    docs = {}
    count = 0
    for file in os.listdir(directory):
        data = None
        print(f"Reading file: {file}")
        with open(f"{directory}/{file}", "r", encoding="utf-8") as f:
            data = f.read()
            count = count + 1
            print(f"File length: {len(data)}")
        print("Chunking...")
        docs[file] = split_text(data, 500, 100)
        print(f"Chunked {file} contents into: {len(docs[file])} chunks.")
    print(f"{count} File(s) Loaded!")

    chunked_docs = []
    print("Preparing document collection for vector store...")
    for key in docs.keys():
        id = key
        chunks = docs[key]
        chunk_ctr = 1
        for chunk in chunks:
            chunked_docs.append({"id": f"{id}_{chunk_ctr}", "text": chunk, "embeddings": get_embeddings(chunk)})
            chunk_ctr = chunk_ctr + 1
    print("Prepped Chunked Documents. Inserting into vectorDB...")
    for doc in chunked_docs:
        col.upsert(
            ids=[doc["id"]], documents=[doc["text"]], embeddings=[doc["embeddings"]]
        )
    print(f"Stored {len(chunked_docs)} chunks(s) in vectorDB")


def get_embeddings(text):
    print(f"Generating Embeddings for {len(text)} char(s)...")
    response = client.embeddings.create(input=text, model="gemini/gemini-embedding-2")
    embeddings = response.data[0].embedding
    return embeddings

def query_documents(question, n_results=2):
    results = col.query(query_texts=question, n_results=n_results)
    relevant_chunks = [doc for sublist in results["documents"] for doc in sublist]
    return relevant_chunks

def generate_response(question, relevant_chunks):
    context = "\n\n".join(relevant_chunks)
    prompt = (
        "You are an assistant for question-answering tasks. Use the "
        "retrieved context to answer the question. If you "
        "dont know say I don't know. "
        "\n\nContext:\n" + context
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": question
            }
        ]
    )
    answer = response.choices[0].message.content
    return answer

def main():
    # load_text_documents_into_vector_store("./documents")

    for question in questions:
        relevant_docs = query_documents(question, 2)
        answer = generate_response(question, relevant_docs)
        print(f"Question: {question}\n")
        print(f"Answer: {answer}\n")

    # delete_collection(col_name)

    # print(f"Question: {questions[0]}\n")
    # relevant_docs = query_documents(questions[0], 2)
    # print(f"Relevant Docs: {relevant_docs}")

if __name__ == "__main__":
    main()
