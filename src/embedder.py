from src.config import _API_KEY, _BASE_URL, _EMBED_MODEL
from chromadb.utils import embedding_functions
from openai import OpenAI

client = OpenAI(base_url=_BASE_URL, api_key=_API_KEY)

embed_function = embedding_functions.OpenAIEmbeddingFunction(api_key=_API_KEY, model_name=_EMBED_MODEL)

def get_embeddings(text: str):
    print(f"Generating Embeddings for {len(text)} char(s)...")
    response = client.embeddings.create(input=text, model="gemini/gemini-embedding-2")
    embeddings = response.data[0].embedding
    return embeddings
