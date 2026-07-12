import os
from dotenv import load_dotenv
load_dotenv()

_API_KEY = os.getenv("OPENAI_API_KEY")
_BASE_URL = os.getenv("OPENAI_BASE_URL")
_MODEL = os.getenv("OPENAI_MODEL")
_EMBED_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL")
_CHROMA_DB_PATH = os.getenv("CHROMA_DB_PERSIST_PATH")
_CHROMA_DB_COLLECTION = os.getenv("CHROMA_DB_COLLECTION")

_CHUNK_SIZE=500
_CHUNK_OVERLAP=100