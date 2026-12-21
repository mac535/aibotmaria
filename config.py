import os
from dotenv import load_dotenv

load_dotenv(override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db").strip()
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_docs").strip()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "minishlab/potion-base-8M").strip()

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
TOP_K = 6
