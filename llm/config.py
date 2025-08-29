from __future__ import annotations
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    chat_model: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")
    collection: str = os.getenv("CHROMA_COLLECTION", "books")
    persist_path: str = os.getenv("CHROMA_PERSIST", "./vectorstore")

SETTINGS = Settings()
