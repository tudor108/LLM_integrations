from __future__ import annotations
from typing import List
from openai import OpenAI
from .config import SETTINGS

_client = OpenAI(api_key=SETTINGS.openai_api_key)

def embed_texts(texts: List[str], model: str | None = None) -> List[List[float]]:
    model = model or SETTINGS.embedding_model
    # OpenAI Embeddings API returns a list of data items with 'embedding'
    resp = _client.embeddings.create(model=model, input=texts)
    return [d.embedding for d in resp.data]
