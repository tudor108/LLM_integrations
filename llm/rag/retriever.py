from __future__ import annotations
import re
from typing import List, Dict, Any, Tuple
from pathlib import Path
import chromadb
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi
from src.config import SETTINGS
from src.embeddings import embed_texts


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def _build_text(doc: Dict[str, Any]) -> str:
    parts = [
        doc.get("title", ""),
        ", ".join(doc.get("themes", [])),
        doc.get("summary_short", ""),
    ]
    return _normalize(" | ".join([p for p in parts if p]))


class HybridRetriever:
    def __init__(self, persist_path: str | None = None, collection: str | None = None) -> None:
        self.persist_path = persist_path or SETTINGS.persist_path
        self.collection_name = collection or SETTINGS.collection

        # ✅ cale absolută + telemetrie off (stabilitate pe Windows)
        abs_path = str(Path(self.persist_path).resolve())
        self.client = chromadb.PersistentClient(
            path=abs_path,
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(name=self.collection_name)

        self._bm25: BM25Okapi | None = None
        self._bm25_docs: List[str] = []
        self._bm25_tokens: List[List[str]] = []
        self._id2meta: Dict[str, Dict[str, Any]] = {}

    # ---------- Indexare (scrie + pregătește BM25) ----------
    def index(self, docs: List[Dict[str, Any]]) -> None:
        ids, contents, metas = [], [], []
        for d in docs:
            id_ = d.get("id") or re.sub(r"[^a-z0-9_-]+", "-", d["title"].lower())
            text = _build_text(d)
            ids.append(id_)
            contents.append(text)
            metas.append({
                "title": d["title"],
                "themes": ", ".join(d.get("themes", [])),  # Chroma metadatas = valori scalare
            })
            self._id2meta[id_] = d

        embs = embed_texts(contents)
        self.collection.upsert(ids=ids, documents=contents, metadatas=metas, embeddings=embs)

        # pregătim BM25 în memoria sesiunii curente
        self._bm25_docs = contents
        self._bm25_tokens = [doc.lower().split() for doc in contents]
        self._bm25 = BM25Okapi(self._bm25_tokens)

    # ---------- Asigură BM25 (lazy, dacă nu s-a apelat index() în sesiunea curentă) ----------
    def _ensure_bm25(self) -> None:
        if self._bm25 is None:
            fetched = self.collection.get(include=["documents"])
            docs = fetched.get("documents", []) or []
            self._bm25_docs = docs
            self._bm25_tokens = [doc.lower().split() for doc in docs]
            self._bm25 = BM25Okapi(self._bm25_tokens)

    # ---------- Vector search ----------
    def _vector_search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        q_emb = embed_texts([query])[0]
        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=k,
            include=["documents", "distances", "metadatas"],  # nu cerem 'ids' în include
        )
        ids = res.get("ids", [[]])[0]
        dists = res.get("distances", [[]])[0]
        sims = [1 - d for d in dists]
        return list(zip(ids, sims))

    # ---------- BM25 search ----------
    def _bm25_search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        self._ensure_bm25()
        scores = self._bm25.get_scores(query.lower().split())  # type: ignore[union-attr]
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
        chroma_ids = self.collection.get()["ids"]
        return [(chroma_ids[i], float(s)) for i, s in ranked]

    # ---------- Reciprocal Rank Fusion ----------
    @staticmethod
    def _rrf(fused_lists: List[List[Tuple[str, float]]], k: int = 5, k_rrf: int = 60) -> List[str]:
        scores: Dict[str, float] = {}
        for lst in fused_lists:
            for rank, (doc_id, _) in enumerate(lst, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k_rrf + rank)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return [doc_id for doc_id, _ in ranked]

    # ---------- Hybrid search ----------
    def hybrid_search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        self._ensure_bm25()  # ✅ garantăm că BM25 există

        v = self._vector_search(query, k=k)
        b = self._bm25_search(query, k=k)
        fused_ids = self._rrf([v, b], k=k)

        fetched = self.collection.get(ids=fused_ids, include=["documents", "metadatas"])
        docs = fetched["documents"]
        metas = fetched["metadatas"]

        out: List[Dict[str, Any]] = []
        for i, doc_id in enumerate(fused_ids):
            meta = metas[i]
            source = self._id2meta.get(doc_id, {})
            out.append({
                "id": doc_id,
                "title": meta.get("title") or source.get("title"),
                "themes": meta.get("themes") or ", ".join(source.get("themes", [])),
                "document": docs[i],
            })
        return out
