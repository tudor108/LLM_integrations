from __future__ import annotations
from typing import Dict
import json, os

# Load summaries at import-time for simplicity
_DATA_PATH = os.getenv("BOOK_SUMMARIES_PATH", "data/book_summaries.jsonl")

_title2full: Dict[str, str] = {}

def _load():
    global _title2full
    try:
        with open(_DATA_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    title = row.get("title")
                    full = row.get("summary_full") or row.get("summary_short") or ""
                    if title:
                        _title2full[title] = full
    except FileNotFoundError:
        pass

_load()

def get_summary_by_title(title: str) -> str:
    """Returnează rezumatul complet pentru titlul exact (insensibil la caz).

    Dacă nu există, returnează mesaj prietenos.
"""
    if not _title2full:
        return "Nu există rezumate încărcate. Verifică PATH-ul și fișierul JSONL."
    # case-insensitive exact match
    for k, v in _title2full.items():
        if k.lower() == title.lower():
            return v
    return f"Nu am găsit un rezumat pentru titlul exact: {title}."
