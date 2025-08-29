from __future__ import annotations
import argparse
import json
from typing import List, Dict, Any
from tqdm import tqdm

from src.config import SETTINGS
from src.rag.retriever import HybridRetriever


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, help="Path to book_summaries.jsonl")
    parser.add_argument("--persist", type=str, default=SETTINGS.persist_path)
    parser.add_argument("--collection", type=str, default=SETTINGS.collection)
    args = parser.parse_args()

    docs = load_jsonl(args.dataset)
    retriever = HybridRetriever(persist_path=args.persist, collection=args.collection)
    retriever.index(docs)
    print(f"Indexed {len(docs)} books into Chroma at {args.persist} (collection: {args.collection}).")


if __name__ == "__main__":
    main()
