"""Retrieve relevant support corpus chunks from ChromaDB."""

from __future__ import annotations

from pathlib import Path
from typing import Any


COLLECTION_NAME = "support_corpus"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MAX_DISTANCE = 1.5
_MODEL = None
_COLLECTION = None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _get_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
    return _MODEL


def _get_collection():
    global _COLLECTION
    if _COLLECTION is None:
        import chromadb

        chroma_dir = _repo_root() / "chroma_db"
        client = chromadb.PersistentClient(path=str(chroma_dir))
        _COLLECTION = client.get_collection(COLLECTION_NAME)
    return _COLLECTION


def retrieve(query: str, domain: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Return matching corpus chunks for a query, filtered by source domain."""

    if not query.strip() or not domain.strip() or top_k <= 0:
        return []

    try:
        collection = _get_collection()

        if collection.count() == 0:
            return []

        model = _get_model()
        query_embedding = model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()[0]

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"domain": domain.lower().strip()},
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        return []

    documents = results.get("documents", [[]])[0] or []
    metadatas = results.get("metadatas", [[]])[0] or []
    distances = results.get("distances", [[]])[0] or []

    chunks: list[dict[str, Any]] = []
    for document, metadata, distance in zip(documents, metadatas, distances):
        if distance is None or float(distance) > MAX_DISTANCE:
            continue
        chunks.append(
            {
                "text": document,
                "source_file": (metadata or {}).get("source_file", "unknown"),
                "distance": float(distance),
            }
        )

    return chunks
