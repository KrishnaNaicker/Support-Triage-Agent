"""Build the local ChromaDB support corpus from repo data files."""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


SUPPORTED_EXTENSIONS = {".txt", ".md", ".html"}
DOMAINS = ("hackerrank", "claude", "visa")
COLLECTION_NAME = "support_corpus"
MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_TOKENS = 400
CHUNK_OVERLAP = 50


class HTMLTextExtractor(HTMLParser):
    """Extract visible text with the Python standard library parser."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text:
            self.parts.append(text)

    def text(self) -> str:
        return " ".join(self.parts)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def domain_for_path(path: Path) -> str | None:
    path_parts = {part.lower() for part in path.parts}
    for domain in DOMAINS:
        if domain in path_parts:
            return domain
    return None


def iter_supported_files(data_dir: Path) -> Iterable[tuple[str, Path]]:
    for domain in DOMAINS:
        domain_dir = data_dir / domain
        if not domain_dir.exists():
            continue
        for path in sorted(domain_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                detected_domain = domain_for_path(path)
                if detected_domain == domain:
                    yield domain, path


def read_text(path: Path) -> str | None:
    try:
        raw_text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        print(f"Warning: failed to read {path}: {exc}", file=sys.stderr)
        return None

    if path.suffix.lower() != ".html":
        return raw_text

    parser = HTMLTextExtractor()
    try:
        parser.feed(raw_text)
    except Exception as exc:
        print(f"Warning: failed to parse HTML {path}: {exc}", file=sys.stderr)
        return None
    return parser.text()


def chunk_text(text: str) -> list[str]:
    words = text.split()
    if not words:
        return []

    step = CHUNK_TOKENS - CHUNK_OVERLAP
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + CHUNK_TOKENS]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def chunk_id(domain: str, source_file: str, chunk_index: int, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"{domain}:{source_file}:{chunk_index}:{digest}"


def recreate_collection(client: chromadb.ClientAPI):
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    return client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def ingest(data_dir: Path, chroma_dir: Path, batch_size: int = 64) -> int:
    data_dir = data_dir.resolve()
    chroma_dir = chroma_dir.resolve()

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}. Check the repo structure."
        )

    files = list(iter_supported_files(data_dir))
    files_per_domain = Counter(domain for domain, _ in files)

    print("Files found:")
    for domain in DOMAINS:
        print(f"  {domain}: {files_per_domain[domain]}")

    documents: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    ids: list[str] = []
    chunks_per_domain: dict[str, int] = defaultdict(int)

    for domain, path in tqdm(files, desc="Chunking files"):
        text = read_text(path)
        if text is None:
            continue

        source_file = path.name
        for index, chunk in enumerate(chunk_text(text)):
            documents.append(chunk)
            metadatas.append(
                {
                    "domain": domain,
                    "source_file": source_file,
                    "chunk_index": index,
                }
            )
            ids.append(chunk_id(domain, source_file, index, chunk))
            chunks_per_domain[domain] += 1

    print("Chunks created:")
    for domain in DOMAINS:
        print(f"  {domain}: {chunks_per_domain[domain]}")

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = recreate_collection(client)

    if not documents:
        print("Total chunks: 0")
        return 0

    model = SentenceTransformer(MODEL_NAME)
    for start in tqdm(range(0, len(documents), batch_size), desc="Embedding chunks"):
        end = start + batch_size
        batch_docs = documents[start:end]
        embeddings = model.encode(
            batch_docs,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()
        collection.add(
            ids=ids[start:end],
            documents=batch_docs,
            metadatas=metadatas[start:end],
            embeddings=embeddings,
        )

    print(f"Total chunks: {len(documents)}")
    return len(documents)


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(
        description="Ingest support docs into a fresh local ChromaDB collection."
    )
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--chroma-dir", type=Path, default=root / "chroma_db")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        ingest(args.data_dir, args.chroma_dir, args.batch_size)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
