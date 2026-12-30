"""Stores a book's passages in ChromaDB and searches the ones the reader has reached."""

import hashlib
import os
from typing import Dict, List

import chromadb
from chromadb.config import Settings

from .embeddings import get_embedding_generator

# Change this when the way books are split changes, so that old indexes are not reused.
INDEX_VERSION = "2"


def book_id_for(data: bytes) -> str:
    """An id based on the file's contents, so any title works and reopening a book finds its index."""
    return "book-" + hashlib.sha256(INDEX_VERSION.encode() + data).hexdigest()[:32]


class VectorStore:
    def __init__(self, persist_directory: str = "./data/chroma_db", embedder=None):
        persist_directory = os.path.abspath(persist_directory)
        os.makedirs(persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=persist_directory, settings=Settings(anonymized_telemetry=False)
        )
        self.embedder = embedder or get_embedding_generator()

    def _collection(self, book_id: str):
        return self.client.get_or_create_collection(name=book_id, metadata={"hnsw:space": "cosine"})

    def add_book(self, book_id: str, passages: List[Dict]) -> None:
        """Index a book. Does nothing if it is already indexed; replaces a half-finished index."""
        collection = self._collection(book_id)
        if collection.count() == len(passages):
            return
        if collection.count():
            self.delete_book(book_id)
            collection = self._collection(book_id)
        for start in range(0, len(passages), 256):
            batch = passages[start:start + 256]
            texts = [p["text"] for p in batch]
            collection.add(
                ids=[str(start + i) for i in range(len(batch))],
                embeddings=self.embedder.embed_texts(texts),
                documents=texts,
                metadatas=[{"page": p["page"]} for p in batch],
            )

    def search(self, query: str, book_id: str, up_to_page: int, n_results: int = 5) -> List[Dict]:
        """The passages closest to the query, from pages 1 to `up_to_page` only.

        The limit has no default on purpose: a caller can't forget it and search the whole book.
        """
        found = self._collection(book_id).query(
            query_embeddings=[self.embedder.embed_text(query)],
            n_results=n_results,
            where={"page": {"$lte": up_to_page}},
        )
        return [
            {"text": text, "page": meta["page"]}
            for text, meta in zip(found["documents"][0], found["metadatas"][0])
        ]

    def delete_book(self, book_id: str) -> None:
        self.client.delete_collection(book_id)
