"""SQLite storage for documents, chunks and their embeddings, with cosine search."""
from __future__ import annotations

import math
import os
import sqlite3
import threading
import time
import uuid
from array import array
from dataclasses import dataclass

from .chunking import Chunk


@dataclass
class Hit:
    document_id: str
    document: str
    page: int
    text: str
    score: float


def _pack(vector: list[float]) -> bytes:
    return array("f", vector).tobytes()


def _unpack(blob: bytes) -> array:
    a = array("f")
    a.frombytes(blob)
    return a


def _normalize(vector) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else list(vector)


class Store:
    def __init__(self, path: str):
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.lock = threading.Lock()
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, pages INTEGER NOT NULL,
                chunks INTEGER NOT NULL, embed_model TEXT NOT NULL, added_at REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                page INTEGER NOT NULL, text TEXT NOT NULL, embedding BLOB NOT NULL);
            CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
            """
        )

    def close(self) -> None:
        self.db.close()

    def add_document(self, name: str, pages: int, chunks: list[Chunk], embeddings: list[list[float]],
                     embed_model: str) -> str:
        if len(chunks) != len(embeddings):
            raise ValueError("one embedding per chunk is required")
        doc_id = uuid.uuid4().hex[:12]
        with self.lock, self.db:
            self.db.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
                            (doc_id, name, pages, len(chunks), embed_model, time.time()))
            self.db.executemany(
                "INSERT INTO chunks (document_id, page, text, embedding) VALUES (?, ?, ?, ?)",
                [(doc_id, c.page, c.text, _pack(_normalize(e))) for c, e in zip(chunks, embeddings)],
            )
        return doc_id

    def documents(self) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT id, name, pages, chunks, embed_model, added_at FROM documents ORDER BY added_at DESC"
            ).fetchall()
        return [dict(zip(("id", "name", "pages", "chunks", "embed_model", "added_at"), r)) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self.lock, self.db:
            cur = self.db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return cur.rowcount > 0

    def search(self, query_embedding: list[float], top_k: int = 4, embed_model: str | None = None) -> list[Hit]:
        """Brute-force cosine similarity. Fine for a personal library of a few thousand chunks."""
        q = _normalize(query_embedding)
        sql = ("SELECT c.document_id, d.name, c.page, c.text, c.embedding FROM chunks c "
               "JOIN documents d ON d.id = c.document_id")
        params: tuple = ()
        if embed_model:
            sql += " WHERE d.embed_model = ?"
            params = (embed_model,)
        with self.lock:
            rows = self.db.execute(sql, params).fetchall()
        hits = []
        for doc_id, name, page, text, blob in rows:
            v = _unpack(blob)
            if len(v) != len(q):
                continue
            hits.append(Hit(doc_id, name, page, text, sum(a * b for a, b in zip(q, v))))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
