"""Ingest documents and answer questions from them."""
from __future__ import annotations

import os
from dataclasses import dataclass

from .chunking import chunk_pages, extract_pages
from .ollama import Ollama
from .store import Hit, Store

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages from the user's documents. "
    "Cite the passages you used with their numbers in square brackets, like [1] or [2][3]. "
    "If the passages do not contain the answer, say that the documents do not cover it. "
    "Do not use outside knowledge and do not invent details."
)


@dataclass
class Settings:
    ollama_url: str = "http://ollama:11434"
    embed_model: str = "nomic-embed-text"
    chat_model: str = "llama3.2:3b"
    db_path: str = "/data/rag.db"
    top_k: int = 4
    min_score: float = 0.2
    max_upload_mb: int = 25

    @classmethod
    def from_env(cls) -> "Settings":
        d = cls()
        return cls(
            ollama_url=os.environ.get("OLLAMA_URL", d.ollama_url),
            embed_model=os.environ.get("EMBED_MODEL", d.embed_model),
            chat_model=os.environ.get("CHAT_MODEL", d.chat_model),
            db_path=os.environ.get("RAG_DB", d.db_path),
            top_k=int(os.environ.get("TOP_K", d.top_k)),
            min_score=float(os.environ.get("MIN_SCORE", d.min_score)),
            max_upload_mb=int(os.environ.get("MAX_UPLOAD_MB", d.max_upload_mb)),
        )


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    context = "\n\n".join(
        f"[{i}] ({h.document}, page {h.page})\n{h.text}" for i, h in enumerate(hits, 1)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context passages:\n\n{context}\n\nQuestion: {question}"},
    ]


class Pipeline:
    def __init__(self, settings: Settings, store: Store | None = None, ollama: Ollama | None = None):
        self.s = settings
        self.store = store or Store(settings.db_path)
        self.ollama = ollama or Ollama(settings.ollama_url)

    def ingest(self, filename: str, data: bytes) -> dict:
        pages = extract_pages(filename, data)
        chunks = chunk_pages(pages)
        if not chunks:
            raise ValueError(f"{filename} has no text to index.")
        embeddings = self.ollama.embed(self.s.embed_model, [c.text for c in chunks])
        doc_id = self.store.add_document(filename, len(pages), chunks, embeddings, self.s.embed_model)
        return {"id": doc_id, "name": filename, "pages": len(pages), "chunks": len(chunks)}

    def ask(self, question: str, top_k: int | None = None) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("Ask a question first.")
        if not self.store.documents():
            return {"answer": "No documents yet. Upload a PDF or text file first.", "sources": []}
        [query] = self.ollama.embed(self.s.embed_model, [question])
        hits = [h for h in self.store.search(query, top_k or self.s.top_k, self.s.embed_model)
                if h.score >= self.s.min_score]
        if not hits:
            return {"answer": "I could not find anything about that in your documents.", "sources": []}
        answer = self.ollama.chat(self.s.chat_model, build_messages(question, hits))
        return {
            "answer": answer,
            "sources": [
                {"n": i, "document": h.document, "page": h.page, "score": round(h.score, 3), "text": h.text}
                for i, h in enumerate(hits, 1)
            ],
        }
