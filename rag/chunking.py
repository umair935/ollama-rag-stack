"""Text extraction and chunking."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass


@dataclass
class Page:
    number: int  # 1-based; plain-text files are a single page
    text: str


@dataclass
class Chunk:
    page: int
    text: str


class UnsupportedFile(Exception):
    pass


def extract_pages(filename: str, data: bytes) -> list[Page]:
    name = filename.lower()
    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError:  # pragma: no cover - installed in the image
            raise UnsupportedFile("PDF support needs the pypdf package") from None
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [Page(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
        except Exception as e:
            raise UnsupportedFile(f"Could not read {filename} as a PDF: {e}") from None
        if not any(p.text.strip() for p in pages):
            raise UnsupportedFile(f"{filename} has no extractable text (it may be a scanned image).")
        return pages
    if name.endswith((".txt", ".md")):
        return [Page(1, data.decode("utf-8", "replace"))]
    raise UnsupportedFile("Upload a .pdf, .txt or .md file.")


def normalize(text: str) -> str:
    text = text.replace("\r", "")
    text = re.sub(r"-\n(?=\w)", "", text)           # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def chunk_pages(pages: list[Page], size: int = 900, overlap: int = 150) -> list[Chunk]:
    """Split each page into chunks of roughly `size` characters, breaking on
    paragraph and sentence boundaries where possible, with `overlap` characters
    carried over so an answer that spans a boundary is not lost."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[Chunk] = []
    for page in pages:
        text = normalize(page.text)
        if not text:
            continue
        pieces: list[str] = []
        for para in text.split("\n\n"):
            para = para.replace("\n", " ").strip()
            if len(para) <= size:
                pieces.append(para)
            else:
                pieces.extend(_split_long(para, size))
        current = ""
        for piece in pieces:
            if current and len(current) + 1 + len(piece) > size:
                chunks.append(Chunk(page.number, current))
                tail = current[-overlap:]
                tail = tail[tail.find(" ") + 1:] if " " in tail else tail
                current = f"{tail} {piece}".strip()
            else:
                current = f"{current} {piece}".strip()
        if current:
            chunks.append(Chunk(page.number, current))
    return chunks


def _split_long(paragraph: str, size: int) -> list[str]:
    out, current = [], ""
    for sentence in _SENTENCE_END.split(paragraph):
        while len(sentence) > size:  # a single huge "sentence": hard wrap on a space
            cut = sentence.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            out.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if current and len(current) + 1 + len(sentence) > size:
            out.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        out.append(current)
    return out
