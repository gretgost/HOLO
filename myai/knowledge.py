"""Non-AI file ingestion (txt, md, csv, json, py, html, pdf) into Cloud memory."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Iterable

from .memory import MemoryStore
from .storage import Storage, utc_now

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".csv", ".json", ".py", ".log", ".rst", ".html", ".htm"}
MAX_TEXT_CHARS = 200_000


def clean_text(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def extract_text_from_file(path: str | Path) -> str:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(p))
        pages = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                pages.append("")
            if sum(len(x) for x in pages) > MAX_TEXT_CHARS:
                break
        return clean_text("\n\n".join(pages))[:MAX_TEXT_CHARS]
    if suffix in TEXT_SUFFIXES:
        raw = p.read_text(encoding="utf-8", errors="ignore")
        if suffix in {".html", ".htm"}:
            from .research import extract_text_from_html

            raw = extract_text_from_html(raw)
        return clean_text(raw)[:MAX_TEXT_CHARS]
    raise ValueError(f"Unsupported file type: {suffix or '(none)'}")


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 180, max_chunks: int = 80) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    chunks, start, n = [], 0, len(text)
    while start < n and len(chunks) < max_chunks:
        end = min(n, start + chunk_size)
        if end < n:
            cut = text.rfind("\n", start + chunk_size // 2, end)
            if cut == -1:
                cut = text.rfind(" ", start + chunk_size // 2, end)
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def ingest_file(storage: Storage, memory: MemoryStore, file_path: str | Path) -> dict[str, Any]:
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        return {"status": "error", "filename": str(file_path), "message": "File not found."}
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    index = storage.load_json("knowledge/index.json", {}) or {}
    if digest in index:
        return {"status": "skipped", "filename": path.name, "chunks": index[digest].get("chunks", 0), "message": "Agei shekha hoyeche!"}
    try:
        text = extract_text_from_file(path)
    except Exception as exc:
        return {"status": "error", "filename": path.name, "message": f"{type(exc).__name__}: {exc}"}
    chunks = chunk_text(text)
    if not chunks:
        return {"status": "error", "filename": path.name, "message": "No readable text found."}
    ids = []
    for i, ch in enumerate(chunks, 1):
        try:
            note, created = memory.add(
                f"[{path.name} — part {i}/{len(chunks)}]\n{ch}",
                kind="document",
                tags=["file", path.suffix.lower().lstrip(".")],
                source=path.name,
                meta={"file_hash": digest, "chunk_index": i - 1},
                force=True,
            )
            if note and created:
                ids.append(note["id"])
        except ValueError:
            continue
    index[digest] = {"filename": path.name, "size": len(raw), "chunks": len(ids), "created_at": utc_now()}
    storage.save_json("knowledge/index.json", index)
    return {"status": "ingested", "filename": path.name, "chunks": len(ids), "message": f"{len(ids)} chunks learned!"}


def ingest_files(storage: Storage, memory: MemoryStore, files: Any) -> list[dict[str, Any]]:
    if not files:
        return []
    paths: Iterable[Any] = [files] if isinstance(files, (str, Path)) else files
    out = []
    for item in paths:
        if item is None:
            continue
        p = (item.get("path") or item.get("name")) if isinstance(item, dict) else getattr(item, "name", item)
        if p:
            out.append(ingest_file(storage, memory, p))
    return out
