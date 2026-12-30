"""Pure-Python hybrid memory (Hashing + BM25 + RapidFuzz Banglish matching, zero AI)."""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from .decoder import fuzzy_ratio, normalize_banglish, qa_similarity
from .storage import Storage

_TOKEN_RE = re.compile(r"(?:[^\W_]|[\u0980-\u09FF])+", re.UNICODE)
_SECRET_RE = re.compile(
    r"(?i)(?:\b(?:password|passcode|passwd|otp|api[_ -]?key|secret[_ -]?key|"
    r"access[_ -]?token|private[_ -]?key|cvv|cvc|card number)\b|"
    r"পাসওয়ার্ড|পাসওয়ার্ড|ওটিপি|পিন নম্বর|কার্ড নম্বর|সিভিভি)"
)
_LONG_DIGITS_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){13,19}(?!\d)")
_STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "in", "on", "at", "of", "to", "for",
    "and", "or", "i", "me", "my", "you", "ki", "kী", "কে", "কেন", "এবং", "বা", "এর", "ও",
}


def contains_secret(text: str) -> bool:
    if not text:
        return False
    if _LONG_DIGITS_RE.search(text):
        return True
    for match in _SECRET_RE.finditer(text):
        window = text[match.end(): match.end() + 50]
        # Word boundaries matter: "share korbo" must NOT look like "are korbo".
        sep = re.search(r"=>|->|::|\||[:=]|(?:\b(?:is|are)|হলো|হল|হচ্ছে)\s+", window[:28], flags=re.IGNORECASE)
        if sep:
            after = window[sep.end():].strip().lstrip("\"'`")
            tok = after.split()[0].strip("\"'`।.,;:") if after.split() else ""
            if len(tok) >= 4:
                return True
        direct = re.match(r"\s*[\"'`]?([A-Za-z0-9@#$%^&*!._-]{5,})", window)
        if direct and any(ch.isdigit() for ch in direct.group(1)):
            return True
    return False


def tokenize(text: str) -> list[str]:
    norm = normalize_banglish((text or "").lower())
    return [t for t in _TOKEN_RE.findall(norm) if t not in _STOPWORDS]


class HashingEmbedder:
    name = "holo-hashing-v3"
    dim = 512

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            self._add(vec, "w:" + tok, 2.0)
            padded = f"<{tok}>"
            for n in (3, 4):
                for i in range(max(0, len(padded) - n + 1)):
                    self._add(vec, f"c:{padded[i:i + n]}", 0.5)
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [round(v / norm, 6) for v in vec]
        return vec

    def _add(self, vec: list[float], feat: str, weight: float) -> None:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "big")
        vec[val % self.dim] += (1.0 if (val >> 63) & 1 else -1.0) * weight


def _dot(a: list[float], b: list[float]) -> float:
    return float(sum(x * y for x, y in zip(a, b))) if a and b and len(a) == len(b) else 0.0


def _bm25(qtoks: list[str], doc_text: str) -> float:
    if not qtoks:
        return 0.0
    dtoks = tokenize(doc_text)
    if not dtoks:
        return 0.0
    counts = Counter(dtoks)
    uniq = set(qtoks)
    return sum(counts[q] / (counts[q] + 1.2) for q in uniq if counts.get(q, 0) > 0) / len(uniq)


class MemoryStore:
    def __init__(self, storage: Storage, filename: str = "memory/notes.jsonl", min_score: float = 0.10):
        self.storage = storage
        self.embedder = HashingEmbedder()
        self.filename = filename
        self.min_score = min_score
        self._notes: list[dict[str, Any]] | None = None

    def _load(self) -> list[dict[str, Any]]:
        if self._notes is None:
            self._notes = self.storage.read_jsonl(self.filename)
        return self._notes

    def __len__(self) -> int:
        return len(self._load())

    def add(
        self,
        text: str,
        kind: str = "fact",
        tags: list[str] | None = None,
        source: str = "",
        sources: list[dict[str, Any]] | None = None,
        meta: dict[str, Any] | None = None,
        force: bool = False,
    ) -> tuple[dict[str, Any] | None, bool]:
        text = (text or "").strip()
        if not text:
            return None, False
        if contains_secret(text):
            raise ValueError("Refusing to store secret.")
        notes = self._load()
        norm = " ".join(text.lower().split())
        if not force:
            for n in notes:
                if " ".join(str(n.get("text", "")).lower().split()) == norm and n.get("kind") == kind:
                    return dict(n), False
        note = {
            "id": uuid.uuid4().hex[:10],
            "kind": kind,
            "text": text,
            "tags": list(tags or []),
            "source": source,
            "sources": list(sources or []),
            "meta": dict(meta or {}),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "embed_model": self.embedder.name,
            "embedding": self.embedder.embed(text),
        }
        self.storage.append_jsonl("memory", note, filename="notes.jsonl")
        notes.append(note)
        return dict(note), True

    def search(self, query: str, top_k: int = 5, kinds: list[str] | None = None, min_score: float | None = None) -> list[dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            return []
        notes = self._load()
        if not notes:
            return []
        min_score = self.min_score if min_score is None else min_score
        qvec = self.embedder.embed(query)
        qtoks = tokenize(query)
        scored: list[tuple[float, dict[str, Any]]] = []
        for n in notes:
            if kinds and n.get("kind") not in kinds:
                continue
            target_text = str((n.get("meta") or {}).get("question") or n.get("text", ""))
            vec = n.get("embedding") or []
            if n.get("embed_model") != self.embedder.name or len(vec) != len(qvec):
                vec = self.embedder.embed(str(n.get("text", "")))
            cos = _dot(qvec, vec)
            bm = _bm25(qtoks, str(n.get("text", "")))
            fz = qa_similarity(query, target_text) if n.get("kind") == "qa" else 0.0
            score = max(0.45 * cos + 0.55 * bm, fz)
            if score >= min_score:
                scored.append((score, n))
        scored.sort(key=lambda p: p[0], reverse=True)
        out: list[dict[str, Any]] = []
        for s, n in scored[:top_k]:
            item = dict(n)
            item["score"] = round(s, 4)
            out.append(item)
        return out

    def search_qa(self, query: str, top_k: int = 3, min_score: float = 0.68) -> list[dict[str, Any]]:
        """Find the closest taught/seed Q&A pairs using robust full-question similarity.

        Newer notes win ties, so re-teaching a question updates the answer.
        """
        query = (query or "").strip()
        if not query:
            return []
        notes = self._load()
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for n in notes:
            if n.get("kind") != "qa":
                continue
            meta = n.get("meta") if isinstance(n.get("meta"), dict) else {}
            question = str(meta.get("question") or "").strip()
            answer = str(meta.get("answer") or "").strip()
            if not question or not answer:
                parts = str(n.get("text", "")).split("\nA: ", 1)
                if len(parts) == 2:
                    question = question or parts[0].removeprefix("Q: ").strip()
                    answer = answer or parts[1].strip()
            if not question or not answer:
                continue
            score = qa_similarity(query, question)
            if score >= min_score:
                scored.append((score, str(n.get("created_at") or ""), n))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        out: list[dict[str, Any]] = []
        for score, _created, n in scored[:top_k]:
            item = dict(n)
            item["score"] = round(score, 4)
            out.append(item)
        return out

    def latest_profile(self, field: str) -> dict[str, Any] | None:
        """Return the newest saved profile fact (e.g. the user's name)."""
        for n in reversed(self._load()):
            if n.get("kind") != "fact":
                continue
            meta = n.get("meta") if isinstance(n.get("meta"), dict) else {}
            if meta.get("profile_field") == field and meta.get("profile_value"):
                return dict(n)
        return None

    def delete(self, note_id: str) -> bool:
        notes = self._load()
        kept = [n for n in notes if n.get("id") != note_id]
        if len(kept) == len(notes):
            return False
        self._notes = kept
        self.storage.write_jsonl(self.filename, kept)
        return True
