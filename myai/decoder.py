"""Phonetic Banglish Decoder + Non-AI Dictionary lookup (zero API key)."""

from __future__ import annotations

import re
from typing import Any

from .holo_seed import PHONETIC_MAP, VOCAB_BANK
from .skills_seed import EXTRA_GLOSSARY

_WORD_RE = re.compile(r"[A-Za-z]+")
_CLEAN_RE = re.compile(r"[^a-z0-9\u0980-\u09FF]+")
_QA_STOP = {
    "what", "is", "are", "was", "were", "the", "a", "an", "of", "to", "do", "does", "did",
    "how", "explain", "tell", "about", "please", "can", "could", "would",
    "ki", "kivabe", "kibhabe", "keno", "kemon", "koto", "korbo", "koro", "hoy", "hobe",
    "ta", "ei", "se", "eta", "ektu", "bolo", "jante", "chai", "parbo", "pari",
}


def normalize_banglish(text: str) -> str:
    """Normalize phonetic Banglish spelling for intent/emotion/search matching."""
    if not text:
        return ""

    def repl(match: re.Match[str]) -> str:
        w = match.group(0)
        lw = w.lower()
        return PHONETIC_MAP.get(lw, w)

    return _WORD_RE.sub(repl, text)


def fuzzy_ratio(a: str, b: str) -> float:
    """Uses RapidFuzz if installed, else pure-Python SequenceMatcher."""
    a_n = normalize_banglish((a or "").lower().strip())
    b_n = normalize_banglish((b or "").lower().strip())
    if not a_n or not b_n:
        return 0.0
    try:
        from rapidfuzz import fuzz  # type: ignore

        return float(fuzz.token_set_ratio(a_n, b_n)) / 100.0
    except Exception:
        from difflib import SequenceMatcher

        return float(SequenceMatcher(None, a_n, b_n).ratio())


def qa_similarity(query: str, question: str) -> float:
    """Robust similarity for Q&A matching (0..1).

    Unlike plain token_set_ratio, a tiny query that is merely a subset of a long
    question can NOT get a perfect score. This prevents wrong answers like
    \"math\" matching \"math-e percentage ber korar niyom ki?\".
    """
    qn = normalize_banglish((query or "").lower().strip())
    tn = normalize_banglish((question or "").lower().strip())
    qc = " ".join(_CLEAN_RE.sub(" ", qn).split())
    tc = " ".join(_CLEAN_RE.sub(" ", tn).split())
    if not qc or not tc:
        return 0.0
    if qc == tc:
        return 1.0
    q_tokens, t_tokens = set(qc.split()), set(tc.split())
    overlap = q_tokens & t_tokens
    dice = 2.0 * len(overlap) / max(1, len(q_tokens) + len(t_tokens))
    coverage = len(overlap) / max(1, len(q_tokens))
    try:
        from rapidfuzz import fuzz  # type: ignore

        sort_r = float(fuzz.token_sort_ratio(qc, tc)) / 100.0
        ratio_r = float(fuzz.ratio(qc, tc)) / 100.0
    except Exception:
        from difflib import SequenceMatcher

        sort_r = float(SequenceMatcher(None, " ".join(sorted(q_tokens)), " ".join(sorted(t_tokens))).ratio())
        ratio_r = float(SequenceMatcher(None, qc, tc).ratio())
    if len(q_tokens) >= 2 and coverage >= 0.6:
        try:
            from rapidfuzz import fuzz  # type: ignore

            sort_r = max(sort_r, 0.9 * float(fuzz.token_set_ratio(qc, tc)) / 100.0)
        except Exception:
            sort_r = max(sort_r, 0.9 * coverage)
    if len(q_tokens) < 2 and qc not in t_tokens:
        sort_r = min(sort_r, 0.55)
    base = 0.50 * dice + 0.30 * sort_r + 0.20 * ratio_r
    boosted = 0.85 * sort_r if coverage >= 0.75 and len(q_tokens) >= 2 else 0.0
    # Question-scaffolding words ("what is", "ki", "explain", "kivabe") carry no
    # topic. Compare the remaining content words so "what is active recall?"
    # matches "active recall ki?"; still require >= 2 shared content words.
    q_content = {t for t in q_tokens if t not in _QA_STOP}
    t_content = {t for t in t_tokens if t not in _QA_STOP}
    core = 0.0
    if len(q_content) >= 2 and len(t_content) >= 2:
        shared = q_content & t_content
        if len(shared) >= 2:
            union = q_content | t_content
            jacc = len(shared) / len(union)
            cov_q = len(shared) / len(q_content)
            if jacc >= 0.6 or (cov_q >= 0.99 and len(q_content) >= 2):
                core = 0.9 * (0.6 * jacc + 0.4 * cov_q)
    return round(max(base, boosted, core), 4)


def lookup_local_vocab(word: str) -> dict[str, str] | None:
    w = (word or "").strip().lower()
    if not w:
        return None
    for entry in list(VOCAB_BANK) + list(EXTRA_GLOSSARY):
        if entry["word"].lower() == w:
            return entry
    return None


def lookup_online_dictionary(word: str, timeout: int = 6) -> dict[str, Any] | None:
    """Free, no-API-key English dictionary lookup via dictionaryapi.dev."""
    w = re.sub(r"[^a-zA-Z\-']", "", (word or "").strip()).lower()
    if not w or len(w) > 40:
        return None
    try:
        import requests  # type: ignore

        r = requests.get(
            f"https://api.dictionaryapi.dev/api/v2/entries/en/{w}",
            headers={"User-Agent": "HOLO-Personal/3.0"},
            timeout=timeout,
        )
        if r.status_code != 200:
            return None
        data = r.json()
        if not isinstance(data, list) or not data:
            return None
        entry = data[0]
        phonetic = entry.get("phonetic") or ""
        meanings_out: list[str] = []
        example = ""
        for m in entry.get("meanings", [])[:2]:
            pos = m.get("partOfSpeech", "")
            defs = m.get("definitions", [])
            if defs:
                d = defs[0]
                meanings_out.append(f"*({pos})* {d.get('definition', '')}")
                if not example and d.get("example"):
                    example = d["example"]
        if not meanings_out:
            return None
        return {
            "word": entry.get("word", w),
            "phonetic": phonetic,
            "meanings": meanings_out,
            "example": example,
        }
    except Exception:
        return None
