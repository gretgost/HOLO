"""Build HOLO Best-Skills PDFs into Google Drive and learn them into Cloud memory.

PDFs are real, readable files saved in ``MyDrive/MyAI/skills_pdf/``:
1. HOLO_Best_Skills_Handbook.pdf   — 15 chapters of the best thinking/study/life skills
2. HOLO_Math_Formula_Cheatsheet.pdf — every formula HOLO's calculator can use
3. HOLO_Skills_QA_Training.pdf     — Q&A practice dialogues (English/Banglish)

They are also ingested into HOLO's Cloud memory (kind="document") so the AI can
search them, and the Q&A dialogues are learned as kind="qa" + brain training pairs.
Zero external AI, zero API: PDF creation uses the local `fpdf2` library only.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Callable

from .skills_seed import FORMULA_SHEET, HANDBOOK_CHAPTERS, SKILL_DIALOGUES
from .storage import Storage

_PDF_NAMES = (
    "HOLO_Best_Skills_Handbook.pdf",
    "HOLO_Math_Formula_Cheatsheet.pdf",
    "HOLO_Skills_QA_Training.pdf",
)
_CHAR_MAP = str.maketrans({
    "×": "x", "÷": "/", "−": "-", "–": "-", "—": "-", "→": "->", "←": "<-",
    "²": "^2", "³": "^3", "½": "1/2", "±": "+/-", "≤": "<=", "≥": ">=",
    "π": "pi", "√": "sqrt", "Σ": "Sum", "°": " deg", "‘": "'", "’": "'",
    "“": '"', "”": '"', "…": "...", "•": "-", "।": ".", "\u00a0": " ",
})


def _latin(text: str) -> str:
    """Make text safe for the PDF core font (Latin-1)."""
    t = str(text or "").translate(_CHAR_MAP)
    t = t.encode("latin-1", "replace").decode("latin-1")
    t = t.replace("\ufffd", "?")
    return re.sub(r"\?{2,}", "?", t).strip()


def _is_latin(text: str) -> bool:
    try:
        str(text or "").encode("latin-1")
        return True
    except UnicodeEncodeError:
        return False


def _new_pdf(title: str):
    from fpdf import FPDF  # type: ignore

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(16, 16, 16)
    for setter, value in (
        ("set_title", _latin(title)),
        ("set_author", "HOLO by arafat54010"),
        ("set_creator", "HOLO skills_pdf builder (zero AI, zero API)"),
    ):
        try:
            getattr(pdf, setter)(value)
        except Exception:
            pass
    try:
        from datetime import datetime
        pdf.set_creation_date(datetime(2026, 1, 1, 0, 0, 0))
    except Exception:
        pass
    return pdf


def _cover(pdf: Any, title: str, subtitle: str) -> None:
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 26)
    pdf.ln(45)
    pdf.multi_cell(0, 13, _latin(title), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 13)
    pdf.multi_cell(0, 8, _latin(subtitle), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)
    pdf.set_font("Helvetica", "I", 10)
    note = ("Made for HOLO — a 100% from-scratch personal AI by arafat54010. "
            "Zero external AI model, zero API. Learned into Cloud memory + own brain.")
    pdf.multi_cell(0, 6, _latin(note), align="C", new_x="LMARGIN", new_y="NEXT")


def _h1(pdf: Any, text: str) -> None:
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(20, 60, 120)
    pdf.multi_cell(0, 8, _latin(text), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)


def _h2(pdf: Any, text: str) -> None:
    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 12.5)
    pdf.multi_cell(0, 7, _latin(text), new_x="LMARGIN", new_y="NEXT")


def _p(pdf: Any, text: str) -> None:
    pdf.set_font("Helvetica", "", 10.5)
    pdf.multi_cell(0, 5.6, _latin(text), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1.5)


def _bullet(pdf: Any, text: str) -> None:
    pdf.set_font("Helvetica", "", 10.5)
    pdf.set_x(pdf.l_margin + 3)
    pdf.multi_cell(0, 5.6, _latin("- " + text), new_x="LMARGIN", new_y="NEXT")


def _build_handbook(path: Path) -> Path:
    pdf = _new_pdf("HOLO Best-Skills Handbook")
    _cover(
        pdf,
        "HOLO Best-Skills Handbook",
        "The best thinking, study, calculation and life skills for your personal AI",
    )
    pdf.add_page()
    _h1(pdf, "Contents")
    for i, ch in enumerate(HANDBOOK_CHAPTERS, 1):
        _bullet(pdf, f"Chapter {i}: {str(ch['title']).split('—', 1)[-1].strip()}")
    for i, ch in enumerate(HANDBOOK_CHAPTERS, 1):
        pdf.add_page()
        _h1(pdf, f"{ch['title']}")
        for para in ch.get("paragraphs", []):  # type: ignore[union-attr]
            _p(pdf, str(para))
        for b in ch.get("bullets", []):  # type: ignore[union-attr]
            _bullet(pdf, str(b))
    pdf.output(str(path))
    return path


def _build_formulas(path: Path) -> Path:
    pdf = _new_pdf("HOLO Math Formula Cheatsheet")
    _cover(
        pdf,
        "HOLO Math Formula Cheatsheet",
        "Arithmetic, algebra, geometry, statistics, physics and daily-life formulas",
    )
    for section in FORMULA_SHEET:
        pdf.add_page()
        _h1(pdf, str(section["title"]))
        for name, body in section.get("items", []):  # type: ignore[union-attr]
            _h2(pdf, str(name))
            _p(pdf, str(body))
    pdf.output(str(path))
    return path


def _build_qa(path: Path) -> Path:
    pdf = _new_pdf("HOLO Skills Q&A Training")
    _cover(
        pdf,
        "HOLO Skills Q&A Training",
        "Practice questions and answers used to train HOLO's memory and own brain",
    )
    pdf.add_page()
    _h1(pdf, "How to use this book")
    _p(pdf, "Every Q&A below is also stored in HOLO's Cloud memory and used as training data for the from-scratch HOLO brain. Ask HOLO any of these questions to test it. Bangla-script dialogues are kept in skills_seed.py / Cloud memory; this PDF prints the English and Banglish ones.")
    shown = 0
    skipped = 0
    for i, d in enumerate(SKILL_DIALOGUES, 1):
        q, a = str(d.get("q", "")), str(d.get("a", ""))
        if not (_is_latin(q) and _is_latin(a)):
            skipped += 1
            continue
        if shown % 12 == 0:
            pdf.add_page()
            _h1(pdf, f"Q&A Practice — Part {shown // 12 + 1}")
        shown += 1
        pdf.set_font("Helvetica", "B", 10.5)
        pdf.multi_cell(0, 5.6, _latin(f"Q{shown}. {q}"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10.5)
        pdf.set_x(pdf.l_margin + 3)
        pdf.multi_cell(0, 5.6, _latin(f"A: {a}"), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
    if shown == 0:
        _p(pdf, "No Latin Q&A rows found.")
    pdf.output(str(path))
    return path


_BUILDERS: dict[str, Callable[[Path], Path]] = {
    "HOLO_Best_Skills_Handbook.pdf": _build_handbook,
    "HOLO_Math_Formula_Cheatsheet.pdf": _build_formulas,
    "HOLO_Skills_QA_Training.pdf": _build_qa,
}


def skills_dir(storage: Storage) -> Path:
    d = storage.root / "skills_pdf"
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_skills_pdfs(storage: Storage) -> dict[str, Any]:
    """Create/refresh the three skills PDFs in Cloud storage. Returns file info."""
    out_dir = skills_dir(storage)
    files: dict[str, str] = {}
    errors: list[str] = []
    for name in _PDF_NAMES:
        target = out_dir / name
        try:
            _BUILDERS[name](target)
            files[name] = str(target)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
            if target.exists():
                files[name] = str(target)
    return {"dir": str(out_dir), "files": files, "errors": errors}


def ensure_skills_pdfs(storage: Storage, memory: Any = None, ingest: bool = True) -> dict[str, Any]:
    """Build PDFs, then ingest any not-yet-learned PDF into Cloud memory."""
    built = build_skills_pdfs(storage)
    ingested: list[dict[str, Any]] = []
    if ingest and memory is not None:
        from .knowledge import ingest_file

        index = storage.load_json("knowledge/index.json", {}) or {}
        known_names = {str(v.get("filename")) for v in index.values() if isinstance(v, dict)}
        for name, fpath in built["files"].items():
            if name in known_names:
                ingested.append({"status": "skipped", "filename": name, "message": "Already learned"})
                continue
            try:
                ingested.append(ingest_file(storage, memory, fpath))
            except Exception as exc:
                ingested.append({"status": "error", "filename": name, "message": f"{type(exc).__name__}: {exc}"})
    built["ingested"] = ingested
    return built


def pdf_summary(result: dict[str, Any]) -> str:
    lines: list[str] = []
    files = result.get("files") or {}
    for name, path in files.items():
        try:
            kb = max(1, round(Path(path).stat().st_size / 1024))
        except Exception:
            kb = 0
        lines.append(f"- `{name}` ({kb} KB) — `{path}`")
    for ing in result.get("ingested") or []:
        emoji = "✅" if ing.get("status") == "ingested" else ("⏭️" if ing.get("status") == "skipped" else "⚠️")
        lines.append(f"{emoji} {ing.get('filename')}: {ing.get('message')}")
    for err in result.get("errors") or []:
        lines.append(f"⚠️ {err}")
    return "\n".join(lines)
