"""HOLO self-test suite (offline, deterministic, zero AI, zero API).

Run from chat:  /selftest      or in Python:  from myai.selftest import run_selftests
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .math_tool import try_auto_calculate, try_math_skill
from .normal_tools import try_time_date, try_unit_convert


def _exists(assistant: Any, message: str) -> tuple[str, str, str]:
    """Run one offline chat turn (auto-research temporarily off)."""
    prev = assistant.settings.auto_research_fallback
    assistant.settings.auto_research_fallback = False
    try:
        res = assistant.answer(message)
        return res.text, res.mode, " ".join(res.text.split())
    finally:
        assistant.settings.auto_research_fallback = prev


def run_selftests(assistant: Any) -> dict[str, Any]:
    results: list[tuple[bool, str, str]] = []

    def check(name: str, cond: Any, detail: str = "") -> None:
        results.append((bool(cond), name, str(detail)[:240]))

    # ------------------------------------------------------------ 1) math skills
    math_cases = [
        ("2 + 2 * 3", ["8"]),
        ("what is 2+2?", ["4"]),
        ("২ + ২ * ৩ কত?", ["8"]),
        ("20% of 500", ["100"]),
        ("৫০০ এর ২০% কত?", ["100"]),
        ("sqrt(144) + 5^2", ["37"]),
        ("average of 10, 20, 30, 40", ["25"]),
        ("sum of 1, 2, 3, 4", ["10"]),
        ("5!", ["120"]),
        ("12 + 8 / 4", ["14"]),
        ("20% discount on 1500", ["300", "1,200"]),
        ("1500 er 20% discount", ["300", "1,200"]),
        ("simple interest on 5000 at 10% for 2 years", ["1,000", "6,000"]),
        ("compound interest on 1000 at 10% for 2 years", ["1,210", "210"]),
        ("cost price 100 selling price 120", ["20", "Profit"]),
        ("solve x^2 - 5x + 6 = 0", ["x = 2", "x = 3"]),
        ("solve 2x + 6 = 0", ["x = -3"]),
        ("percentage increase from 200 to 250", ["25%", "increase"]),
        ("BMI for 70 kg and 175 cm", ["22.86", "Healthy"]),
        ("বিএমআই ৭০ কেজি ১৭৫ সেমি", ["22.86", "Healthy"]),
        ("days between 2025-01-01 and 2025-12-31", ["364 days"]),
    ]
    for text, must in math_cases:
        try:
            out = try_math_skill(text) or ""
        except Exception as exc:
            out = f"ERR {type(exc).__name__}: {exc}"
        missing = [m for m in must if m not in out]
        check(f"math: {text}", not missing, f"missing {missing} in {out!r}")

    check("math rejects date as subtraction", try_auto_calculate("2025-01-01") is None)
    check("math rejects chit-chat", try_auto_calculate("amar 2 ta boi ache") is None)
    check("math rejects division by zero", try_auto_calculate("100 / 0") is None)

    unit = try_unit_convert("10 km to mile") or ""
    check("unit: km -> mile", "6.21371" in unit, unit)
    unit2 = try_unit_convert("2 gb to mb") or ""
    check("unit: gb -> mb", "2048" in unit2, unit2)
    unit3 = try_unit_convert("30 c to f") or ""
    check("unit: C -> F", "86" in unit3, unit3)
    check("time/date tool works", bool(try_time_date("এখন কয়টা বাজে?")))

    # ------------------------------------------------------------ 2) memory robustness
    try:
        qa_lenient = assistant.memory.search_qa("math", top_k=1, min_score=0.0)
        score = qa_lenient[0]["score"] if qa_lenient else 0.0
        check("single-word query can't hijack Q&A", not assistant.memory.search_qa("math", top_k=1, min_score=assistant.settings.qa_min_score) and score < assistant.settings.qa_min_score, f"score={score}")
    except Exception as exc:
        check("single-word query can't hijack Q&A", False, str(exc))

    # ------------------------------------------------------------ 3) curated Q&A + small talk (offline)
    qa_cases = [
        ("active recall ki?", ["active recall"]),
        ("math-e percentage ber korar niyom ki?", ["percent"]),
        ("discount ber korar formula ki?", ["Discount"]),
        ("OTP karo shathe share korbo?", ["share korba na"]),
        ("bhalo pore mon boshke na ki korbo?", ["25 minute"]),
        ("ajka mon ta akdom valo na, kichu valo lagtesa na", ["mon"]),
        ("ভালোবাসা কী?", ["ভালোবাসা"]),
        ("I feel so lonely today", ["right here"]),
    ]
    for text, must in qa_cases:
        reply, mode, flat = _exists(assistant, text)
        missing = [m.lower() for m in must if m.lower() not in flat.lower()]
        check(f"QA: {text}", mode == "memory_qa" and not missing, f"mode={mode} missing={missing}")

    reply, mode, flat = _exists(assistant, "kemon aso?")
    check("small talk: kemon aso?", mode == "chat" and len(flat) > 10, f"mode={mode}")
    reply, mode, flat = _exists(assistant, "hey holo")
    check("small talk: greeting", mode == "chat" and "holo" in flat.lower(), f"mode={mode}")
    reply, mode, flat = _exists(assistant, "tumi ki korte paro?")
    check("capabilities reply", mode == "skills" and "skills pdf" in flat.lower(), f"mode={mode}")
    reply, mode, flat = _exists(assistant, "tomake ke banaise?")
    check("identity reply", mode == "identity" and "arafat54010" in flat, f"mode={mode}")
    reply, mode, flat = _exists(assistant, "meaning of algorithm")
    check("dictionary (offline glossary)", "algorithm" in flat.lower() and "ডেটা" in flat or "algorithm" in flat.lower(), f"mode={mode}")
    reply, mode, flat = _exists(assistant, "10 km to mile")
    check("unit via chat", mode == "convert" and "6.21371" in flat, f"mode={mode}")
    reply, mode, flat = _exists(assistant, "20% discount on 1500")
    check("math via chat", mode == "math" and "1,200" in flat, f"mode={mode}")

    # ------------------------------------------------------------ 4) teaching + secret protection + forget
    try:
        teach_q = "selftest unique favorite color ki"
        res = assistant._teach(f"{teach_q} => blue")
        check("/teach saves Q&A", res.mode == "teach" and "blue" in res.text, res.text[:80])
        reply, mode, flat = _exists(assistant, teach_q + "?")
        check("taught Q&A is answered", mode == "memory_qa" and "blue" in flat, f"mode={mode} text={flat[:60]}")
        hits = assistant.memory.search_qa(teach_q + "?", top_k=3, min_score=assistant.settings.qa_min_score)
        removed = False
        for h in hits:
            if "blue" in str((h.get("meta") or {}).get("answer", "")):
                removed = assistant.memory.delete(str(h.get("id")))
        check("cleanup taught test note", removed)
        bad = assistant._teach("password => 12345678")
        check("secret refused by /teach", "⚠️" in bad.text)
    except Exception as exc:
        check("teaching flow", False, f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------ 5) slash commands
    reply, mode, flat = _exists(assistant, "/skills")
    check("/skills lists handbook", "Chapter 1" in flat and "Chapter 14" in flat, flat[:80])
    reply, mode, flat = _exists(assistant, "/help")
    check("/help lists tools", "ক্যালকুলেটর" in flat and "/pdf" in flat)
    reply, mode, flat = _exists(assistant, "/status")
    check("/status works", "Brain" in flat and "External AI/API" in flat)
    reply, mode, flat = _exists(assistant, "/calc average of 2, 4, 6")
    check("/calc works", mode == "math" and "4" in flat, flat[:80])

    # ------------------------------------------------------------ 6) Skills PDFs + ingestion
    sdir = Path(assistant.storage.root) / "skills_pdf"
    pdf_files = sorted(p.name for p in sdir.glob("*.pdf"))
    expected_pdfs = ["HOLO_Best_Skills_Handbook.pdf", "HOLO_Math_Formula_Cheatsheet.pdf", "HOLO_Skills_QA_Training.pdf"]
    for name in expected_pdfs:
        p = sdir / name
        check(f"PDF exists: {name}", p.exists() and p.stat().st_size > 3000, f"{p.stat().st_size if p.exists() else 0} bytes")
    try:
        from pypdf import PdfReader

        for name in expected_pdfs[:2]:
            p = sdir / name
            if p.exists():
                txt = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages[:3])
                check(f"PDF readable: {name}", "HOLO" in txt and ("Chapter" in txt or "Arithmetic" in txt or "Chapter 1" in txt))
    except Exception as exc:
        check("PDF readable with pypdf", False, f"{type(exc).__name__}: {exc}")
    index = assistant.storage.load_json("knowledge/index.json", {}) or {}
    indexed_names = {str(v.get("filename")) for v in index.values() if isinstance(v, dict)}
    check("skills PDFs ingested into knowledge", all(n in indexed_names for n in expected_pdfs), f"indexed={sorted(indexed_names)[:8]}")
    doc_hits = assistant.memory.search("active recall", kinds=["document"], top_k=3, min_score=0.05)
    check("skills PDF searchable as document", bool(doc_hits), f"hits={len(doc_hits)}")
    reply, mode, flat = _exists(assistant, "explain active recall")
    check("topic question answered from learned docs", mode in {"memory", "memory_qa"} and "recall" in flat.lower(), f"mode={mode}")

    # ------------------------------------------------------------ 7) brain + zero external AI
    try:
        st = assistant.brain.status()
        check("brain initialized", st["params"] > 100_000 and st["size_mb"] >= 0, f"params={st['params']} steps={st['steps']} loss={st['last_loss']}")
        pairs = assistant.brain.collect_training_pairs(assistant.storage)
        check("training pairs collected (seed + skills)", len(pairs) >= 120, f"pairs={len(pairs)}")
        if assistant.brain.is_ready_for_reply() and st["steps"] >= 300:
            sample = assistant.brain.generate("active recall ki?")
            check("trained brain generates usable text", assistant.brain.reply_is_usable(sample), f"sample={sample[:90]!r}")
    except Exception as exc:
        check("brain initialized", False, f"{type(exc).__name__}: {exc}")

    banned = re.compile(r"(?i)(api\.openai|openai\.com|generativelanguage\.googleapis|anthropic\.com|api\.anthropic|huggingface\.co|api-inference|replicate\.com|api\.cohere|api\.groq|api\.mistral|openai_api_key|google_api_key|anthropic_api_key)")
    pkg_dir = Path(__file__).resolve().parent
    offenders: list[str] = []
    for py in sorted(pkg_dir.glob("*.py")):
        try:
            src = py.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if banned.search(src):
            offenders.append(py.name)
    check("zero external AI / API keys in code", not offenders, f"offenders={offenders}")

    # ------------------------------------------------------------ report
    passed = sum(1 for ok, _, _ in results if ok)
    total = len(results)
    lines = [f"## 🧪 HOLO Self-Test: **{passed}/{total} passed**", ""]
    for ok, name, detail in results:
        if ok:
            lines.append(f"- ✅ {name}")
        else:
            lines.append(f"- ❌ {name} — {detail}")
    if passed == total:
        lines.append("")
        lines.append("🎉 **সব টেস্ট পাস! সব টুল, মেমোরি, PDF আর ব্রেইন ঠিক আছে।**")
    else:
        lines.append("")
        lines.append("⚠️ উপরের ❌ করা টেস্টগুলো ঠিক করতে হবে।")
    report = "\n".join(lines)
    return {
        "passed": passed,
        "total": total,
        "failed": total - passed,
        "failures": [name for ok, name, _ in results if not ok],
        "report": report,
    }
