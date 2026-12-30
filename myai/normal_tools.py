"""Best non-AI normal tools: time/date, unit converter, todo list, dictionary."""

from __future__ import annotations

import re
import uuid

from .storage import Storage, local_now

_TIME_RE = re.compile(
    r"(?i)(?:\b(?:what\s+time|current\s+time|time\s+now|today'?s\s+date|what\s+date|what\s+day)\b|"
    r"কয়টা\s*বাজে|কয়টা\s*বাজে|এখন\s*সময়|এখন\s*সময়|আজ\s*কী\s*বার|আজ\s*কি\s*বার|আজকের\s*তারিখ|"
    r"koyta\s*baje|ajker\s*tarikh|ki\s*bar|somoy\s*koto)"
)
_UNIT_RE = re.compile(
    r"(?i)(?:convert\s+)?([0-9০-৯]+(?:\.[0-9০-৯]+)?)\s*"
    r"(km|kilometer|kilometers|m|meter|meters|cm|mm|mile|miles|ft|feet|foot|inch|inches|"
    r"kg|kilogram|g|gram|grams|lb|lbs|pound|pounds|gb|mb|kb|tb|c|celsius|f|fahrenheit|k|kelvin)\s+"
    r"(?:to|in|into|এ|তে|=|->)\s*"
    r"(km|kilometer|kilometers|m|meter|meters|cm|mm|mile|miles|ft|feet|foot|inch|inches|"
    r"kg|kilogram|g|gram|grams|lb|lbs|pound|pounds|gb|mb|kb|tb|c|celsius|f|fahrenheit|k|kelvin)\b"
)
_DICT_RE = re.compile(
    r"(?i)^(?:meaning\s+of|define|definition\s+of|dict|dictionary|mane\s+ki|অর্থ\s*কী)\s+([A-Za-z\-']+)\??$"
    r"|^([A-Za-z\-']+)\s+(?:এর\s*মানে\s*কী|মানে\s*কী|mane\s*ki|er\s*mane\s*ki|meaning)\??$"
)
_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_UNIT_ALIAS = {
    "km": "km", "kilometer": "km", "kilometers": "km", "m": "m", "meter": "m", "meters": "m",
    "cm": "cm", "mm": "mm", "mile": "mile", "miles": "mile", "ft": "ft", "feet": "ft", "foot": "ft",
    "inch": "inch", "inches": "inch", "kg": "kg", "kilogram": "kg", "g": "g", "gram": "g", "grams": "g",
    "lb": "lb", "lbs": "lb", "pound": "lb", "pounds": "lb",
    "kb": "kb", "mb": "mb", "gb": "gb", "tb": "tb",
    "c": "c", "celsius": "c", "f": "f", "fahrenheit": "f", "k": "k", "kelvin": "k",
}
_LENGTH_M = {"mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0, "inch": 0.0254, "ft": 0.3048, "mile": 1609.344}
_MASS_KG = {"g": 0.001, "kg": 1.0, "lb": 0.45359237}
_DATA_MB = {"kb": 1.0 / 1024.0, "mb": 1.0, "gb": 1024.0, "tb": 1024.0 * 1024.0}


def try_time_date(text: str, tz_offset: int = 6) -> str | None:
    if not _TIME_RE.search(text or ""):
        return None
    now = local_now(tz_offset)
    day_en = now.strftime("%A")
    day_map = {
        "Saturday": "শনিবার", "Sunday": "রবিবার", "Monday": "সোমবার",
        "Tuesday": "মঙ্গলবার", "Wednesday": "বুধবার", "Thursday": "বৃহস্পতিবার", "Friday": "শুক্রবার",
    }
    if re.search(r"[\u0980-\u09FF]", text):
        return f"এখন সময় **{now.strftime('%I:%M %p')}** — আজ **{day_map.get(day_en, day_en)}**, তারিখ **{now.strftime('%Y-%m-%d')}** ⏰"
    return f"Ekhon somoy **{now.strftime('%I:%M %p')}** — **{day_en}, {now.strftime('%Y-%m-%d')}** (UTC+{tz_offset}) ⏰"


def try_unit_convert(text: str) -> str | None:
    m = _UNIT_RE.search(text or "")
    if not m:
        return None
    val = float(m.group(1).translate(_DIGITS))
    u1, u2 = _UNIT_ALIAS.get(m.group(2).lower()), _UNIT_ALIAS.get(m.group(3).lower())
    if not u1 or not u2:
        return None
    out: float | None = None
    if u1 in _LENGTH_M and u2 in _LENGTH_M:
        out = val * _LENGTH_M[u1] / _LENGTH_M[u2]
    elif u1 in _MASS_KG and u2 in _MASS_KG:
        out = val * _MASS_KG[u1] / _MASS_KG[u2]
    elif u1 in _DATA_MB and u2 in _DATA_MB:
        out = val * _DATA_MB[u1] / _DATA_MB[u2]
    elif {u1, u2}.issubset({"c", "f", "k"}):
        c = val if u1 == "c" else ((val - 32.0) * 5.0 / 9.0 if u1 == "f" else val - 273.15)
        out = c if u2 == "c" else (c * 9.0 / 5.0 + 32.0 if u2 == "f" else c + 273.15)
    return f"{val:g} {u1} = **{out:.6g} {u2}**" if out is not None else None


def extract_dict_word(text: str) -> str | None:
    m = _DICT_RE.match((text or "").strip())
    if not m:
        return None
    return (m.group(1) or m.group(2) or "").strip()


def manage_todo(storage: Storage, action: str, payload: str = "") -> str:
    rows = storage.read_jsonl("memory/todos.jsonl")
    action = action.lower().strip()
    if action == "add":
        item = (payload or "").strip()
        if not item:
            return "Likho: `/todo tomar kajta` 📝"
        row = {"id": uuid.uuid4().hex[:6], "text": item, "done": False}
        storage.append_jsonl("memory", row, filename="todos.jsonl")
        return f"Done! Task list-e likhe rakhlam: **{item}** (`{row['id']}`) ✅"
    if action == "done":
        tid = (payload or "").strip().split()[0] if payload.strip() else ""
        changed = False
        for r in rows:
            if r.get("id") == tid:
                r["done"] = True
                changed = True
        if not changed:
            return f"`{tid}` ID-r kono task paini."
        storage.write_jsonl("memory/todos.jsonl", rows)
        return f"Awesome! `{tid}` task done mark kore dilam! 🎉"
    if action == "clear":
        storage.write_jsonl("memory/todos.jsonl", [r for r in rows if not r.get("done")])
        return "Shob done task clean kore diyechi! ✨"
    if not rows:
        return "Tomar task list ekhon khali! Notun add korte likho `/todo kajta` 📝"
    lines = ["**Tomar Task List (Cloud-e save kora):**"]
    for r in rows:
        lines.append(f"{'✅' if r.get('done') else '⬜'} `{r.get('id')}` — {r.get('text')}")
    return "\n".join(lines)
