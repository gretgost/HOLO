"""HOLO Orchestrator: Math Skills + Tools + 12-Emotion Engine + Memory + Own Brain + Live Research.

Pipeline (accuracy first, never guess):
slash commands -> remember -> math skills -> time/date -> units -> small talk ->
dictionary -> verified Q&A memory -> document/research memory -> gated own brain ->
live web research (with sources) -> save research back for future training.
Zero external AI, zero API keys.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterator

from .brain import MyAIBrain
from .config import Settings
from .decoder import lookup_local_vocab, lookup_online_dictionary, normalize_banglish
from .emotion import detect_emotion
from .holo_seed import SEED_DIALOGUES
from .humanizer import Humanizer, detect_lang
from .math_tool import try_math_skill
from .memory import MemoryStore, contains_secret, tokenize
from .normal_tools import extract_dict_word, manage_todo, try_time_date, try_unit_convert
from .research import WebResearcher, extractive_summarize
from .skills_pdf import ensure_skills_pdfs, pdf_summary, skills_dir
from .skills_seed import HANDBOOK_CHAPTERS, SKILL_DIALOGUES
from .storage import Storage, utc_now

_GREET_RE = re.compile(
    r"^\s*(?:(?:hey|hi|hello|oi|ok)\s+)?(?:holo\s*)?(?:hi|hello|hey|assalamu\s*alaikum|salam|হ্যালো|হাই|সালাম|আসসালামু\s*আলাইকুম|নমস্কার)[\s!?.।]*$",
    re.IGNORECASE,
)
_GREET_HOLO_RE = re.compile(r"^\s*(?:hey|hi|hello|oi|ok)\s+holo[\s!?.।]*$", re.IGNORECASE)
_HAY_RE = re.compile(
    r"(?i)(?:\b(?:how\s+are\s+you(?:\s+doing)?|how\s+r\s+u|how(?:'s|\s+is)\s+it\s+going|what(?:'s|\s+is)\s+up|ki\s+khobor|ki\s+obostha)\b|"
    r"\b(?:(?:tumi|tomi|apni)\s+)?(?:kemon|kamon|kamn|kmn|kemne|kamne|kamna)\s+(?:acho|aso|asen|achen|acho\s+tumi|aso\s+tumi)\b|"
    r"(?:কেমন\s+(?:আছ(?:ো|েন)?|আসো)|কী\s*খবর|কি\s*খবর|কী\s*অবস্থা|কি\s*অবস্থা))"
)
_THANKS_RE = re.compile(
    r"(?i)^\s*(?:(?:thanks?|thank\s+you|ধন্যবাদ|dhonnobad|shukriya|থ্যাংকস)(?:\s+(?:a\s+lot|so\s+much|holo|তোমাকে|তোকে))?|(?:holo\s+)?(?:thanks?|thank\s+you)[\s,!.]*)[\s!?.।]*$"
)
_ID_RE = re.compile(
    r"(?i)(?:\bwho\s+are\s+you\b|\bwhat\s+are\s+you\b|\bwhat(?:'s|\s+is)\s+your\s+name\b|\bwho\s+(?:made|created|built)\s+you\b|"
    r"তুমি\s+কে(?=[\s,!?।]|$)|তোমার\s+নাম|তোমাকে\s+কে\s+বানিয়েছে|তোমার\s+ক্রিয়েটর|"
    r"\btumi\s+ke\b|\btomar\s+nam\b|\bke\s+banaise\b|\bke\s+banai(?:se|che|lo)?\b|\bcreator\s+ke\b)"
)
_CAP_RE = re.compile(
    r"(?i)(?:\bwhat\s+can\s+you\s+do\b|\bwhat\s+are\s+your\s+(?:skills|tools|features)\b|\byour\s+skills\b|"
    r"\b(?:tumi|tomi|apni)\s+ki\s+(?:ki\s+)?korte\s+par(?:o|en|bo)\b|\btomar\s+(?:skills?|tools?)\b|"
    r"তুমি\s+কী\s*করতে\s*পারো|তুমি\s+কি\s*করতে\s*পারো|তোমার\s+(?:স্কিল|টুলস)|কী\s*কী\s*করতে\s*পারো)"
)
_REMEMBER_RE = re.compile(r"(?i)^\s*(?:মনে\s+রাখো|মনে\s+রেখো|remember(?:\s+this|\s+that)?|learn\s+this)\s*[:,-]?\s*(.+)$")
_QA_SPLIT_RE = re.compile(r"\s*(?:=>|->|::|\|)\s*")
_NAME_ASK_RE = re.compile(
    r"(?i)^\s*(?:(?:amar|amr)\s+nam\s+(?:ki|kii|kii?)\s*[?।!. ]*$|"
    r"what(?:'s|\s+is)\s+my\s+name\s*[?!. ]*$|who\s+am\s+i\s*[?!. ]*$|"
    r"আমার\s+নাম\s+(?:কী|কি)\s*[?।!. ]*$|আমি\s+কে\s*[?।!. ]*$)"
)
_NAME_SET_RE = re.compile(
    r"(?i)^\s*(?:(?:amar|amr)\s+nam\s*[:=]?\s*([^\n?।]{2,40}?)|"
    r"my\s+name\s+is\s+([^\n?।]{2,40}?)|আমার\s+নাম\s*[:=]?\s*([^\n?।]{2,40}?))\s*[.!।]*\s*$"
)
_FOLLOWUP_RE = re.compile(
    r"(?i)^\s*(?:eta|ita|oita|oi|seta|er|tar|eita|aaro|aro|more|explain\s+more|elaborate|details?|"
    r"why|kivabe|kibhabe|kemne|কেন|কিভাবে|কীভাবে|আরও|আরো|বুঝিয়ে\s*বলো|বিস্তারিত|উদাহরণ|example)\b"
)

HELP_TEXT = """**HOLO কমান্ড ও টুলস (Creator: arafat54010 — Zero AI / Zero API)**

- **🧮 ক্যালকুলেটর:** `2 + 2 * 3`, `20% of 500`, `sqrt(144)`, `১২ + ৫ কত?`, `average of 10, 20, 30`, `5!`
- **💰 ফিন্যান্স ও সমীকরণ:** `20% discount on 1500`, `simple interest on 5000 at 10% for 2 years`, `solve x^2 - 5x + 6 = 0`, `BMI for 70 kg and 175 cm`, `days between 2025-01-01 and 2025-12-31`
- **সময় ও তারিখ:** `এখন কয়টা বাজে?`, `today's date`
- **ইউনিট কনভার্টার:** `10 km to mile`, `5 kg to lb`, `30 c to f`, `2 gb to mb`
- **ডিকশনারি:** `meaning of resilient`, `serendipity এর মানে কী`
- **টাস্ক / Todo:** `/todo কাজটা`, `/todos`, `/done আইডি`, `/clear`
- **ওয়েব রিসার্চ:** যেকোনো প্রশ্ন লিখলেই নিজে **Thinking...** দেখিয়ে অনলাইনে খুঁজে উত্তর দেবে! অথবা `/research প্রশ্ন`
- **শেখানো:** `/teach প্রশ্ন => উত্তর` অথবা `/teach তথ্য`
- **মেমোরি:** `/memory শব্দ`, `/forget আইডি` — আর `amar nam ...` বললে তোমার নামও মনে রাখে
- **স্কিল PDF:** `/pdf` (Best Skills Handbook + Math Formula Cheatsheet + Q&A PDF বানিয়ে মেমোরিতে শেখায়), `/skills`
- **সেলফ-টেস্ট:** `/selftest` — সব টুল, মেমোরি ও PDF একসাথে পরীক্ষা করে রিপোর্ট দেয়
- **স্ট্যাটাস:** `/status`
"""


@dataclass
class AnswerResult:
    text: str
    sources: list[dict[str, str]] = field(default_factory=list)
    emotion: str = "neutral"
    mode: str = "direct"


class MyAI:
    def __init__(self, settings: Settings, storage: Storage, memory: MemoryStore, researcher: WebResearcher, brain: MyAIBrain):
        self.settings = settings
        self.storage = storage
        self.memory = memory
        self.researcher = researcher
        self.brain = brain
        self.human = Humanizer(settings.assistant_name, settings.creator_name, settings.teach_new_word_chance)
        self._train_keys: set[str] | None = None
        self._seed_pdf_memory()

    def _seed_pdf_memory(self) -> None:
        """Auto-load every built-in seed + best-skills Q&A into Cloud memory (deduplicated)."""
        rows: list[tuple[dict[str, str], str, list[str]]] = []
        for d in SEED_DIALOGUES:
            rows.append((d, "HOLO_Training_Guide_PDF", ["holo_pdf", "seed"]))
        for d in SKILL_DIALOGUES:
            rows.append((d, "HOLO_Best_Skills_Handbook", ["skills", "qa", "seed"]))
        for d, source, tags in rows:
            try:
                self.memory.add(
                    f"Q: {d['q']}\nA: {d['a']}",
                    kind="qa",
                    tags=tags,
                    source=source,
                    meta={"question": d["q"], "answer": d["a"]},
                )
            except Exception:
                continue

    # ------------------------------------------------------------------ profile & context
    @staticmethod
    def _content_text(content: Any) -> str:
        """Extract plain text from Gradio 5/6 message content (str, list of parts, ChatMessage)."""
        if content is None:
            return ""
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, (list, tuple)):
            parts: list[str] = []
            for part in content:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict):
                    val = part.get("text") or part.get("content") or ""
                    if isinstance(val, str):
                        parts.append(val)
                else:
                    val = getattr(part, "text", "")
                    if isinstance(val, str):
                        parts.append(val)
            return " ".join(p.strip() for p in parts if p and str(p).strip()).strip()
        if isinstance(content, dict):
            val = content.get("text") or content.get("content") or ""
            return MyAI._content_text(val)
        return str(content).strip()

    @staticmethod
    def _history_last_user(history: Any) -> str:
        if not history:
            return ""
        try:
            for item in reversed(list(history)):
                if isinstance(item, dict):
                    if str(item.get("role") or "") == "user":
                        text = MyAI._content_text(item.get("content"))
                        if text:
                            return text
                elif hasattr(item, "role") and hasattr(item, "content"):
                    # Gradio 6 passes ChatMessage objects to the handler.
                    if str(getattr(item, "role", "")) == "user":
                        text = MyAI._content_text(getattr(item, "content", ""))
                        if text:
                            return text
                elif isinstance(item, (list, tuple)) and len(item) >= 1:
                    first = str(item[0] or "").strip()
                    if first:
                        return first
        except Exception:
            pass
        return ""

    def _handle_profile(self, text: str, lang: str) -> AnswerResult | None:
        """Remember/recall the user's name so HOLO feels personal across sessions."""
        raw = (text or "").strip()
        if _NAME_ASK_RE.match(raw):
            note = self.memory.latest_profile("name")
            name = str((note or {}).get("meta", {}).get("profile_value") or "").strip()
            if name:
                reply = {
                    "bn": f"তোমার নাম **{name}** — আমি ঠিকই মনে রেখেছি! 😊",
                    "banglish": f"Tomar nam **{name}** — ami thik-e mone rekhechi! 😊",
                    "en": f"Your name is **{name}** — I remember it! 😊",
                }[lang]
            else:
                reply = {
                    "bn": "তোমার নাম এখনো জানি না — বলো তো, তোমাকে কী নামে ডাকবো? 😊",
                    "banglish": "Tomar nam ekhono jani na — bolo to, tomake ki name dakbo? 😊",
                    "en": "I don't know your name yet — what should I call you? 😊",
                }[lang]
            return AnswerResult(text=reply, mode="profile")

        m = _NAME_SET_RE.match(raw)
        if m:
            name = next((g for g in m.groups() if g), "").strip().strip("\"'`")
            # Ignore questions like "amar nam ki bole" or "my name is what".
            if not name or len(name) > 40 or "?" in name or re.search(
                r"(?i)\b(?:ki|kii|koto|keno|kivabe|kibhabe|what|why|how|where|when|who|bole|boley)\b|কী|কি|কেন|কীভাবে|কিভাবে|কোথায়|বলে",
                name,
            ):
                return None
            self.memory.add(
                f"User's name is {name}.",
                kind="fact",
                tags=["profile", "name", "taught"],
                source="profile",
                meta={"profile_field": "name", "profile_value": name, "question": "amar nam ki?", "answer": name},
            )
            reply = {
                "bn": f"রাখলাম, তোমার নাম **{name}** — আর কখনো ভুলব না! 😊",
                "banglish": f"Raklam, tomar nam **{name}** — ar kokhono bhulbo na! 😊",
                "en": f"Saved — your name is **{name}**, and I won't forget it! 😊",
            }[lang]
            return AnswerResult(text=reply, mode="profile")
        return None

    # ------------------------------------------------------------------ teaching
    def _teach(self, payload: str) -> AnswerResult:
        payload = (payload or "").strip()
        if not payload:
            return AnswerResult(text=HELP_TEXT)
        if contains_secret(payload):
            return AnswerResult(text="⚠️ পাসওয়ার্ড/OTP/কার্ড নম্বর আমি সেভ করি না — সেফ থাকো! 🛡️")
        parts = _QA_SPLIT_RE.split(payload, maxsplit=1)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            q, a = parts[0].strip(), parts[1].strip()
            self.memory.add(f"Q: {q}\nA: {a}", kind="qa", tags=["taught", "qa"], meta={"question": q, "answer": a})
            return AnswerResult(text=f"জোস! শিখে নিলাম: **{q}** → **{a}** 🎉 *(Brain-এ সেভ করতে Brain ট্যাবে Train চাপো!)*", mode="teach")
        self.memory.add(payload, kind="fact", tags=["taught"])
        return AnswerResult(text="Done! Cloud মেমোরিতে সেভ করে রেখেছি। ✨", mode="teach")

    # ------------------------------------------------------------------ slash commands
    def _handle_slash(self, text: str) -> tuple[AnswerResult | None, str, bool]:
        if not text.startswith("/"):
            return None, text, False
        head, _, rest = text[1:].partition(" ")
        cmd, rest = head.strip().lower(), rest.strip()
        if cmd in {"help", "commands"}:
            return AnswerResult(text=HELP_TEXT), text, False
        if cmd in {"teach", "remember", "learn"}:
            return self._teach(rest), text, False
        if cmd in {"todo", "addtodo"}:
            return AnswerResult(text=manage_todo(self.storage, "add", rest), mode="tool"), text, False
        if cmd in {"todos", "list", "tasks"}:
            return AnswerResult(text=manage_todo(self.storage, "list"), mode="tool"), text, False
        if cmd == "done":
            return AnswerResult(text=manage_todo(self.storage, "done", rest), mode="tool"), text, False
        if cmd in {"clear", "cleardone"}:
            return AnswerResult(text=manage_todo(self.storage, "clear"), mode="tool"), text, False
        if cmd in {"memory", "notes"}:
            if not rest:
                return AnswerResult(text="ব্যবহার: `/memory শব্দ`"), text, False
            found = self.memory.search(rest, top_k=6, min_score=0.01)
            if not found:
                return AnswerResult(text="মেমোরিতে এই নামে কিছু পাইনি।"), text, False
            lines = ["**মেমোরি থেকে:**"]
            for n in found:
                lines.append(f"- `{n.get('id')}` [{n.get('kind')}] {' '.join(str(n.get('text', '')).split())[:200]}")
            return AnswerResult(text="\n".join(lines), mode="memory"), text, False
        if cmd in {"forget", "delete"}:
            ok = self.memory.delete(rest.split()[0]) if rest else False
            return AnswerResult(text="মুছে দিয়েছি! ✨" if ok else "এই ID-র নোট পাইনি।"), text, False
        if cmd in {"research", "search", "wiki"}:
            if not rest:
                return AnswerResult(text="ব্যবহার: `/research তোমার প্রশ্ন`"), text, False
            return None, rest, True
        if cmd in {"calc", "math"}:
            if not rest:
                return AnswerResult(text="ব্যবহার: `/calc 20% of 500` অথবা `/calc 2 + 2 * 3`"), text, False
            m = try_math_skill(rest, tz_offset=self.settings.timezone_offset_hours)
            return AnswerResult(text=m or "এই হিসাবটা আমি পারিনি — একটু সহজ করে লিখো (যেমন `20% of 500`)।", mode="math"), text, False
        if cmd in {"skills", "skill"}:
            return AnswerResult(text=self._skills_overview(), mode="skills"), text, False
        if cmd in {"pdf", "skillspdf"}:
            res = ensure_skills_pdfs(self.storage, self.memory, ingest=True)
            head = "📚 **HOLO Best-Skills PDF তৈরি ও মেমোরিতে শেখানো হয়েছে:**\n\n"
            return AnswerResult(text=head + (pdf_summary(res) or "কিছুই তৈরি হয়নি।"), mode="skills"), text, False
        if cmd in {"selftest", "test"}:
            try:
                from .selftest import run_selftests

                res = run_selftests(self)
                return AnswerResult(text=str(res.get("report") or res), mode="test"), text, False
            except Exception as exc:
                return AnswerResult(text=f"⚠️ সেলফ-টেস্ট চালাতে সমস্যা: {type(exc).__name__}: {exc}"), text, False
        if cmd == "status":
            return AnswerResult(text=self._status_text(), mode="status"), text, False
        return AnswerResult(text=f"অজানা কমান্ড `/{cmd}`। সব কমান্ড দেখতে `/help` লিখো।"), text, False

    def _skills_overview(self) -> str:
        chapters = "\n".join(f"- {c['title']} ({c.get('bangla_title', '')})" for c in HANDBOOK_CHAPTERS)
        pdfs = sorted(p.name for p in skills_dir(self.storage).glob("*.pdf"))
        pdf_line = "\n".join(f"- `{self.storage.root / 'skills_pdf' / p}`" for p in pdfs) if pdfs else "- এখনো PDF তৈরি হয়নি — `/pdf` লিখো"
        return (
            "**HOLO-র Best Skills (সব ১০০% নিজের, কোনো বাহ্যিক AI/API নেই):**\n\n"
            "**🔧 টুলস:** ক্যালকুলেটর (BODMAS, %, √, trig/log, factorial), ফিন্যান্স (discount, interest, profit/loss), সমীকরণ সমাধান, BMI, তারিখ/বয়স, ইউনিট কনভার্টার, সময়/তারিখ, ডিকশনারি, Todo, মেমোরি, ওয়েব রিসার্চ, PDF শেখা।\n\n"
            f"**📖 Best-Skills Handbook-এর অধ্যায়গুলো:**\n{chapters}\n\n"
            f"**📄 Skills PDF:**\n{pdf_line}\n\n"
            "নতুন কিছু শেখাতে: `/teach প্রশ্ন => উত্তর`। সব কমান্ড: `/help`"
        )

    def _status_text(self) -> str:
        st = self.brain.status()
        pairs = len(self.brain.collect_training_pairs(self.storage))
        pdfs = sorted(p.name for p in skills_dir(self.storage).glob("*.pdf"))
        return (
            "**HOLO Status (Cloud)**\n"
            f"- Cloud folder: `{self.storage.root}`\n"
            f"- Memory notes: `{len(self.memory)}` | Brain training pairs: `{pairs}`\n"
            f"- Brain: `{st.get('preset', '?')}` | `{st['params']:,}` params | steps `{st['steps']}` | loss `{st['last_loss']}` | `{st['size_mb']} MB` | device `{st['device']}`\n"
            f"- Brain file (Google Drive): `{st['brain_path']}`\n"
            f"- Brain ready: `{'yes' if st['ready_to_generate'] else 'not yet'}` | External AI/API: `NONE`\n"
            f"- Skills PDF: {', '.join(f'`{p}`' for p in pdfs) if pdfs else 'not built yet'}"
        )

    # ------------------------------------------------------------------ helpers
    def _persist_chat(self, user_text: str, reply: str, emotion: str, sources: list[dict[str, str]], mode: str = "") -> None:
        if contains_secret(user_text) or contains_secret(reply):
            return
        try:
            self.storage.append_jsonl(
                "chats",
                {"created_at": utc_now(), "user": user_text[:2000], "assistant": reply[:3000], "emotion": emotion, "sources": sources, "mode": mode},
                filename="chats.jsonl",
                max_bytes=6_000_000,
                keep_lines=1500,
            )
        except Exception:
            pass

    def _lookup_dict(self, word: str, lang: str) -> str | None:
        local = lookup_local_vocab(word)
        if local:
            return f"**{local['word']}** ({local['bn_pron']}) — {local['meaning']}।\nউদাহরণ: *{local['ex']}* ✨"
        online = lookup_online_dictionary(word, timeout=self.settings.request_timeout)
        if online:
            lines = [f"**{online['word']}** {online['phonetic']}".strip()]
            lines.extend(online["meanings"])
            if online.get("example"):
                lines.append(f"Example: *{online['example']}*")
            return "\n".join(lines)
        return None

    def _save_research_training(self, question: str, summary: str) -> bool:
        """Store a researched answer as future brain-training data (deduplicated)."""
        q, a = (question or "").strip(), (summary or "").strip()
        if len(a) < 25 or contains_secret(q) or contains_secret(a):
            return False
        key = q.lower()
        for d in list(SEED_DIALOGUES) + list(SKILL_DIALOGUES):
            if str(d.get("q", "")).strip().lower() == key:
                return False
        # Keep an in-memory set of known questions so heavy use never re-reads a huge file.
        if self._train_keys is None:
            keys: set[str] = set()
            try:
                for row in self.storage.read_jsonl("datasets/train.jsonl"):
                    k = str(row.get("question") or row.get("prompt") or row.get("input") or "").strip().lower()
                    if k:
                        keys.add(k)
            except Exception:
                pass
            self._train_keys = keys
        if key in self._train_keys:
            return False
        try:
            self.storage.append_jsonl(
                "datasets",
                {"question": q, "answer": a[:900], "source": "web_research", "created_at": utc_now()},
                filename="train.jsonl",
            )
            self._train_keys.add(key)
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------ main pipeline
    def answer_stream(self, message: str, history: Any = None, force_research: bool = False) -> Iterator[AnswerResult]:
        """Yields live 'Thinking...' status first when doing background online research."""
        raw = (message or "").strip()
        if not raw:
            yield AnswerResult(text="Arey bolo, ami shunchi! 😊")
            return

        direct, cleaned, slash_research = self._handle_slash(raw)
        if direct is not None:
            yield direct
            return

        user_text = cleaned.strip()
        if not user_text:
            yield AnswerResult(text="Arey bolo, ami shunchi! 😊")
            return
        norm_text = normalize_banglish(user_text)
        force_research = bool(force_research or slash_research)
        lang = detect_lang(user_text)
        emotion = detect_emotion(user_text)
        prev_user = self._history_last_user(history)
        is_followup = bool(prev_user and len(user_text.split()) <= 5 and _FOLLOWUP_RE.search(user_text))
        context_query = f"{prev_user} {user_text}".strip() if is_followup else user_text

        # 1) "remember ..." shortcut
        rm = _REMEMBER_RE.match(user_text)
        if rm:
            remembered = rm.group(1).strip()
            prof = self._handle_profile(remembered, lang)
            yield prof if prof is not None else self._teach(remembered)
            return

        # 1b) Personal profile ("amar nam ...", "what is my name?") — persistent across cloud sessions
        prof = self._handle_profile(user_text, lang)
        if prof is not None:
            self._persist_chat(user_text, prof.text, emotion.label, [], mode="profile")
            yield AnswerResult(text=prof.text, emotion=emotion.label, mode=prof.mode)
            return

        # 2) Deterministic math skills (calculator + finance + equations + BMI + dates + stats)
        math_reply = None
        try:
            math_reply = try_math_skill(user_text, tz_offset=self.settings.timezone_offset_hours)
        except Exception:
            math_reply = None
        if math_reply:
            reply = self.human.empathy_lead(emotion, lang) + math_reply
            self._persist_chat(user_text, reply, emotion.label, [], mode="math")
            yield AnswerResult(text=reply, emotion=emotion.label, mode="math")
            return

        # 3) Time / date and unit conversion tools
        td = try_time_date(user_text, tz_offset=self.settings.timezone_offset_hours)
        if td:
            self._persist_chat(user_text, td, emotion.label, [], mode="time")
            yield AnswerResult(text=td, emotion=emotion.label, mode="time")
            return

        conv = try_unit_convert(user_text)
        if conv:
            reply = f"{conv} 📏"
            self._persist_chat(user_text, reply, emotion.label, [], mode="convert")
            yield AnswerResult(text=reply, emotion=emotion.label, mode="convert")
            return

        # 4) Instant human small talk (never sent to the tiny brain)
        if _HAY_RE.search(user_text) or _HAY_RE.search(norm_text):
            reply = self.human.how_are_you(lang, emotion)
            self._persist_chat(user_text, reply, emotion.label, [], mode="chat")
            yield AnswerResult(text=reply, emotion=emotion.label, mode="chat")
            return
        if _GREET_RE.match(user_text) or _GREET_HOLO_RE.match(user_text):
            reply = self.human.greeting(lang, emotion)
            self._persist_chat(user_text, reply, emotion.label, [], mode="chat")
            yield AnswerResult(text=reply, emotion=emotion.label, mode="chat")
            return
        if _THANKS_RE.match(user_text):
            reply = self.human.thanks(lang)
            self._persist_chat(user_text, reply, emotion.label, [], mode="chat")
            yield AnswerResult(text=reply, emotion=emotion.label, mode="chat")
            return
        if _CAP_RE.search(user_text) or _CAP_RE.search(norm_text):
            reply = self.human.capabilities(lang)
            self._persist_chat(user_text, reply, emotion.label, [], mode="skills")
            yield AnswerResult(text=reply, emotion=emotion.label, mode="skills")
            return
        if _ID_RE.search(user_text) or _ID_RE.search(norm_text):
            st = self.brain.status()
            reply = self.human.identity(lang, st["steps"], st["params"])
            self._persist_chat(user_text, reply, emotion.label, [], mode="identity")
            yield AnswerResult(text=reply, emotion=emotion.label, mode="identity")
            return

        # 5) Dictionary lookup (local glossary + free dictionaryapi.dev, never an LLM)
        dw = extract_dict_word(user_text)
        if dw:
            yield AnswerResult(text=f"Thinking... 📖 `{dw}` খুঁজে দেখছি...", emotion=emotion.label, mode="thinking")
            dres = self._lookup_dict(dw, lang)
            if dres:
                self._persist_chat(user_text, dres, emotion.label, [], mode="dictionary")
                yield AnswerResult(text=dres, emotion=emotion.label, mode="dictionary")
                return

        if not force_research:
            # 6) Verified Q&A memory (seed dialogues, skills Q&A, taught answers, research answers)
            qa_hits = self.memory.search_qa(context_query, top_k=3, min_score=self.settings.qa_min_score)
            if qa_hits:
                best = qa_hits[0]
                ans = str((best.get("meta") or {}).get("answer") or "").strip()
                if ans:
                    self._persist_chat(user_text, ans, emotion.label, [], mode="memory_qa")
                    yield AnswerResult(text=ans, emotion=emotion.label, mode="memory_qa")
                    return

            # 7) Cloud documents / facts / saved research (keyword overlap required)
            doc_hits = self.memory.search(
                context_query,
                top_k=self.settings.memory_top_k,
                kinds=["document", "fact", "research"],
                min_score=self.settings.doc_min_score,
            )
            qtoks = set(tokenize(context_query))
            for best in doc_hits:
                text_src = str(best.get("text", ""))
                if not (qtoks & set(tokenize(text_src))):
                    continue
                if best.get("score", 0.0) < self.settings.doc_min_score:
                    continue
                lead = self.human.empathy_lead(emotion, lang)
                src = str(best.get("source") or "মেমোরি")
                txt = " ".join(text_src.split())
                if best.get("kind") == "research":
                    # research notes look like "Q: ...\nA: ..."
                    parts = text_src.split("\nA: ", 1)
                    if len(parts) == 2:
                        txt = " ".join(parts[1].split())
                txt = txt[:1000]
                label = {"bn": "থেকে পেলাম", "banglish": "theke pelam", "en": "From"}[lang]
                reply = f"{lead}**{src}** {label}:\n\n{txt}"
                self._persist_chat(user_text, reply, emotion.label, [], mode="memory")
                yield AnswerResult(text=reply, emotion=emotion.label, mode="memory")
                return

            # 8) Own trained brain — only speaks when the question is close to a learned one
            if self.brain.is_ready_for_reply():
                probe = self.memory.search_qa(context_query, top_k=1, min_score=0.0)
                closeness = float(probe[0].get("score", 0.0)) if probe else 0.0
                if closeness >= self.settings.brain_confidence_min:
                    try:
                        gen = self.brain.generate(context_query)
                    except Exception:
                        gen = ""
                    if gen and self.brain.reply_is_usable(gen):
                        lead = self.human.empathy_lead(emotion, lang) if not emotion.is_neutral else ""
                        reply = (lead + gen).strip()
                        self._persist_chat(user_text, reply, emotion.label, [], mode="brain")
                        yield AnswerResult(text=reply, emotion=emotion.label, mode="brain")
                        return

        # 9) No local answer -> live web research (DuckDuckGo + Wikipedia), show Thinking... first
        if self.settings.auto_research_fallback or force_research:
            yield AnswerResult(text="Thinking... 🔎", emotion=emotion.label, mode="thinking")
            ask_query = context_query if is_followup else user_text
            search_q = normalize_banglish(ask_query) if detect_lang(ask_query) == "banglish" else ask_query
            try:
                bundle = self.researcher.research(search_q)
                sources = bundle.public_sources()
                summary = extractive_summarize(search_q, bundle, max_sentences=4)
            except Exception as exc:
                sources, summary = [], ""
                bundle = None
            reply = self.human.format_research(user_text, summary, sources, lang, emotion)
            if sources and summary and not contains_secret(user_text):
                try:
                    self.storage.append_jsonl("research", {"created_at": utc_now(), "query": ask_query, "summary": summary, "sources": sources}, filename="notes.jsonl", max_bytes=4_000_000, keep_lines=800)
                    self.memory.add(
                        f"Q: {ask_query}\nA: {summary}",
                        kind="research",
                        tags=["research"],
                        source=sources[0]["url"],
                        sources=sources,
                        meta={"query": ask_query, "question": ask_query, "answer": summary},
                    )
                    if self.settings.auto_save_research_training:
                        self._save_research_training(ask_query, summary)
                except Exception:
                    pass
            self._persist_chat(user_text, reply, emotion.label, sources, mode="research")
            yield AnswerResult(text=reply, sources=sources, emotion=emotion.label, mode="research")
            return

        msg = {
            "bn": "এই প্রশ্নের উত্তর আমার মেমোরি বা ট্রেনিং-এ নেই, আর অটো-রিসার্চ এই মুহূর্তে বন্ধ। প্রশ্নটা একটু আলাদাভাবে লিখলে বা `/teach প্রশ্ন => উত্তর` দিয়ে শেখালে আমি পারব। 🙏",
            "banglish": "Ei proshner uttor amar memory/training-e ekhono nei, ar auto-research ekhon off. `/teach proshno => uttor` diye shikhiye dao, tahole parbo! 🙏",
            "en": "I don't have a verified answer for that yet, and auto-research is currently off. Teach me with `/teach question => answer` and I'll remember it.",
        }[lang]
        yield AnswerResult(text=self.human.empathy_lead(emotion, lang) + msg, emotion=emotion.label, mode="fallback")

    def answer(self, message: str, history: Any = None, force_research: bool = False) -> AnswerResult:
        last = AnswerResult(text="")
        for chunk in self.answer_stream(message, history=history, force_research=force_research):
            last = chunk
        return last
