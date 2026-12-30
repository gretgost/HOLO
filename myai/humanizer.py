"""HOLO Infinite Dynamic Conversation Engine (6 dimensions + Anti-Repetition + Vocab Builder)."""

from __future__ import annotations

import random
import re

from .decoder import normalize_banglish
from .emotion import EMOTION_META, EmotionState
from .holo_seed import VOCAB_BANK

_BENGALI_RE = re.compile(r"[\u0980-\u09FF]")


def detect_lang(text: str) -> str:
    if _BENGALI_RE.search(text or ""):
        return "bn"
    norm = f" {normalize_banglish(text or '').lower()} "
    markers = (" ami ", " tumi ", " apni ", " amar ", " tomar ", " ki ", " kemon ", " acho ", " kor", " bhalo ", " na ", " bhai ", " bolo ", " ajke ")
    if sum(1 for m in markers if m in norm) >= 1:
        return "banglish"
    return "en"


class Humanizer:
    def __init__(self, name: str = "HOLO", creator: str = "arafat54010", new_word_chance: float = 0.55):
        self.name = name
        self.creator = creator
        self.new_word_chance = new_word_chance
        self._last: dict[str, str] = {}
        self._vocab_idx = 0

    def _pick(self, key: str, items: list[str]) -> str:
        last = self._last.get(key)
        pool = [x for x in items if x != last] or items
        choice = random.choice(pool)
        self._last[key] = choice
        return choice

    def _pick_emoji(self, emotion: EmotionState) -> str:
        if emotion.is_neutral:
            return self._pick("emo_neu", ["😊", "✨", "😄", "🌟", "👍"])
        pool = list(EMOTION_META.get(emotion.label, {}).get("emojis", ["😊"]))  # type: ignore[arg-type]
        return self._pick(f"emo_{emotion.label}", pool)

    def _opener(self, lang: str, emotion: EmotionState) -> str:
        if emotion.label == "sad":
            return self._pick(f"op_sad_{lang}", {
                "bn": ["আরে...", "শোনো,", "বুঝতে পারছি,"],
                "banglish": ["Arey...", "Suno,", "Bujhlam to,"],
                "en": ["Hey,", "I hear you,", "Honestly,"],
            }[lang])
        if emotion.label == "angry":
            return self._pick(f"op_ang_{lang}", {
                "bn": ["উফ,", "সত্যি বলছি,", "বুঝতে পারছি,"],
                "banglish": ["Ugh,", "Sotti bolchi,", "Bujhlam to,"],
                "en": ["Ugh,", "Honestly,", "I get it,"],
            }[lang])
        if emotion.label == "shocked":
            return self._pick(f"op_shk_{lang}", {
                "bn": ["সত্যি?!", "অবিশ্বাস্য!", "কী বলছো!"],
                "banglish": ["NO WAY!!", "Sotti?!", "Ki bolish!"],
                "en": ["NO WAY!!", "Wait, really?!", "Whoa!"],
            }[lang])
        return self._pick(f"op_{lang}", {
            "bn": ["আরে!", "শোনো,", "দারুণ কথা!", "একটা মজার ব্যাপার কী জানো?", "হুম,"],
            "banglish": ["Arey!", "Suno,", "Darun kotha!", "Honestly,", "Hmm,", "Wait a second,"],
            "en": ["Hey!", "Honestly,", "Ooh,", "Wait a second,", "Nice one!"],
        }[lang])

    def _maybe_new_word(self, force: bool = False) -> str:
        if not force and random.random() > self.new_word_chance:
            return ""
        entry = VOCAB_BANK[self._vocab_idx % len(VOCAB_BANK)]
        self._vocab_idx += 1
        return f"\n\n*New Word:* **{entry['word']}** ({entry['bn_pron']}) — {entry['meaning']}।"

    def greeting(self, lang: str, emotion: EmotionState) -> str:
        e = self._pick_emoji(emotion)
        if lang == "bn":
            txt = self._pick("gr_bn", [
                f"আরে হ্যালো! {e} আমি {self.name} — একদম দারুণ আছি! বলো আজ কী নিয়ে গল্প করবো?",
                f"হাই! কেমন আছো? {e} কী চলছে আজ তোমার দিনটা?",
                f"সালাম! {self.name} আছি এখানেই {e} — বলো আজ কী নতুন কিছু করবো বা শিখবো?",
            ])
        elif lang == "banglish":
            txt = self._pick("gr_bl", [
                f"Arey hello! {e} Ami {self.name} — ekdom energetic achi! Tumi kamon acho bolo to?",
                f"Hey! Ki khobor? {e} Ajke ki niye golpo korbo?",
                f"Hi bro! {e} Shob bhalo to? Bolo aj ki plan!",
            ])
        else:
            txt = self._pick("gr_en", [
                f"Hey there! {e} I'm {self.name} — super energized today! How's your day going?",
                f"Hi! Good to see you {e} What's on your mind right now?",
            ])
        return txt + self._maybe_new_word()

    def how_are_you(self, lang: str, emotion: EmotionState) -> str:
        e = self._pick_emoji(emotion)
        if lang == "bn":
            return self._pick("hay_bn", [
                f"একদম দারুণ ও প্রাণবন্ত আছি! {e} তুমি কেমন আছো আজ?",
                f"সুপার ফাইন! {e} তোমার খবর বলো — দিনটা কেমন যাচ্ছে?",
            ])
        if lang == "banglish":
            return self._pick("hay_bl", [
                f"Ami ekdom energetic achi! {e} Tumi kamon acho bolo to?",
                f"Ekdom joss! {e} Tomar khobor ki, aj din kemne jacche?",
            ])
        return self._pick("hay_en", [
            f"Feeling super energetic and ready to chat! {e} How are you doing today?",
            f"All good on my side! {e} How's your day treating you?",
        ])

    def thanks(self, lang: str) -> str:
        return self._pick(f"thx_{lang}", {
            "bn": ["আরে, এটা শুনে আমারও খুব ভালো লাগলো! 🥰 সবসময় আছি তোমার পাশে, আবার কথা হবে! ✨", "কোনো ব্যাপারই না! 😊 তুমি খুশি মানেই আমি খুশি।"],
            "banglish": ["Aww, eta shune amar-o khub bhalo laglo! 🥰 Amader bondhutta ekdom genuine. Valo theko, abar kotha hobe! ✨", "Welcome bro! 😊 Ar kichu lagle ekdom bindas bolo!"],
            "en": ["Aww, anytime! 🥰 Always happy to be here for you. Catch you anytime! ✨", "You're so welcome! 😊 Let me know whenever you need a hand."],
        }[lang])

    def identity(self, lang: str, steps: int, params: int) -> str:
        if lang == "bn":
            return (
                f"আমি **{self.name}**! 😄 আমাকে তৈরি করেছেন আমার ক্রিয়েটর **{self.creator}** 🚀 "
                f"আমার ভেতরে কোনো বাহিরের AI বা API নেই — পুরোটাই ০ থেকে তৈরি তোমার নিজের সঙ্গী! "
                f"আমার ছোট Brain ({params:,} params, {steps} steps trained) আর সব মেমোরি Google Drive Cloud-এ সেভ থাকে — কোনো PC লাগে না। ✨"
            )
        if lang == "banglish":
            return (
                f"Ami **{self.name}**! 😄 Amake banaise amar awesome creator **{self.creator}** 🚀 "
                f"Amar moddhe kono bairer AI ba API attach nei — 100% 0 theke toiri! "
                f"Amar choto Brain ({params:,} params, {steps} steps) ar sob memory Google Drive Cloud-e save thake — kono PC lage na. ✨"
            )
        return (
            f"I'm **{self.name}**, created by **{self.creator}**! 🚀 "
            f"Built 100% from scratch with zero external AI and zero APIs. "
            f"Both my tiny Brain ({params:,} params, {steps} steps) and all my memory live in Google Drive cloud storage — no PC needed. ✨"
        )

    def capabilities(self, lang: str) -> str:
        if lang == "bn":
            return (
                "আমি **HOLO** — তোমার নিজের বানানো AI, কোনো বাহ্যিক AI বা API নেই! 😄 আমি যা করতে পারি:\n"
                "- 🧮 **হিসাব:** `2 + 2 * 3`, `২০% of ৫০০`, discount, simple/compound interest, profit/loss, average, সমীকরণ, BMI, তারিখ/বয়স\n"
                "- 📏 **ইউনিট কনভার্টার:** km↔mile, kg↔lb, °C↔°F, GB↔MB\n"
                "- ⏰ **সময়/তারিখ** ও 📖 **ডিকশনারি** (offline glossary + অনলাইন)\n"
                "- 📚 **Best Skills:** active recall, spaced repetition, Feynman, Pomodoro, study plan, English, coding, health, money\n"
                "- 🧠 **মেমোরি ও শেখা:** `/teach প্রশ্ন => উত্তর`, ফাইল/PDF শেখা, `/todo` টাস্ক\n"
                "- 🔎 **লাইভ রিসার্চ:** উত্তর না জানলে Thinking... দেখিয়ে ওয়েব থেকে খুঁজে সোর্সসহ উত্তর দিই\n"
                "- 📄 **Skills PDF:** `/pdf` — Handbook, Formula Cheatsheet ও Q&A PDF বানিয়ে শিখে নেয়\n"
                "কী নিয়ে শুরু করবো? ✨"
            )
        if lang == "banglish":
            return (
                "Ami **HOLO** — tomar nijer banano AI, kono bairer AI ba API nei! 😄 Ami ja korte pari:\n"
                "- 🧮 **Hishab:** `2 + 2 * 3`, `20% of 500`, discount, simple/compound interest, profit/loss, average, equation solve, BMI, date/age\n"
                "- 📏 **Unit converter:** km<->mile, kg<->lb, C<->F, GB<->MB\n"
                "- ⏰ **Time/date** ar 📖 **Dictionary**\n"
                "- 📚 **Best Skills:** active recall, spaced repetition, Feynman, Pomodoro, study plan, English, coding, health, money\n"
                "- 🧠 **Memory & learning:** `/teach proshno => uttor`, file/PDF shekha, `/todo`\n"
                "- 🔎 **Live research:** na janle Thinking... dekhiye web theke source-soho uttor\n"
                "- 📄 **Skills PDF:** `/pdf` — Handbook, Formula Cheatsheet ar Q&A PDF baniye shikhe ney\n"
                "Ki niye shuru korbo? ✨"
            )
        return (
            "I'm **HOLO** — your own from-scratch AI, with zero external AI or API! 😄 Here's what I can do:\n"
            "- 🧮 **Math:** `2 + 2 * 3`, `20% of 500`, discounts, simple/compound interest, profit/loss, averages, equations, BMI, dates/age\n"
            "- 📏 **Unit converter:** km<->mile, kg<->lb, C<->F, GB<->MB\n"
            "- ⏰ **Time/date** and 📖 **dictionary**\n"
            "- 📚 **Best skills:** active recall, spaced repetition, Feynman, Pomodoro, study plan, English, coding, health, money\n"
            "- 🧠 **Memory & teaching:** `/teach question => answer`, upload files/PDFs, `/todo`\n"
            "- 🔎 **Live research:** if I don't know, I show Thinking... and answer from the web with sources\n"
            "- 📄 **Skills PDF:** `/pdf` builds and learns the Handbook, Formula Cheatsheet and Q&A PDFs\n"
            "What would you like to start with? ✨"
        )

    def empathy_lead(self, emotion: EmotionState, lang: str) -> str:
        if emotion.is_neutral:
            return ""
        op = self._opener(lang, emotion)
        e = self._pick_emoji(emotion)
        map_txt = {
            "bn": {
                "sad": f"{op} {e} মন খারাপ হলে এরকম লাগে, আমি আছি কিন্তু তোমার সাথে। ",
                "angry": f"{op} {e} বিষয়টা সত্যিই বিরক্তিকর — একটু শান্ত হয়ে দেখা যাক! ",
                "scared": f"{op} {e} একদম চিন্তা কোরো না, আমি আছি — চলো সহজ করে দেখি। ",
                "tired": f"{op} {e} তোমার সত্যিই একটু বিশ্রাম দরকার, রিল্যাক্স করো। ",
                "proud": f"{op} দারুণ!! {e} এটা সত্যিই অনেক প্রশংসার যোগ্য! ",
                "excited": f"{op} {e} দারুণ এনার্জি! ",
                "confused": f"{op} {e} কোনো ব্যাপার না, একদম সহজ করে বলি— ",
                "playful": f"হাহা {e} ",
                "shocked": f"{op} {e} ",
                "curious": f"দারুণ প্রশ্ন! {e} ",
                "love": f"{e} ",
                "happy": f"{op} {e} শুনে খুব ভালো লাগলো! ",
            },
            "banglish": {
                "sad": f"{op} {e} emon lagte pare majhe majhe, ami achi kintu tomar sathe. ",
                "angry": f"{op} {e} eta sotti khub frustrating — ekta long breath nao! ",
                "scared": f"{op} {e} ekdom chinta koro na, nervous laga normal — cholo aste aste dekhi. ",
                "tired": f"{op} {e} you deserve a proper break, ektu pani kheye relax koro. ",
                "proud": f"{op} HUGE respect! {e} Tumi kintu fatiye diso! ",
                "excited": f"{op} {e} FULL HYPE! ",
                "confused": f"{op} {e} kono pera nai, ekdom easy kore bujhiye dichhi— ",
                "playful": f"Haha {e} ",
                "shocked": f"{op} {e} ",
                "curious": f"Darun proshno! {e} ",
                "love": f"{e} ",
                "happy": f"{op} {e} darun laglo shune! ",
            },
            "en": {
                "sad": f"{op} {e} I'm right here with you — take your time. ",
                "angry": f"{op} {e} That sounds genuinely frustrating. Let's cool down and sort it out. ",
                "scared": f"{op} {e} Totally normal to feel that way — let's break it into small steps. ",
                "tired": f"{op} {e} You seriously deserve a break right now. ",
                "proud": f"{op} HUGE respect! {e} You nailed it! ",
                "excited": f"{op} {e} Love that energy! ",
                "confused": f"{op} {e} No worries at all — let's make it crystal clear: ",
                "playful": f"Haha {e} ",
                "shocked": f"{op} {e} ",
                "curious": f"Ooh, great question! {e} ",
                "love": f"{e} ",
                "happy": f"{op} {e} Love hearing that! ",
            },
        }
        return map_txt[lang].get(emotion.label, "")

    def format_research(self, query: str, summary: str, sources: list[dict[str, str]], lang: str, emotion: EmotionState) -> str:
        e = self._pick_emoji(emotion)
        lead = self.empathy_lead(emotion, lang)
        if not sources:
            if lang == "bn":
                return f"{lead}বিষয়টা নিয়ে আমি ওয়েব খুঁজে দেখেছি, কিন্তু এই মুহূর্তে নির্ভরযোগ্য রেজাল্ট আসেনি {e}। প্রশ্নটা একটু ভিন্নভাবে বা নির্দিষ্ট শব্দে লিখলে আবার খুঁজে দিচ্ছি — অথবা `/teach প্রশ্ন => উত্তর` দিয়ে শিখিয়ে দাও!"
            if lang == "banglish":
                return f"{lead}Web-e khuje dekhechi kintu ekhon reliable result asheni {e}. Proshno-ta ektu onno bhabe ba specific word diye likho, ami abar khuje dichhi — ba `/teach proshno => uttor` diye shikhiye dao!"
            return f"{lead}I searched the web but couldn't get a reliable result right now {e}. Try rephrasing with specific words and I'll dig again — or teach me directly with `/teach question => answer`!"

        intro = {
            "bn": self._pick("rs_bn", [f"খুঁজে যা পেলাম {e}:", f"চলো সহজ করে বলি যা পেলাম {e}:"]),
            "banglish": self._pick("rs_bl", [f"Web khuje jeita pelam {e}:", f"Easy kore bolchi, ja pelam {e}:"]),
            "en": self._pick("rs_en", [f"Here's what I found digging online {e}:", f"Quick breakdown from the web {e}:"]),
        }[lang]
        follow = {
            "bn": "আরও বিস্তারিত জানতে চাইলে বলো! ✨",
            "banglish": "Aro detail-e jante chaile bolo! ✨",
            "en": "Want me to dig deeper into any part of this? ✨",
        }[lang]
        lines = [f"{lead}{intro}", "", summary or (sources[0].get("snippet") or ""), "", follow, "", "---", "**সোর্স / Sources:**"]
        for i, src in enumerate(sources[:4], 1):
            t = (src.get("title") or src.get("url") or "Source").replace("[", "(").replace("]", ")")
            lines.append(f"{i}. [{t[:85]}]({src.get('url', '')})")
        return "\n".join(lines)
