"""12-Emotion & Emoji Discovery Matrix (from HOLO PDF Training Manual)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .decoder import normalize_banglish

# Exact 12 emotions from HOLO Training Guide page 2-3
EMOTION_META: dict[str, dict[str, object]] = {
    "happy": {
        "emojis": ["😄", "😊", "🎉", "✨"],
        "clues": ("khushi", "awesome", "valo lagche", "bhalo lagche", "yay", "haha", "খুশি", "আনন্দ", "ভালো লাগছে", "দারুণ", "happy", "glad", "great"),
    },
    "sad": {
        "emojis": ["😔", "😢", "💔", "🫂"],
        "clues": ("mon kharap", "kosto", "sad", "ekla", "bhalo na", "valo na", "dukkho", "hotash", "মন খারাপ", "কষ্ট", "দুঃখ", "একা", "ভালো লাগছে না", "depressed", "upset", "hurt", "lonely", "cry"),
    },
    "angry": {
        "emojis": ["😠", "😤", "😡"],
        "clues": ("rag", "rag uthche", "birakto", "hate", "matha gorom", "রাগ", "বিরক্ত", "ক্ষুব্ধ", "মেজাজ গরম", "angry", "mad", "furious", "annoyed", "frustrated", "irritated"),
    },
    "excited": {
        "emojis": ["🔥", "🤩", "🚀", "⚡"],
        "clues": ("darun", "omg", "joss", "astounding", "excited", "hyped", "awesome!", "দারুণ!", "জোস", "অসাধারণ", "উত্তেজিত"),
    },
    "scared": {
        "emojis": ["😨", "😰", "😬", "🫂"],
        "clues": ("bhoy", "bhoy lagche", "voy", "tension", "nervous", "ki hobe", "chinta", "ভয়", "ভয়", "টেনশন", "চিন্তা", "ভীত", "scared", "afraid", "worried", "anxious", "panic"),
    },
    "confused": {
        "emojis": ["🤔", "😵‍💫", "❓"],
        "clues": ("bujhtesi na", "bujhchi na", "kemne", "confused", "kivabe", "bujhlam na", "বুঝতে পারছি না", "বুঝলাম না", "কেমনে", "কীভাবে", "কিভাবে", "confusing", "unclear"),
    },
    "tired": {
        "emojis": ["😴", "🥱", "😪"],
        "clues": ("klanto", "ghum", "tired", "r parchi na", "ar parchi na", "exhausted", "ক্লান্ত", "ঘুম", "পারছি না", "sleepy"),
    },
    "proud": {
        "emojis": ["😎", "🏆", "💪", "👏"],
        "clues": ("ami parsi", "done!", "success", "ami korlam", "finished", "passed", "আমি পেরেছি", "সফল", "করে ফেলেছি", "proud"),
    },
    "playful": {
        "emojis": ["😂", "🤣", "😜", "😏"],
        "clues": ("hehe", "lol", "mojar", "troll", "joke", "lmao", "মজার", "জোক", "হাসি", "funny", "haha"),
    },
    "curious": {
        "emojis": ["🧐", "😮", "🌟"],
        "clues": ("jante chai", "keno hoy", "interesting", "bolo to", "secret", "জানতে চাই", "কেন হয়", "কৌতূহল", "curious", "wonder"),
    },
    "love": {
        "emojis": ["❤️", "🥰", "💖", "🙏"],
        "clues": ("bhalobashi", "valobashi", "miss kori", "thanks bro", "sweet", "thank you", "thanks", "dhonnobad", "ভালোবাসি", "ধন্যবাদ", "মিস করি", "love you", "grateful"),
    },
    "shocked": {
        "emojis": ["😱", "🤯", "😲"],
        "clues": ("sotti?!", "sotti", "no way", "ki bolish", "unbelievable", "omg", "সত্যি?!", "অবিশ্বাস্য", "কী বলিস", "shocked"),
    },
}


@dataclass
class EmotionState:
    label: str = "neutral"
    emoji: str = "😊"
    intensity: float = 0.0
    cues: list[str] = field(default_factory=list)

    @property
    def is_neutral(self) -> bool:
        return self.label == "neutral"


def detect_emotion(text: str) -> EmotionState:
    if not text or not text.strip():
        return EmotionState()
    norm = normalize_banglish(text).lower()
    raw_low = text.lower()
    scores: dict[str, list[str]] = {}
    for label, meta in EMOTION_META.items():
        hits: list[str] = []
        for clue in meta["clues"]:  # type: ignore[index]
            c = str(clue).lower()
            if re.fullmatch(r"[a-z ]+", c):
                if re.search(r"(?<![a-z])" + re.escape(c) + r"(?![a-z])", norm) or re.search(r"(?<![a-z])" + re.escape(c) + r"(?![a-z])", raw_low):
                    hits.append(c)
            elif c in raw_low or c in norm:
                hits.append(c)
        if hits:
            scores[label] = hits

    if not scores:
        if "!!" in text:
            return EmotionState(label="excited", emoji="🔥", intensity=0.6, cues=["!!"])
        return EmotionState()

    priority = ("shocked", "angry", "sad", "scared", "tired", "proud", "excited", "confused", "playful", "love", "curious", "happy")
    best = max(priority, key=lambda k: (len(scores.get(k, [])), -priority.index(k)))
    emojis = list(EMOTION_META[best]["emojis"])  # type: ignore[index]
    intensity = min(1.0, 0.45 + 0.18 * len(scores[best]) + (0.1 if "!" in text else 0.0))
    return EmotionState(label=best, emoji=emojis[0], intensity=round(intensity, 2), cues=scores[best][:4])
