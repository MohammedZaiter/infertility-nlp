"""Text utilities for short, noisy, multilingual comments: language id, emoji, unclear detection."""
from __future__ import annotations

import re
import unicodedata

ARABIC_RE = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
LATIN_RE = re.compile(r"[A-Za-z]")
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿⭐❤️]")
TATWEEL = "ـ"
ARABIC_DIACRITICS = re.compile(r"[ً-ْٰ]")

# Sentiment carried by emojis (spec: "emojis carry sentiment").
EMOJI_POLARITY = {
    "❤": 1, "😍": 1, "🥰": 1, "🙏": 1, "💪": 1, "👏": 1, "✨": 1, "🤞": 1, "💕": 1, "💖": 1, "😊": 1, "🎉": 1,
    "🥹": 1, "😭": 0, "🙄": -1, "😡": -1, "🤬": -1, "👎": -1, "😒": -1, "🤡": -1, "💔": -1, "😢": -1,
}


def detect_language(text: str) -> str:
    """'ar' if Arabic script dominates letters, 'en' if Latin does, else 'und'."""
    ar, la = len(ARABIC_RE.findall(text or "")), len(LATIN_RE.findall(text or ""))
    if ar == 0 and la == 0:
        return "und"
    return "ar" if ar >= la else "en"


def normalise_arabic(text: str) -> str:
    """Light Arabic normalisation used before lexicon lookup (alef/yaa/taa-marbuta, diacritics, tatweel)."""
    text = ARABIC_DIACRITICS.sub("", text.replace(TATWEEL, ""))
    text = re.sub("[إأآا]", "ا", text)
    return text.replace("ى", "ي").replace("ة", "ه")


def emoji_score(text: str) -> int:
    return sum(v for e, v in EMOJI_POLARITY.items() if e in (text or ""))


def is_unclear(text: str, min_chars: int = 2) -> bool:
    """Genuinely unreadable comments: no letters and no emoji with known polarity, or too short."""
    stripped = (text or "").strip()
    letters = [c for c in stripped if unicodedata.category(c).startswith("L")]
    has_polar_emoji = any(e in stripped for e, v in EMOJI_POLARITY.items() if v != 0)
    if has_polar_emoji:
        return False
    return len(letters) < min_chars


def preprocess_for_model(text: str) -> str:
    """cardiffnlp convention: user mentions -> @user, links -> http."""
    out = re.sub(r"@\w+", "@user", text or "")
    return re.sub(r"http\S+|\[URL\]", "http", out)
