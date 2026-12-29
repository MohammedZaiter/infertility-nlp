"""Per-comment sentiment: transformer models (main), a domain lexicon (offline fallback) and VADER (weak baseline).

Every comment is rated on its own (never the thread). Output labels: positive / neutral / negative / unclear.
"""
from __future__ import annotations

import logging
import re

import pandas as pd

from .text import detect_language, emoji_score, is_unclear, normalise_arabic, preprocess_for_model

log = logging.getLogger(__name__)
LABELS = ["positive", "neutral", "negative", "unclear"]

POS_EN = {"love", "hope", "hopeful", "thank", "thanks", "helpful", "congrats", "congratulations", "praying", "strong",
          "beautiful", "amazing", "blessed", "great", "support", "brave", "happy", "clearly", "inspiring", "dust"}
NEG_EN = {"misinformation", "false", "lie", "lies", "scam", "disgusting", "fake", "wrong", "untrue", "profit",
          "ad", "stop", "worst", "hate", "angry", "sad", "alone", "crying", "tired", "terrible", "useless"}
NEGATORS = {"not", "no", "never", "don't", "doesn't", "isn't", "wasn't", "can't"}
POS_AR = {"يرزقك", "مبروك", "شكرا", "مفيده", "يعوضك", "خير", "الله", "رب", "حبيبتي", "ربنا"}
NEG_AR = {"غير", "صحيح", "كذب", "حسبي", "تجاره", "اعلان", "نصب", "حرام"}
# Sarcasm aimed at the creator is negative (spec). Cheap high-precision cues:
SARCASM_RE = re.compile(r"(\bthanks? for the (totally|super|very)?\s*\w+ advice\b|\bgreat,? another\b|\bwow\b.*🙄)", re.I)


def lexicon_sentiment(text: str, unclear_min_chars: int = 2) -> tuple[str, float]:
    if is_unclear(text, unclear_min_chars):
        return "unclear", 0.0
    if SARCASM_RE.search(text or "") or "🙄" in (text or ""):
        return "negative", -1.0
    lang = detect_language(text)
    tokens = re.findall(r"[\w']+", normalise_arabic(text.lower()) if lang == "ar" else text.lower())
    score = float(emoji_score(text))
    pos, neg = (POS_AR, NEG_AR) if lang == "ar" else (POS_EN, NEG_EN)
    for i, tok in enumerate(tokens):
        flip = -1 if i > 0 and tokens[i - 1] in NEGATORS else 1
        if tok in pos:
            score += 1 * flip
        elif tok in neg:
            score -= 1 * flip
    if score > 0.5:
        return "positive", score
    if score < -0.5:
        return "negative", score
    return "neutral", score


def vader_sentiment(texts: list[str]) -> list[tuple[str, float]]:
    """VADER — lexicon baseline kept only for comparison (English-only, emoji-poor)."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    sia = SentimentIntensityAnalyzer()
    out = []
    for t in texts:
        c = sia.polarity_scores(t or "")["compound"]
        out.append(("positive", c) if c >= 0.05 else ("negative", c) if c <= -0.05 else ("neutral", c))
    return out


class TransformerSentiment:
    """twitter-roberta-base-sentiment-latest for English, CAMeLBERT-DA sentiment for Arabic."""

    def __init__(self, en_model: str, ar_model: str | None, device: int | None = None, batch_size: int = 32):
        from transformers import pipeline

        dev = device if device is not None else (0 if _cuda() else -1)
        self.batch_size = batch_size
        self.en = pipeline("text-classification", model=en_model, tokenizer=en_model, device=dev, truncation=True)
        self.ar = None
        if ar_model:
            try:
                self.ar = pipeline("text-classification", model=ar_model, tokenizer=ar_model, device=dev, truncation=True)
            except Exception as exc:  # Arabic model optional — fall back to the lexicon for Arabic
                log.warning("Arabic sentiment model unavailable (%s); Arabic comments use the lexicon", exc)

    def predict(self, texts: list[str], langs: list[str]) -> list[tuple[str, float]]:
        results: list[tuple[str, float] | None] = [None] * len(texts)
        for lang, model in (("en", self.en), ("ar", self.ar)):
            idx = [i for i, l in enumerate(langs) if (l == lang or (lang == "en" and l == "und"))]
            if not idx:
                continue
            if model is None:
                for i in idx:
                    results[i] = lexicon_sentiment(texts[i])
                continue
            preds = model([preprocess_for_model(texts[i]) for i in idx], batch_size=self.batch_size)
            for i, p in zip(idx, preds):
                results[i] = (_map_label(p["label"]), float(p["score"]))
        return [r if r is not None else ("neutral", 0.0) for r in results]


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def _map_label(label: str) -> str:
    l = label.lower()
    if l.startswith("pos") or l == "label_2":
        return "positive"
    if l.startswith("neg") or l == "label_0":
        return "negative"
    return "neutral"


def classify_comments(comments: pd.DataFrame, backend: str = "auto", en_model: str = "", ar_model: str = "",
                      unclear_min_chars: int = 2) -> pd.DataFrame:
    """Return a copy of ``comments`` with language, sentiment, sentiment_score and backend columns."""
    out = comments.copy()
    texts = out["text"].fillna("").astype(str).tolist()
    langs = [detect_language(t) for t in texts]
    out["language"] = langs
    unclear = [is_unclear(t, unclear_min_chars) for t in texts]

    chosen = backend
    preds: list[tuple[str, float]]
    if backend in ("auto", "transformer"):
        try:
            model = TransformerSentiment(en_model, ar_model)
            preds = model.predict(texts, langs)
            chosen = "transformer"
        except Exception as exc:
            if backend == "transformer":
                raise
            log.warning("Transformer sentiment unavailable (%s); using the domain lexicon", exc)
            chosen = "lexicon"
    if chosen == "lexicon":
        preds = [lexicon_sentiment(t, unclear_min_chars) for t in texts]
    elif chosen == "vader":
        preds = vader_sentiment(texts)

    labels, scores = [], []
    for (label, s), t, u in zip(preds, texts, unclear):
        if u:
            label = "unclear"
        elif label == "positive" and (SARCASM_RE.search(t) or "🙄" in t):
            label = "negative"  # transformer models miss creator-directed sarcasm
        labels.append(label)
        scores.append(s)
    out["sentiment"], out["sentiment_score"], out["backend"] = labels, scores, chosen
    return out
