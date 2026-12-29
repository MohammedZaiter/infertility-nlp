"""Needs and emotions voiced in audience comments (English and Arabic word lists).

Rule-based and high-coverage rather than precise: check it against hand labels before quoting rates.
"""
from __future__ import annotations

import re

import pandas as pd

from ..task1_comments.text import normalise_arabic
from .lexicons import EMOTION_CUES, cue_hits

COMMENT_NEED_CUES = {
    "emotional": ["alone", "crying", "cry", "tired of being strong", "cope", "heartbroken", "depressed", "hopeless",
                  "cried", "tears", "scared", "anxious", "hurts", "pray for me", "giving up", "give up", "so hard",
                  "broken", "ادعولي", "ادعو لي", "دعواتكم", "تدعيلي", "يا رب", "يارب", "حزين", "تعبت", "مكسور",
                  "خايف", "محبط", "بكيت", "نفسيتي", "مشتاق", "لا تذرني", "لاتذرني", "قهر", "وجع قلب"],
    "relational": ["husband", "wife", "partner", "family", "mother-in-law", "friends", "stop asking", "hubby",
                   "boyfriend", "زوجي", "زوجها", "زوجتي", "مرتي", "جوزي", "اهلي", "حماتي", "كلام الناس", "طلاق"],
    "behavioural": ["what should i eat", "should i stop", "exercise", "working out", "diet", "what should i do",
                    "two week wait", "lose weight", "losing weight", "supplement", "supplements", "vitamin",
                    "vitamins", "caffeine", "شو اعمل", "ايش اسوي", "شنو اسوي", "وش اسوي", "ماذا افعل", "اعمل ايه",
                    "رجيم", "دايت", "حميه", "رياضه", "فيتامين", "وزني", "القهوه"],
    "cognitive": ["what does", "what is the difference", "what is", "mean?", "how does", "difference between",
                  "is it normal", "how long", "how many", "what are", "is it possible", "why do", "why does", "can you get",
                  "does this", "ما هو", "ما هي", "شنو", "كم نسبه", "كم يوم", "كم حبه", "طبيعي", "ما سبب", "شو سبب",
                  "ايش سبب", "يعني ايه", "ما الفرق", "شو الفرق", "كيفيه", "هل يمكن", "هل ممكن", "ممكن يصير"],
}
ARABIC_YES_NO_QUESTION = re.compile(r"(?<!\w)(?:و|ف)?هل(?!\w)")


def comment_needs(comments: pd.DataFrame) -> pd.DataFrame:
    """One row per comment: ``cneed_*`` (ESHRE needs) and ``cemo_*`` (grief, hope, anxiety, coping)."""
    out = comments[["post_id", "comment_id"]].copy()
    texts = comments["text"].fillna("").astype(str)
    lowered = texts.map(lambda t: normalise_arabic(t.lower()))
    for need, cues in COMMENT_NEED_CUES.items():
        out[f"cneed_{need}"] = texts.map(lambda t: int(cue_hits(t, cues) > 0))
    out["cneed_cognitive"] |= lowered.map(lambda t: int(bool(ARABIC_YES_NO_QUESTION.search(t))))
    for emotion, cues in EMOTION_CUES.items():
        out[f"cemo_{emotion}"] = texts.map(lambda t: int(cue_hits(t, cues) > 0))
    return out
