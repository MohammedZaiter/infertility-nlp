"""Domain lexicons — the rule baselines for Task 4 and the clinical-entity gazetteer.

ESHRE psychosocial-need domains (ESHRE guideline on routine psychosocial care in infertility):
  behavioural – lifestyle, adherence, coping actions, what to do;
  relational  – partner, family, friends, social pressure;
  emotional   – distress, grief, anxiety, hope, validation;
  cognitive   – information, understanding treatment, making sense of results.
"""
from __future__ import annotations

import re

from ..task1_comments.text import normalise_arabic

NEED_CUES = {
    "behavioural": ["eat", "food", "diet", "exercise", "sleep", "caffeine", "alcohol", "smoking", "routine", "habit",
                    "meditation", "yoga", "supplement", "workout", "what should i", "tips", "القهوة", "الرياضة", "النوم", "نظام غذائي", "حمية",
                    "رجيم", "نزول الوزن", "نصائح", "فيتامين", "مكملات"],
    "relational": ["husband", "wife", "partner", "family", "mother-in-law", "friends", "relationship", "marriage",
                   "people ask", "tell family", "couple", "حماتك", "زوجي", "العائلة", "زوجتي", "زوجك", "الزوجين",
                   "كلام الناس", "اهلي"],
    "emotional": ["alone", "heartbroken", "grieve", "grief", "cry", "crying", "valid", "hope", "anxious", "scared",
                  "terrified", "love", "worth", "strong", "hurts", "struggling", "breath", "الأمل", "وحدك", "تحزني",
                  "صعبة", "حزن", "الم الانتظار", "لا تياس", "خوف", "تعبت", "دموع", "لاتذرني", "لا تذرني", "يا رب", "يارب"],
    "cognitive": ["amh", "iui", "ivf", "icsi", "what is", "what does", "mean", "difference", "explain", "test",
                  "rates", "medically", "ovarian", "semen", "progesterone", "letrozole", "هرمون", "الحقن المجهري", "اطفال الانابيب", "التبويض",
                  "المبيض", "اسباب", "تحليل", "علاج", "الاجنه", "بطانه الرحم", "ما هو", "ما هي"],
}

EMOTION_CUES = {
    "grief": ["cried", "crying", "loss", "lost", "heartbroken", "grieve", "grief", "hurts", "negative", "failed",
              "سلبية", "تحزني", "حزين", "مكسور", "فقدت", "فشلت", "بكيت", "وجع", "تعبت"],
    "hope": ["hope", "believe", "this is our year", "positive", "finally", "keep going", "الأمل", "مبروك", "ان شاء الله", "انشالله", "بشرني", "لا تياس"],
    "anxiety": ["anxious", "anxiety", "terrified", "scared", "worried", "waiting", "two week wait", "nervous",
                "خايف", "خوف", "قلق", "متوتر"],
    "coping": ["cope", "coping", "therapy", "journaling", "one day at a time", "breathe", "breath", "meditation",
               "self-care"],
}

JOURNEY_CUES = {
    "during_treatment": ["stims", "retrieval", "transfer", "beta", "two week wait", "trigger", "injections",
                         "round two", "cycle", "egg retrieval", "الترجيع"],
    "after_treatment": ["finally have a positive", "our baby", "pregnant after", "rainbow baby", "we did it",
                        "after ivf", "positive test after"],
    "before_treatment": ["trying to conceive", "ttc", "started our journey", "first consultation", "just diagnosed",
                         "should i start", "considering ivf", "محاولة الحمل"],
}

# Clinical entity gazetteer: surface form regex -> (canonical name, type).
ENTITY_PATTERNS: list[tuple[str, str, str]] = [
    (r"\bivf\b|in[\s-]?vitro fertili[sz]ation|أطفال الأنابيب", "IVF", "TREATMENT"),
    (r"\biui\b|intra[\s-]?uterine insemination|التلقيح الصناعي", "IUI", "TREATMENT"),
    (r"\bicsi\b|intracytoplasmic sperm injection|الحقن المجهري", "ICSI", "TREATMENT"),
    (r"egg freezing|oocyte cryopreservation|تجميد البويضات", "egg freezing", "TREATMENT"),
    (r"embryo transfer|\bfet\b|frozen transfer|\btransfer\b|الترجيع", "embryo transfer", "PROCEDURE"),
    (r"egg retrieval|oocyte retrieval|سحب البويضات", "egg retrieval", "PROCEDURE"),
    (r"semen analysis|sperm test|تحليل السائل المنوي", "semen analysis", "TEST"),
    (r"\bamh\b|anti[\s-]?m[uü]llerian", "AMH", "MARKER"),
    (r"\bfsh\b", "FSH", "MARKER"),
    (r"\blh\b", "LH", "MARKER"),
    (r"\bhcg\b|\bbeta\b", "hCG", "MARKER"),
    (r"letrozole|femara", "letrozole", "MEDICATION"),
    (r"clomi(?:d|phene)", "clomiphene", "MEDICATION"),
    (r"progesterone", "progesterone", "MEDICATION"),
    (r"gonadotropin|gonal[\s-]?f|menopur", "gonadotropins", "MEDICATION"),
    (r"metformin", "metformin", "MEDICATION"),
    (r"folic acid|folate", "folic acid", "MEDICATION"),
    (r"\bpcos\b|polycystic ovar", "PCOS", "CONDITION"),
    (r"endometriosis|\bendo\b", "endometriosis", "CONDITION"),
    (r"male factor", "male factor infertility", "CONDITION"),
    (r"miscarriage|pregnancy loss|lost our pregnancy", "pregnancy loss", "CONDITION"),
]
_COMPILED = [(re.compile(p, re.IGNORECASE), name, typ) for p, name, typ in ENTITY_PATTERNS]

MEDICAL_CLAIM_CUES = re.compile(
    r"\b(causes?|cures?|guarantees?|increases?|reduces?|improves?|boosts?|doubles?|means?|reflects?|declines?|"
    r"works?|prevents?|depends?|recommended|proven|always|never|100%)\b", re.IGNORECASE)
RED_FLAGS = re.compile(
    r"(guarantee|100%|cures?\b|miracle|naturally cure|doubles your chances|alone is the reason|never get pregnant|"
    r"works every time|secret|they don't want you to know)", re.IGNORECASE)


def cue_hits(text: str, cues: list[str]) -> int:
    """How many cues occur. Latin cues match whole words; Arabic ones match inside words (prefixes, suffixes)."""
    low = normalise_arabic((text or "").lower()).replace("_", " ")
    return sum(1 for c in cues if (re.search(rf"(?<!\w){re.escape(c)}(?!\w)", low) if c.isascii()
                                   else normalise_arabic(c) in low))


def find_entities(text: str) -> list[tuple[str, str]]:
    """Return unique (canonical, type) clinical entities mentioned in ``text``."""
    seen, out = set(), []
    for rx, name, typ in _COMPILED:
        if rx.search(text or "") and name not in seen:
            seen.add(name)
            out.append((name, typ))
    return out


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?؟])\s+", text or "") if s.strip()]
