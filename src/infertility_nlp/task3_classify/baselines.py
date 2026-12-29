"""Reference points for Task 3: majority class, zero-training keyword rules, TF-IDF + logistic regression."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

# Zero-training rules: hand-written cue words per label (EN + AR). Unknown labels fall back to majority.
KEYWORD_RULES = {
    "content_type": {
        "medical_education": ["amh", "icsi", "iui", "ovarian reserve", "semen analysis", "letrozole", "medically",
                              "success rates depend", "progesterone", "هرمون", "الحقن المجهري"],
        "personal_story": ["our beta", "failed transfer", "my journey", "retrieval day", "we lost", "round two",
                           "positive test", "رحلتي", "نتيجة التحليل"],
        "emotional_support": ["not alone", "valid", "sending love", "your worth", "keep going", "hope is",
                              "لا تفقدي الأمل", "من حقك"],
        "promotion": ["book", "package", "shop", "offer", "discount", "code", "consultation", "احجزي", "عرض خاص"],
        "lifestyle_tips": ["foods", "caffeine", "exercise", "sleep", "meditation", "quitting smoking", "القهوة",
                           "الرياضة"],
        "humor_entertainment": ["pov", "pretending", "mother-in-law", "things not to say", "حماتك", "😂"],
    },
    "presenter_type": {
        "doctor": ["md", "dr.", "doctor", "reproductive endocrinologist", "obgyn", "embryologist", "in my clinic",
                   "طبيب", "استشاري"],
        "patient": ["ttc", "my husband", "my journey", "trying to conceive", "warrior", "going through ivf",
                    "رحلتي", "محاولة الحمل"],
        "coach": ["coach", "coaching", "book a call", "holistic", "wellness", "مدربة"],
        "clinic_brand": ["official account", "center", "clinic |", "our clinic", "shop now", "discount", "مركز"],
        "other": ["storytime", "content creator", "random", "just vibes", "صانع محتوى"],
    },
}


def make_logreg(C: float = 1.0, **kwargs) -> LogisticRegression:
    """LogisticRegression across sklearn versions: >=1.10 prefers alpha = 1/C over the deprecated C."""
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / C, **kwargs)
    return LogisticRegression(C=C, **kwargs)


class MajorityBaseline:
    def fit(self, texts, labels):
        self.label_ = Counter(labels).most_common(1)[0][0]
        return self

    def predict(self, texts):
        return [self.label_] * len(texts)


class KeywordBaseline:
    """No training at all: count cue words per label, ties/zero hits -> the training majority label."""

    def __init__(self, task: str):
        self.rules = KEYWORD_RULES.get(task, {})

    def fit(self, texts, labels):
        self.labels_ = sorted(set(labels))
        self.fallback_ = Counter(labels).most_common(1)[0][0]  # only "training" used: the prior
        self.rules = {k: v for k, v in self.rules.items() if k in self.labels_}
        return self

    def predict(self, texts):
        preds = []
        for t in texts:
            low = t.lower()
            hits = {lab: sum(low.count(w) for w in words) for lab, words in self.rules.items()}
            best = max(hits.values(), default=0)
            winners = [lab for lab, h in hits.items() if h == best]
            preds.append(winners[0] if best > 0 and len(winners) == 1 else self.fallback_)
        return preds


class TfidfLogReg:
    """Word 1–2-grams + character 2–5-grams (robust to Arabic morphology, emojis, typos); C tuned on val."""

    def __init__(self, seed: int = 42, c_grid=(0.3, 1.0, 3.0, 10.0)):
        self.seed, self.c_grid = seed, c_grid

    def _vec(self, texts, fit: bool):
        if fit:
            self.word_ = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
            self.char_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
            return hstack([self.word_.fit_transform(texts), self.char_.fit_transform(texts)]).tocsr()
        return hstack([self.word_.transform(texts), self.char_.transform(texts)]).tocsr()

    def fit(self, texts, labels, val_texts=None, val_labels=None):
        x = self._vec(texts, fit=True)
        best = (-1.0, self.c_grid[0])
        if val_texts is not None:
            xv = self._vec(val_texts, fit=False)
            for c in self.c_grid:
                m = make_logreg(c, max_iter=3000, class_weight="balanced", random_state=self.seed).fit(x, labels)
                f1 = f1_score(val_labels, m.predict(xv), average="macro", zero_division=0)
                best = max(best, (f1, c))
        self.C_ = best[1]
        self.model_ = make_logreg(self.C_, max_iter=3000, class_weight="balanced",
                                         random_state=self.seed).fit(x, labels)
        return self

    def predict(self, texts):
        return list(self.model_.predict(self._vec(texts, fit=False)))

    def top_features(self, k: int = 12) -> dict[str, list[str]]:
        names = np.concatenate([self.word_.get_feature_names_out(), self.char_.get_feature_names_out()])
        out = {}
        for i, label in enumerate(self.model_.classes_):
            if self.model_.coef_.shape[0] > 1:
                coefs = self.model_.coef_[i]
            else:  # binary: one coefficient row, positive = classes_[1]
                coefs = self.model_.coef_[0] * (1 if i == 1 else -1)
            words = [n for n in names[np.argsort(coefs)[::-1]] if re.search(r"\w{3,}", n)]
            out[label] = words[:k]
        return out
