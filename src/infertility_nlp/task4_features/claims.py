"""Information-quality signal: detect medical claims and score credibility, grounded by retrieval (RAG)
over guideline statements in ``knowledge/guidelines.jsonl``.

Per claim:  retrieve top-k guideline statements (TF-IDF cosine) ->
            contradicted  if a retrieved entry's misconception pattern or a red-flag pattern matches,
            supported     if a guideline statement is close enough,
            unverifiable  otherwise.
Per video:  misleading (any contradicted claim) / accurate (claims, none contradicted) / no_claim,
            plus a 0–1 credibility score and the evidence ids used, so every judgement is auditable.
An optional LLM judge can replace the rule verdict, always seeing the retrieved evidence.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .lexicons import MEDICAL_CLAIM_CUES, RED_FLAGS, find_entities, split_sentences

HEALTH_WORDS = re.compile(r"(fertil|pregnan|conceiv|implant|ivf|iui|icsi|amh|pcos|endometriosis|sperm|egg|embryo|"
                          r"ovar|ovulat|supplement|stress|smok|folic|transfer|age|protocol)", re.IGNORECASE)


@dataclass
class ClaimVerdict:
    claim: str
    verdict: str
    evidence_ids: list[str]
    similarity: float


@dataclass
class VideoCredibility:
    label: str
    score: float
    n_claims: int
    n_contradicted: int
    claims: list[ClaimVerdict] = field(default_factory=list)

    @property
    def evidence_ids(self) -> str:
        return "|".join(sorted({e for c in self.claims for e in c.evidence_ids}))


class ClaimChecker:
    def __init__(self, knowledge_path: Path, top_k: int = 3, support_threshold: float = 0.22):
        self.entries = [json.loads(l) for l in Path(knowledge_path).read_text(encoding="utf-8").splitlines() if l.strip()]
        if not self.entries:
            raise ValueError(f"No guideline entries in {knowledge_path}")
        self.top_k, self.threshold = top_k, support_threshold
        docs = [f"{e['topic']} {e['statement']}" for e in self.entries]
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit(docs)
        self.matrix = self.vec.transform(docs)

    @staticmethod
    def extract_claims(text: str) -> list[str]:
        """Sentences that assert something medical (claim cue + health vocabulary or a clinical entity)."""
        out = []
        for s in split_sentences(text):
            if MEDICAL_CLAIM_CUES.search(s) and (HEALTH_WORDS.search(s) or find_entities(s)):
                out.append(s)
        return out

    def retrieve(self, claim: str) -> list[tuple[dict, float]]:
        sims = cosine_similarity(self.vec.transform([claim]), self.matrix)[0]
        idx = np.argsort(sims)[::-1][: self.top_k]
        return [(self.entries[i], float(sims[i])) for i in idx]

    def judge(self, claim: str) -> ClaimVerdict:
        hits = self.retrieve(claim)
        low = claim.lower()
        for entry in self.entries:  # misconception patterns are checked against the whole knowledge base
            if any(re.search(p, low) for p in entry.get("misconception_patterns", [])):
                return ClaimVerdict(claim, "contradicted", [entry["id"]], 1.0)
        if RED_FLAGS.search(claim):
            return ClaimVerdict(claim, "contradicted", [hits[0][0]["id"]], hits[0][1])
        if hits[0][1] >= self.threshold:
            return ClaimVerdict(claim, "supported", [h[0]["id"] for h in hits if h[1] >= self.threshold], hits[0][1])
        return ClaimVerdict(claim, "unverifiable", [], hits[0][1])

    def score_video(self, text: str) -> VideoCredibility:
        verdicts = [self.judge(c) for c in self.extract_claims(text)]
        n = len(verdicts)
        bad = sum(v.verdict == "contradicted" for v in verdicts)
        good = sum(v.verdict == "supported" for v in verdicts)
        if n == 0:
            return VideoCredibility("no_claim", float("nan"), 0, 0, [])
        score = (good + 0.5 * (n - good - bad)) / n  # unverifiable counts as half-credible
        return VideoCredibility("misleading" if bad else "accurate", score, n, bad, verdicts)

    def evidence_text(self, claim: str) -> str:
        return "\n".join(f"[{e['id']}] {e['statement']} ({e['source']})" for e, _ in self.retrieve(claim))
