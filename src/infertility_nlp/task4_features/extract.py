"""Task 4 feature extraction, built from a baseline upward and evaluated on a held-out gold sample.

Extractors per target (needs, emotions, journey stage, claim credibility):
  rules        — domain lexicons + RAG claim checker (no training; the reference point)
  llm_fewshot  — few-shot prompted open LLM returning JSON (no training)              [--llm]
  supervised   — TF-IDF + rule-cue features -> logistic regression, trained on gold_train
  llm_lora     — LoRA/QLoRA fine-tuned LLM distilled from gold_train, JSON output       [--llm]
Selection between extractors uses 5-fold CV on gold_train only; gold_test is scored once.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from ..task3_classify.baselines import make_logreg
from sklearn.metrics import f1_score

from ..data.splits import creator_groups
from ..evaluation import multilabel_scores, score
from .claims import ClaimChecker
from .comment_tags import comment_needs  # noqa: F401  (part of this module's API)
from .lexicons import EMOTION_CUES, JOURNEY_CUES, NEED_CUES, cue_hits, find_entities

log = logging.getLogger(__name__)
NEEDS = ["behavioural", "relational", "emotional", "cognitive"]
EMOTIONS = ["grief", "hope", "anxiety", "coping"]
JOURNEY = ["before_treatment", "during_treatment", "after_treatment", "not_applicable"]
CRED = ["accurate", "misleading", "no_claim"]
BINARY_TARGETS = [f"need_{n}" for n in NEEDS] + [f"emo_{e}" for e in EMOTIONS]
CLASS_TARGETS = ["journey_stage", "claim_credibility"]


# ---------------------------------------------------------------- gold sample
def export_gold_sheet(videos: pd.DataFrame, path: Path, n: int, seed: int) -> pd.DataFrame:
    strat = videos["content_type"] if "content_type" in videos else None
    sample = videos.sample(min(n, len(videos)), random_state=seed) if strat is None else \
        videos.groupby("content_type", group_keys=False).apply(
            lambda g: g.sample(max(1, round(n * len(g) / len(videos))), random_state=seed))
    sheet = sample[["post_id", "text"]].copy()
    for col in BINARY_TARGETS:
        sheet[col] = ""
    sheet["journey_stage"] = ""
    sheet["claim_credibility"] = ""
    sheet["entities"] = ""
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(path, index=False, encoding="utf-8-sig")
    return sheet


def fill_from_latent(sheet: pd.DataFrame, latent: pd.DataFrame) -> pd.DataFrame:
    """SYNTHETIC MODE ONLY: simulate the annotator using the generator's latent truth."""
    lat = latent.set_index("post_id").loc[sheet["post_id"]]
    needs = lat["needs"].astype(str).str.split("|")
    emos = lat["emotions"].astype(str).str.split("|")
    out = sheet[["post_id", "text"]].copy()
    for n in NEEDS:
        out[f"need_{n}"] = [int(n in s) for s in needs]
    for e in EMOTIONS:
        out[f"emo_{e}"] = [int(e in s) for s in emos]
    out["journey_stage"] = lat["journey_stage"].to_numpy()
    out["claim_credibility"] = lat["claim_credibility"].to_numpy()
    out["entities"] = ["|".join(e for e, _ in find_entities(t)) for t in out["text"]]
    out["annotator"] = "SIMULATED"
    return out


def gold_is_filled(sheet: pd.DataFrame) -> bool:
    return bool((sheet["claim_credibility"].astype(str).str.strip() != "").all())


# ---------------------------------------------------------------- rule baseline
def rule_features(texts: pd.Series, checker: ClaimChecker) -> pd.DataFrame:
    rows = []
    for t in texts.fillna(""):
        row = {f"need_{n}": int(cue_hits(t, NEED_CUES[n]) >= 1) for n in NEEDS}
        row.update({f"emo_{e}": int(cue_hits(t, EMOTION_CUES[e]) >= 1) for e in EMOTIONS})
        journey_hits = {s: cue_hits(t, c) for s, c in JOURNEY_CUES.items()}
        best = max(journey_hits, key=journey_hits.get)
        row["journey_stage"] = best if journey_hits[best] > 0 else "not_applicable"
        cred = checker.score_video(t)
        row.update({"claim_credibility": cred.label, "credibility_score": cred.score, "n_claims": cred.n_claims,
                    "n_contradicted": cred.n_contradicted, "evidence_ids": cred.evidence_ids})
        ents = find_entities(t)
        row["entities"] = "|".join(e for e, _ in ents)
        row["entity_types"] = "|".join(sorted({ty for _, ty in ents}))
        rows.append(row)
    return pd.DataFrame(rows, index=texts.index)


def _cue_matrix(texts: list[str], checker: ClaimChecker) -> np.ndarray:
    feats = []
    for t in texts:
        f = [cue_hits(t, NEED_CUES[n]) for n in NEEDS] + [cue_hits(t, EMOTION_CUES[e]) for e in EMOTIONS]
        f += [cue_hits(t, JOURNEY_CUES[s]) for s in JOURNEY_CUES]
        cred = checker.score_video(t)
        f += [cred.n_claims, cred.n_contradicted, 0 if np.isnan(cred.score) else cred.score]
        feats.append(f)
    return np.log1p(np.asarray(feats, dtype=float))


# ---------------------------------------------------------------- supervised extractor
class SupervisedExtractor:
    """One logistic regression per target over TF-IDF + rule-cue counts (the lexicon becomes a feature)."""

    def __init__(self, checker: ClaimChecker, seed: int = 42):
        self.checker, self.seed = checker, seed

    def _x(self, texts, fit=False):
        if fit:
            self.vec_ = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
            words = self.vec_.fit_transform(texts)
        else:
            words = self.vec_.transform(texts)
        return hstack([words, csr_matrix(_cue_matrix(texts, self.checker) * 2.0)]).tocsr()

    def fit(self, texts: list[str], gold: pd.DataFrame):
        x = self._x(texts, fit=True)
        self.models_ = {}
        for target in BINARY_TARGETS + CLASS_TARGETS:
            y = gold[target].astype(str).to_numpy()
            if len(set(y)) < 2:
                self.models_[target] = y[0]
                continue
            self.models_[target] = make_logreg(2.0, max_iter=3000, class_weight="balanced",
                                                      random_state=self.seed).fit(x, y)
        return self

    def predict(self, texts: list[str]) -> pd.DataFrame:
        x = self._x(texts)
        out = {}
        for target, m in self.models_.items():
            out[target] = m.predict(x) if hasattr(m, "predict") else [m] * len(texts)
        df = pd.DataFrame(out)
        for t in BINARY_TARGETS:
            df[t] = df[t].astype(int)
        return df


# ---------------------------------------------------------------- LLM extractors
LLM_SYSTEM = ("You extract research features from infertility-related TikTok text. Return ONLY a JSON object with "
              "keys: needs (subset of behavioural, relational, emotional, cognitive), emotions (subset of grief, hope, "
              "anxiety, coping), journey_stage (before_treatment | during_treatment | after_treatment | "
              "not_applicable), claim_credibility (accurate | misleading | no_claim).")


def _llm_target(row: pd.Series) -> str:
    return json.dumps({
        "needs": [n for n in NEEDS if int(row[f"need_{n}"])], "emotions": [e for e in EMOTIONS if int(row[f"emo_{e}"])],
        "journey_stage": row["journey_stage"], "claim_credibility": row["claim_credibility"]})


def _llm_user(text: str, checker: ClaimChecker, shots: list[tuple[str, str]] | None = None) -> str:
    claims = checker.extract_claims(text)
    evidence = checker.evidence_text(" ".join(claims)) if claims else "(no medical claims detected)"
    parts = [f"Example:\nText: {t[:300]}\nJSON: {j}" for t, j in (shots or [])]
    parts.append(f"Guideline evidence for any claims:\n{evidence}\n\nText: {text[:900]}\nJSON:")
    return "\n\n".join(parts)


def _parse_llm(outputs: list[str]) -> pd.DataFrame:
    from ..llm import parse_json

    rows = []
    for o in outputs:
        d = parse_json(o)
        needs, emos = set(d.get("needs", []) or []), set(d.get("emotions", []) or [])
        row = {f"need_{n}": int(n in needs) for n in NEEDS}
        row.update({f"emo_{e}": int(e in emos) for e in EMOTIONS})
        row["journey_stage"] = d.get("journey_stage") if d.get("journey_stage") in JOURNEY else "not_applicable"
        row["claim_credibility"] = d.get("claim_credibility") if d.get("claim_credibility") in CRED else "no_claim"
        row["parse_ok"] = bool(d)
        rows.append(row)
    log.info("Task 4 LLM: %d of %d answers were valid JSON (the others count as empty)", sum(r["parse_ok"] for r in rows), len(rows))
    return pd.DataFrame(rows)


def run_llm_extractors(gold_train: pd.DataFrame, gold_test: pd.DataFrame, checker: ClaimChecker, cfg: dict,
                       models_dir: Path) -> dict[str, pd.DataFrame]:
    from .. import llm

    t3 = cfg["task3"]
    model, tok = llm.load_causal_lm(t3["llm_model"], t3.get("llm_use_4bit", False))
    shots_df = gold_train.sample(min(3, len(gold_train)), random_state=cfg["seed"])
    shots = [(r["text"], _llm_target(r)) for _, r in shots_df.iterrows()]
    prompts = [llm.chat_prompt(tok, LLM_SYSTEM, _llm_user(t, checker, shots)) for t in gold_test["text"]]
    log.info("Task 4 few-shot LLM on %d gold-test items", len(prompts))
    out = {"llm_fewshot": _parse_llm(llm.generate(model, tok, prompts, 120))}
    lmodel = llm.add_lora(model, llm.LoraSettings(t3["lora_r"], t3["lora_alpha"], t3["lora_dropout"]),
                          t3.get("llm_use_4bit", False))
    examples = [(llm.chat_prompt(tok, LLM_SYSTEM, _llm_user(r["text"], checker)), _llm_target(r))
                for _, r in gold_train.iterrows()]
    llm.train_lora(lmodel, tok, examples, t3["llm_epochs"], t3["llm_lr"], seed=cfg["seed"], max_len=768)
    lmodel.save_pretrained(models_dir / "lora_task4_extractor")
    prompts = [llm.chat_prompt(tok, LLM_SYSTEM, _llm_user(t, checker)) for t in gold_test["text"]]
    out["llm_lora"] = _parse_llm(llm.generate(lmodel, tok, prompts, 120))
    return out


# ---------------------------------------------------------------- evaluation helpers
def evaluate(name: str, gold: pd.DataFrame, pred: pd.DataFrame, iterations: int, seed: int) -> pd.DataFrame:
    gold, pred = gold.reset_index(drop=True), pred.reset_index(drop=True)
    rows = []
    for group, labels in (("eshre_needs", NEEDS), ("emotions", EMOTIONS)):
        prefix = "need_" if group == "eshre_needs" else "emo_"
        g = gold[[prefix + l for l in labels]].astype(int).set_axis(labels, axis=1)
        p = pred[[prefix + l for l in labels]].astype(int).set_axis(labels, axis=1)
        ml = multilabel_scores(name, group, g, p, labels)
        rows += [{"model": name, "target": group, "label": r["label"], "f1": r["f1"], "kappa": r["kappa"],
                  "support": r["support"]} for _, r in ml.iterrows()]
    for target in CLASS_TARGETS:
        s = score(name, target, gold[target].astype(str), pred[target].astype(str), iterations, seed)
        rows.append({"model": name, "target": target, "label": "MACRO", "f1": s.macro_f1, "kappa": s.kappa,
                     "support": s.n, "f1_lo": s.macro_f1_lo, "f1_hi": s.macro_f1_hi, "accuracy": s.accuracy})
    return pd.DataFrame(rows)


def _target_f1(gold: pd.DataFrame, pred: pd.DataFrame, target: str) -> float:
    return f1_score(gold[target].astype(str), pred[target].astype(str), average="macro", zero_division=0)


CV_REPEATS = 10


def creator_folds(groups: np.ndarray, rng: np.random.Generator, n_folds: int = 5) -> np.ndarray:
    """Fold number per row: creators in random order, each into the smallest fold. Same result on every computer."""
    names, counts = np.unique(groups.astype(str), return_counts=True)
    sizes, fold_of = [0] * n_folds, {}
    for i in rng.permutation(len(names)):
        fold = sizes.index(min(sizes))
        fold_of[names[i]] = fold
        sizes[fold] += int(counts[i])
    return np.array([fold_of[g] for g in groups.astype(str)])


def cv_select(gold_train: pd.DataFrame, checker: ClaimChecker, seed: int, groups: pd.Series) -> dict[str, str]:
    """Per target, pick 'rules' or 'supervised' by repeated 5-fold CV macro-F1 on gold_train.

    The test part is untouched and creators stay together. One split is too noisy to choose on, so it is repeated."""
    rng = np.random.default_rng(seed)
    totals = {t: {"rules": [], "supervised": []} for t in BINARY_TARGETS + CLASS_TARGETS}
    rules_all = rule_features(gold_train["text"], checker).reset_index(drop=True)
    gt = gold_train.reset_index(drop=True)
    splits = []
    for _ in range(CV_REPEATS):
        fold = creator_folds(groups.to_numpy(), rng)
        splits += [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(5) if (fold == k).any()]
    for tr, va in splits:
        sup = SupervisedExtractor(checker, seed).fit(gt.loc[tr, "text"].tolist(), gt.loc[tr])
        pred = sup.predict(gt.loc[va, "text"].tolist())
        for t in totals:
            totals[t]["supervised"].append(_target_f1(gt.loc[va].reset_index(drop=True), pred, t))
            totals[t]["rules"].append(_target_f1(gt.loc[va].reset_index(drop=True), rules_all.loc[va].reset_index(drop=True), t))
    return {t: max(v, key=lambda k: np.mean(v[k])) for t, v in totals.items()}


# ---------------------------------------------------------------- orchestration
def run_extraction(videos: pd.DataFrame, cfg: dict, paths, latent: pd.DataFrame | None, use_llm: bool) -> dict:
    seed, t4 = cfg["seed"], cfg["task4"]
    out_dir = paths.outputs / "task4"
    out_dir.mkdir(parents=True, exist_ok=True)
    checker = ClaimChecker(paths.knowledge / "guidelines.jsonl", t4.get("rag_top_k", 3))
    vids = videos.copy()
    vids["text"] = (vids["transcript"].fillna("") + " " + vids["caption"].fillna("")).str.strip()

    sheet_path = paths.annotation / "task4_gold_sample.csv"
    if sheet_path.exists():
        sheet = pd.read_csv(sheet_path, dtype={"post_id": str}, keep_default_na=False)
    else:
        sheet = export_gold_sheet(vids, sheet_path, t4["gold_sample_size"], seed)
    if latent is not None and not gold_is_filled(sheet):
        sheet = fill_from_latent(sheet, latent)
        sheet.to_csv(sheet_path, index=False, encoding="utf-8-sig")
    rules_all = rule_features(vids["text"], checker)
    result = {"scores": None, "selection": None}

    if gold_is_filled(sheet):
        creators = pd.Series(creator_groups(vids).to_numpy(), index=vids["post_id"])
        if "gold_split" not in sheet.columns or (sheet["gold_split"].astype(str).str.strip() == "").any():
            rng = np.random.default_rng(seed)
            creator = sheet["post_id"].map(creators)
            draw = {c: rng.random() for c in creator.unique()}
            sheet["gold_split"] = np.where(creator.map(draw) < 0.6, "gold_train", "gold_test")
            sheet.to_csv(sheet_path, index=False, encoding="utf-8-sig")  # fixed once, reused forever
        sheet = sheet.merge(vids[["post_id"]], on="post_id")
        sheet["text"] = sheet["post_id"].map(dict(zip(vids["post_id"], vids["text"])))
        gtr, gte = sheet[sheet["gold_split"] == "gold_train"], sheet[sheet["gold_split"] == "gold_test"]
        sup = SupervisedExtractor(checker, seed).fit(gtr["text"].tolist(), gtr)
        preds = {"rules": rule_features(gte["text"], checker), "supervised": sup.predict(gte["text"].tolist())}
        if use_llm:
            preds.update(run_llm_extractors(gtr, gte, checker, cfg, paths.models))
        it = cfg["task3"].get("bootstrap_iterations", 1000)
        scores = pd.concat([evaluate(n, gte, p, it, seed) for n, p in preds.items()], ignore_index=True)
        scores.to_csv(out_dir / "extractor_scores.csv", index=False)
        selection = cv_select(gtr, checker, seed, gtr["post_id"].map(creators))
        (out_dir / "extractor_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        result.update(scores=scores, selection=selection, n_gold_train=len(gtr), n_gold_test=len(gte))
        source = sheet["label_source"].value_counts().to_dict() if "label_source" in sheet else {}
        (out_dir / "gold_info.json").write_text(json.dumps(
            {"n_train": len(gtr), "n_test": len(gte), "label_source": source}, indent=2), encoding="utf-8")
        final_sup = SupervisedExtractor(checker, seed).fit(sheet["text"].tolist(), sheet)  # all gold for deployment
        sup_all = final_sup.predict(vids["text"].tolist()).set_index(vids.index)
        final = rules_all.copy()
        labels = [t for t in sup_all.columns if t in final.columns]
        result["alternatives"] = {"rules": rules_all.copy(), "supervised": rules_all.assign(**{t: sup_all[t] for t in labels})}
        for target, choice in selection.items():
            if choice == "supervised":
                final[target] = sup_all[target]
    else:
        log.warning("Gold sample %s is not filled in yet — using rule extractors only, without evaluation",
                    sheet_path)
        final = rules_all
    features = pd.concat([vids[["post_id"]], final], axis=1)
    features.to_csv(paths.processed / "video_features.csv", index=False)
    result["features"] = features
    result["alternatives"] = {k: pd.concat([vids[["post_id"]], v], axis=1) for k, v in result.get("alternatives", {}).items()}
    return result
