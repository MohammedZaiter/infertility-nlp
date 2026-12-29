"""Train and evaluate every Task 3 model on the fixed split, for both tasks.

Models (cheapest -> strongest): majority, keyword rules (zero training), TF-IDF+LR, fine-tuned encoder
(Approach A), few-shot LLM (zero training) and LoRA/QLoRA fine-tuned LLM (Approach B, same base model).
All selection happens on ``val``; ``test`` is scored once at the end.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from ..data.ethics import assert_text_only
from ..data.io import build_input_text
from ..evaluation import confusion, mcnemar, per_class_report, score
from .baselines import KeywordBaseline, MajorityBaseline, TfidfLogReg

log = logging.getLogger(__name__)
TASKS = ["content_type", "presenter_type"]
ALL_MODELS = ["majority", "keyword", "tfidf_lr", "encoder", "llm_fewshot", "llm_lora"]

TASK_QUESTION = {
    "content_type": "What is the main CONTENT TYPE of this infertility-related TikTok video?",
    "presenter_type": "Who is the PRESENTER / CREATOR of this infertility-related TikTok video?",
}
LABEL_DEFINITIONS = {
    "medical_education": "explains medical facts, tests or treatments",
    "personal_story": "the creator's own fertility journey, results or events",
    "emotional_support": "comfort, validation or encouragement for people struggling",
    "promotion": "advertises a clinic, product, service or offer",
    "lifestyle_tips": "diet, exercise, sleep, stress or habit advice",
    "humor_entertainment": "jokes, memes, skits or POV videos",
    "patient": "a person or couple experiencing infertility",
    "doctor": "a physician, embryologist or other clinician",
    "coach": "a fertility, wellness, nutrition or mindset coach",
    "clinic_brand": "a clinic, hospital, company or brand account",
    "other": "anyone else (general creators, relatives, influencers)",
}
SYSTEM = ("You annotate infertility-related TikTok videos for a research study. Use ONLY the text given "
          "(transcript, caption, bio). Never guess anything from a person's appearance. Reply with one label.")


def label_block(labels: list[str]) -> str:
    return "\n".join(f"- {l.replace('_', ' ')}: {LABEL_DEFINITIONS.get(l, l.replace('_', ' '))}" for l in labels)


def user_prompt(task: str, labels: list[str], text: str, examples: list[tuple[str, str]] | None = None,
                max_chars: int = 900) -> str:
    parts = [TASK_QUESTION[task], "Labels:", label_block(labels)]
    for ex_text, ex_label in examples or []:
        parts.append(f"\nVideo: {ex_text[:300]}\nLabel: {ex_label.replace('_', ' ')}")
    parts.append(f"\nVideo: {text[:max_chars]}\nLabel:")
    return "\n".join(parts)


def pick_few_shot(train: pd.DataFrame, task: str, k: int, seed: int) -> list[tuple[str, str]]:
    """k examples per class, preferring short ones so the prompt stays small."""
    shots = []
    for label, g in train.groupby(task):
        g = g.assign(_len=g["text"].str.len()).sort_values("_len")
        pool = g.head(max(k * 4, k)).sample(min(k, len(g)), random_state=seed)
        shots += [(t, label) for t in pool["text"]]
    order = pd.Series(range(len(shots))).sample(frac=1, random_state=seed).tolist()
    return [shots[i] for i in order]  # interleave classes so the last example doesn't bias the answer


def _limit(df: pd.DataFrame, n: int, seed: int, task: str) -> pd.DataFrame:
    if not n or n >= len(df):
        return df
    return df.groupby(task, group_keys=False).apply(
        lambda g: g.sample(max(1, round(n * len(g) / len(df))), random_state=seed))


def _run_llm(task, labels, train, val, test, cfg, seed, models_dir, which):
    from .. import llm

    t3 = cfg["task3"]
    model, tok = llm.load_causal_lm(t3["llm_model"], t3.get("llm_use_4bit", False))
    eval_df = _limit(test, t3.get("llm_max_eval", 0), seed, task)
    out = {}
    if "llm_fewshot" in which:
        shots = pick_few_shot(train, task, t3.get("few_shot_k", 2), seed)
        prompts = [llm.chat_prompt(tok, SYSTEM, user_prompt(task, labels, t, shots)) for t in eval_df["text"]]
        log.info("[%s] few-shot LLM scoring %d items", task, len(prompts))
        out["llm_fewshot"] = dict(zip(eval_df["post_id"], llm.LabelScorer(model, tok, labels).predict(prompts)))
    if "llm_lora" in which:
        lmodel = llm.add_lora(model, llm.LoraSettings(t3["lora_r"], t3["lora_alpha"], t3["lora_dropout"]),
                              t3.get("llm_use_4bit", False))
        tr = _limit(train, t3.get("llm_max_train", 0), seed, task)
        examples = [(llm.chat_prompt(tok, SYSTEM, user_prompt(task, labels, t)), l.replace("_", " "))
                    for t, l in zip(tr["text"], tr[task])]
        log.info("[%s] LoRA fine-tuning on %d examples", task, len(examples))
        losses = llm.train_lora(lmodel, tok, examples, t3["llm_epochs"], t3["llm_lr"], seed=seed,
                                max_len=t3.get("max_length", 256) + 256)
        lmodel.save_pretrained(models_dir / f"lora_{task}")
        prompts = [llm.chat_prompt(tok, SYSTEM, user_prompt(task, labels, t)) for t in eval_df["text"]]
        out["llm_lora"] = dict(zip(eval_df["post_id"], llm.LabelScorer(lmodel, tok, labels).predict(prompts)))
        out["_lora_losses"] = losses
    return out


def run_task(df: pd.DataFrame, task: str, cfg: dict, out_dir: Path, models_dir: Path, models: list[str]) -> dict:
    seed = cfg["seed"]
    t3 = cfg["task3"]
    train, val, test = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    labels = sorted(df[task].unique())
    preds = pd.DataFrame({"post_id": test["post_id"], "language": test.get("language", "und"), "gold": test[task]})
    info: dict = {"labels": labels, "n_train": len(train), "n_val": len(val), "n_test": len(test)}

    simple = {"majority": MajorityBaseline(), "keyword": KeywordBaseline(task), "tfidf_lr": TfidfLogReg(seed)}
    for name, model in simple.items():
        if name not in models:
            continue
        if name == "tfidf_lr":
            model.fit(train["text"].tolist(), train[task].tolist(), val["text"].tolist(), val[task].tolist())
            info["tfidf_top_features"] = model.top_features()
            info["tfidf_C"] = model.C_
        else:
            model.fit(train["text"].tolist(), train[task].tolist())
        preds[name] = model.predict(test["text"].tolist())

    if "encoder" in models:
        from .encoder import train_encoder

        clf = train_encoder(t3["encoder_model"], train["text"].tolist(), train[task].tolist(), val["text"].tolist(),
                            val[task].tolist(), t3["encoder_epochs"], t3["encoder_lr"], t3["encoder_batch_size"],
                            t3["max_length"], seed)
        clf.save(models_dir / f"encoder_{task}")
        preds["encoder"] = clf.predict(test["text"].tolist())
        info["encoder_history"] = clf.history

    llm_models = [m for m in ("llm_fewshot", "llm_lora") if m in models]
    if llm_models:
        res = _run_llm(task, labels, train, val, test, cfg, seed, models_dir, llm_models)
        for m in llm_models:
            preds[m] = preds["post_id"].map(res[m])
        if "_lora_losses" in res:
            info["lora_loss_first_last"] = [res["_lora_losses"][0], res["_lora_losses"][-1]]

    preds.to_csv(out_dir / f"predictions_{task}.csv", index=False)
    model_cols = [c for c in preds.columns if c not in ("post_id", "language", "gold")]
    rows, reports = [], []
    for m in model_cols:
        sub = preds.dropna(subset=[m])
        rows.append(score(m, task, sub["gold"], sub[m], t3.get("bootstrap_iterations", 1000), seed).as_dict())
        reports.append(per_class_report(sub["gold"], sub[m]).assign(model=m, task=task))
        confusion(sub["gold"], sub[m], labels).to_csv(out_dir / f"confusion_{task}_{m}.csv")
        for lang, g in sub.groupby("language"):
            if len(g) >= 10:
                rows.append({**score(m, task, g["gold"], g[m], 200, seed).as_dict(), "subset": f"lang={lang}"})
    scores = pd.DataFrame(rows)
    pd.concat(reports).to_csv(out_dir / f"per_class_{task}.csv", index=False)

    overall = scores[scores.get("subset").isna()] if "subset" in scores else scores
    best = overall.sort_values("macro_f1", ascending=False).iloc[0]["model"]
    info["best_model"] = best
    info["significance"] = {}
    for ref in ("majority", "keyword", "llm_fewshot", "tfidf_lr"):
        if ref in model_cols and ref != best:
            sub = preds.dropna(subset=[best, ref])
            info["significance"][f"{best}_vs_{ref}"] = mcnemar(sub["gold"], sub[ref], sub[best])
    if "llm_lora" in model_cols and "llm_fewshot" in model_cols:
        sub = preds.dropna(subset=["llm_lora", "llm_fewshot"])
        info["significance"]["llm_lora_vs_llm_fewshot"] = mcnemar(sub["gold"], sub["llm_fewshot"], sub["llm_lora"])

    errors = test.assign(pred=preds[best].values).dropna(subset=["pred"])
    errors = errors[errors["pred"] != errors[task]]
    errors[["post_id", "language", task, "pred", "text"]].head(40).to_csv(out_dir / f"errors_{task}_{best}.csv", index=False)
    return {"scores": scores, "info": info}


def run_task3(df: pd.DataFrame, cfg: dict, out_dir: Path, models_dir: Path, models: list[str] | None = None) -> pd.DataFrame:
    fields = cfg["task3"]["input_fields"]
    assert_text_only(fields)  # ethics gate: presenter type from text only
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    data = df.copy()
    data["text"] = data.apply(lambda r: build_input_text(r, fields), axis=1)
    all_scores, all_info = [], {}
    for task in TASKS:
        log.info("=== Task 3: %s ===", task)
        res = run_task(data, task, cfg, out_dir, models_dir, models or ALL_MODELS)
        all_scores.append(res["scores"])
        all_info[task] = res["info"]
    scores = pd.concat(all_scores, ignore_index=True)
    scores.to_csv(out_dir / "scores.csv", index=False)
    (out_dir / "run_info.json").write_text(json.dumps(all_info, indent=2, default=str), encoding="utf-8")
    return scores
