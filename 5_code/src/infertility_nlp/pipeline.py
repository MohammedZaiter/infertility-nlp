"""Command-line entry point: one stage per sub-command, or ``all`` for the full run.

    python -m infertility_nlp.pipeline demo-data          # synthetic look-alike data (no real data needed)
    python -m infertility_nlp.pipeline all --fast         # whole pipeline, CPU-friendly settings
    python -m infertility_nlp.pipeline task3 --models tfidf_lr encoder
    python -m infertility_nlp.pipeline check-labels       # re-score saved predictions after filling a label sheet
    python -m infertility_nlp.pipeline task4 --llm        # adds few-shot + LoRA LLM extractors

Stages communicate only through files in data/processed and outputs/, so each can be re-run alone.
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import numpy as np
import pandas as pd

from .config import Paths, load_config, resolve_paths, set_seed
from .data import io, splits, synthetic

log = logging.getLogger("infertility_nlp")

FAST_OVERRIDES = [
    "task3.encoder_model=distilroberta-base", "task3.encoder_epochs=4",
    "task3.max_length=128", "task3.llm_max_train=240", "task3.llm_max_eval=90", "task3.llm_epochs=1",
    "task3.few_shot_k=1", "task3.bootstrap_iterations=500",
]


MIN_LANGUAGE_ROWS = 20


# ------------------------------------------------------------------ helpers
def _read(path, **kw) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run the earlier pipeline stage first")
    return pd.read_csv(path, dtype={"post_id": str, "comment_id": str, "parent_id": str}, keep_default_na=False, **kw)


def _is_synthetic(df: pd.DataFrame) -> bool:
    return "is_synthetic" in df.columns and df["is_synthetic"].astype(str).str.lower().eq("true").any()


def _num(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out:
            out[c] = pd.to_numeric(out[c].replace("", np.nan), errors="coerce")
    return out


# ------------------------------------------------------------------ stages
def run_demo_data(cfg: dict, paths: Paths, n: int) -> None:
    data = synthetic.generate(n_videos=n, seed=cfg["seed"])
    data.videos.to_csv(paths.raw / cfg["data"]["videos_file"], index=False)
    data.gold.to_csv(paths.raw / cfg["data"]["gold_file"], index=False)
    data.comments.to_csv(paths.raw / "comments.csv", index=False)
    data.latent.to_csv(paths.raw / "synthetic_latent.csv", index=False)
    log.info("SYNTHETIC data written to %s: %d videos, %d comments", paths.raw, len(data.videos), len(data.comments))


def run_prepare(cfg: dict, paths: Paths) -> pd.DataFrame:
    dcfg = cfg["data"]
    videos = io.load_videos(paths.raw / dcfg["videos_file"], dcfg.get("column_map"))
    gold = io.load_gold(paths.raw / dcfg["gold_file"], dcfg.get("column_map"))
    merged = io.merge_videos_gold(videos, gold)
    sp = cfg["split"]
    split_df = splits.load_or_create_splits(merged, paths.processed / "splits.csv", sp["stratify_on"],
                                            sp["test_size"], sp["val_size"], cfg["seed"])
    merged = splits.attach_splits(merged, split_df)
    merged.to_csv(paths.processed / "dataset.csv", index=False)
    log.info("Prepared %d videos: %s", len(merged), merged["split"].value_counts().to_dict())
    return merged


def run_task1(cfg: dict, paths: Paths, scrape: bool = False) -> dict:
    from .task1_comments import aggregate, scrape as scraper, sentiment, validate

    t1 = cfg["task1"]
    ds = _read(paths.processed / "dataset.csv")
    raw_comments = paths.raw / "comments.csv"
    if scrape:
        scraper.collect_comments(ds["post_id"].tolist(), raw_comments, t1["apify_actor"], t1["comments_per_post"],
                                 t1["max_replies_per_comment"])
    comments = _read(raw_comments)
    comments = comments[comments["post_id"].isin(set(ds["post_id"]))]
    log.info("Classifying %d comments with backend=%s", len(comments), t1["sentiment_backend"])
    classified = sentiment.classify_comments(comments, t1["sentiment_backend"], t1["en_model"],
                                             t1.get("ar_sentiment_model"), t1["unclear_min_chars"])
    classified.to_csv(paths.processed / "comments_classified.csv", index=False)
    feats = aggregate.video_features(_num(classified, ["likes"]), ds["post_id"].tolist())
    feats.to_csv(paths.processed / "video_comment_features.csv", index=False)

    out_dir = paths.outputs / "task1"
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = paths.annotation / "comment_sentiment_sample.csv"
    sheet = _read(sheet_path) if sheet_path.exists() else validate.export_sample(
        classified, sheet_path, t1["validation_fraction"], cfg["seed"])
    synthetic_mode = _is_synthetic(comments)
    if synthetic_mode and (sheet["manual_label"].astype(str).str.strip() == "").all():
        truth = dict(zip(comments["comment_id"], comments["true_sentiment"]))
        rng = np.random.default_rng(cfg["seed"])
        labels = ["positive", "neutral", "negative", "unclear"]
        sheet["manual_label"] = [truth[c] if rng.random() > 0.03 else rng.choice(labels) for c in sheet["comment_id"]]
        sheet["notes"] = "SIMULATED annotator (synthetic mode)"
        sheet.to_csv(sheet_path, index=False, encoding="utf-8-sig")

    result = {"n_comments": len(classified), "backend": classified["backend"].iloc[0] if len(classified) else "",
              "sentiment_distribution": classified["sentiment"].value_counts(normalize=True).round(4).to_dict(),
              "language_distribution": classified["language"].value_counts().to_dict()}
    result.update(_score_sentiment(sheet, classified, result["backend"], out_dir, t1["unclear_min_chars"]))
    if "agreement" not in result:
        log.warning("Fill in %s to validate sentiment before trusting it", sheet_path)
    (out_dir / "task1_summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def _score_sentiment(sheet: pd.DataFrame, classified: pd.DataFrame, backend: str, out_dir, min_chars: int) -> dict:
    """Agreement of the main model and the word-list baselines with the labelled comments; empty if none is labelled."""
    from .task1_comments import sentiment, validate

    labelled = sheet[sheet["manual_label"].astype(str).str.strip() != ""]
    if labelled.empty:
        return {}
    main, cm = validate.agreement(sheet, classified, f"main:{backend}")
    cm.to_csv(out_dir / "sentiment_confusion_main.csv")
    rows = [main]
    sample = classified[classified["comment_id"].isin(set(labelled["comment_id"]))]
    for other in ("lexicon", "vader"):
        if other == backend:
            continue
        try:
            alt = sentiment.classify_comments(sample, other, unclear_min_chars=min_chars)
            rows.append(validate.agreement(sheet, alt, f"baseline:{other}")[0])
        except Exception as exc:
            log.warning("Comparison backend %s failed: %s", other, exc)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "sentiment_agreement.csv", index=False)
    by_language = [{"language": lang, **validate.agreement(sheet, part, f"main:{backend}")[0]}
                   for lang, part in sample.groupby("language") if len(part) >= MIN_LANGUAGE_ROWS]
    source = labelled["label_source"].value_counts().to_dict() if "label_source" in labelled else {}
    return {"agreement": table.to_dict(orient="records"), "agreement_by_language": by_language,
            "validation_n": len(labelled), "validation_label_source": source}


def run_check_labels(cfg: dict, paths: Paths) -> None:
    """Score the saved predictions on the label sheets in data/annotation, without running any model again."""
    from .task3_classify import second_reading
    from .task4_features.gap_check import compare_gap

    sheet_path, out_dir = paths.annotation / "comment_sentiment_sample.csv", paths.outputs / "task1"
    summary_path = out_dir / "task1_summary.json"
    if sheet_path.exists() and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary.update(_score_sentiment(_read(sheet_path), _read(paths.processed / "comments_classified.csv"),
                                        summary["backend"], out_dir, cfg["task1"]["unclear_min_chars"]))
        summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        gap = compare_gap(_read(sheet_path), _read(paths.processed / "comments_classified.csv"),
                          _read(paths.processed / "dataset.csv"), seed=cfg["seed"])
        (out_dir / "gap_check.json").write_text(json.dumps(gap, indent=2), encoding="utf-8")
    second_path, t3 = paths.annotation / "second_reading.csv", paths.outputs / "task3"
    if second_path.exists():
        preds = {t: _read(t3 / f"predictions_{t}.csv") for t in second_reading.TASKS}
        res = second_reading.compare(_read(paths.processed / "dataset.csv"), _read(second_path), preds,
                                     cfg["task3"].get("bootstrap_iterations", 1000), cfg["seed"])
        (t3 / "second_reading.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


def run_task2(cfg: dict, paths: Paths) -> dict:
    from .task2_transcribe import transcribe

    ds = _read(paths.processed / "dataset.csv")
    out = paths.processed / "transcripts.csv"
    has_media = any(transcribe.find_media(paths.media, p) for p in ds["post_id"].head(50))
    if has_media:
        tr = transcribe.transcribe_all(ds["post_id"].tolist(), paths.media, out, cfg["task2"])
    else:
        log.info("No media in %s — using transcripts provided in the metadata", paths.media)
        tr = transcribe.transcripts_from_metadata(ds)
        tr.to_csv(out, index=False)
    ds["transcript"] = ds["post_id"].map(dict(zip(tr["post_id"].astype(str), tr["transcript"].fillna(""))))
    ds["transcript"] = ds["transcript"].fillna("")
    ds.to_csv(paths.processed / "dataset.csv", index=False)
    summary = {"n": len(tr), "source": tr["source"].value_counts().to_dict(),
               "gate": tr["gate_decision"].value_counts().to_dict(),
               "needs_manual_check": int(tr["needs_manual_check"].astype(str).str.lower().eq("true").sum()),
               "hallucination_flags": int(tr["hallucination_flag"].astype(str).str.lower().eq("true").sum())}
    (paths.outputs / "task2").mkdir(parents=True, exist_ok=True)
    (paths.outputs / "task2" / "task2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_task3(cfg: dict, paths: Paths, models: list[str] | None) -> pd.DataFrame:
    from .task3_classify.run import run_task3 as _run

    ds = _read(paths.processed / "dataset.csv")
    return _run(ds, cfg, paths.outputs / "task3", paths.models, models)


def run_task4(cfg: dict, paths: Paths, use_llm: bool) -> dict:
    from .task4_features import extract, impact

    ds = _num(_read(paths.processed / "dataset.csv"), ["likes", "comments", "shares", "views"])
    latent_path = paths.raw / "synthetic_latent.csv"
    latent = _read(latent_path) if _is_synthetic(ds) and latent_path.exists() else None
    ext = extract.run_extraction(ds, cfg, paths, latent, use_llm)
    comments = _read(paths.processed / "comments_classified.csv")
    cneeds = extract.comment_needs(comments)
    cneeds.to_csv(paths.processed / "comment_needs.csv", index=False)
    out_dir = paths.outputs / "task4"
    if "true_need" in comments.columns:  # validate the comment need tagger where truth exists
        truth = comments["true_need"].fillna("")
        rows = []
        for need in extract.NEEDS:
            g, p = (truth == need).astype(int), cneeds[f"cneed_{need}"]
            tp, fp, fn = int((g & p).sum()), int((~g.astype(bool) & p.astype(bool)).sum()), int((g.astype(bool) & ~p.astype(bool)).sum())
            prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            rows.append({"need": need, "precision": prec, "recall": rec,
                         "f1": 2 * prec * rec / max(prec + rec, 1e-9), "support": int(g.sum())})
        pd.DataFrame(rows).to_csv(out_dir / "comment_need_tagger_scores.csv", index=False)
    cfeats = _num(_read(paths.processed / "video_comment_features.csv"),
                  ["n_comments", "share_positive", "share_negative", "share_neutral", "share_unclear", "net_support"])
    feats = ext["features"].copy()
    res, frame = impact.run_impact(ds, cfeats, feats, cneeds, cfg["task4"]["min_comments_for_analysis"], cfg["seed"])
    frame.to_csv(paths.processed / "analysis_frame.csv", index=False)
    (out_dir / "impact_results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    methods = {"chosen": res}
    for name, alternative in ext["alternatives"].items():
        methods[name] = impact.run_impact(ds, cfeats, alternative, cneeds, cfg["task4"]["min_comments_for_analysis"], cfg["seed"])[0]
    (out_dir / "method_sensitivity.json").write_text(
        json.dumps({k: impact.headline(v) for k, v in methods.items()}, indent=2, default=float), encoding="utf-8")
    return {"extraction": {k: v for k, v in ext.items() if k not in ("features", "alternatives")}, "impact": res}


def run_report(cfg: dict, paths: Paths) -> None:
    from .reporting import report

    report.write_report(cfg, paths)


STAGES = ["demo-data", "prepare", "task1", "task2", "task3", "task4", "check-labels", "report", "all"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Infertility-on-TikTok NLP/LLM pipeline")
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. task3.encoder_epochs=3")
    ap.add_argument("--fast", action="store_true", help="CPU-friendly settings (see FAST_OVERRIDES)")
    ap.add_argument("--models", nargs="*", default=None, help="Task 3 models to run (default: all)")
    ap.add_argument("--llm", action="store_true", help="Task 4: also run few-shot + LoRA LLM extractors")
    ap.add_argument("--scrape", action="store_true", help="Task 1: scrape comments with Apify (needs APIFY_TOKEN)")
    ap.add_argument("--n-videos", type=int, default=1000, help="demo-data: number of synthetic videos")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    cfg = load_config(args.config, (FAST_OVERRIDES if args.fast else []) + args.set)
    paths = resolve_paths(cfg).ensure()
    set_seed(cfg["seed"])
    t0 = time.time()
    order = ["prepare", "task1", "task2", "task3", "task4", "report"] if args.stage == "all" else [args.stage]
    for stage in order:
        log.info("──── stage: %s ────", stage)
        if stage == "demo-data":
            run_demo_data(cfg, paths, args.n_videos)
        elif stage == "prepare":
            run_prepare(cfg, paths)
        elif stage == "task1":
            run_task1(cfg, paths, args.scrape)
        elif stage == "task2":
            run_task2(cfg, paths)
        elif stage == "task3":
            run_task3(cfg, paths, args.models)
        elif stage == "task4":
            run_task4(cfg, paths, args.llm)
        elif stage == "check-labels":
            run_check_labels(cfg, paths)
        elif stage == "report":
            run_report(cfg, paths)
    log.info("Done in %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
