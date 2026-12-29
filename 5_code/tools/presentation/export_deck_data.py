"""Collect the numbers the presentation shows from a finished run into one JSON file.

Usage: python tools/presentation/export_deck_data.py <project folder> <speech_gate.csv> <out.json>
"""
import json
import sys
from pathlib import Path

import pandas as pd

MIN_COMMENTS = 5
root, gate_csv, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
frame = pd.read_csv(root / "data/processed/analysis_frame.csv", dtype={"post_id": str})
scores = pd.read_csv(root / "outputs/task3/scores.csv")
gate = pd.read_csv(gate_csv)
comments = pd.read_csv(root / "data/processed/comments_classified.csv")
overall = scores[scores["subset"].isna()]
transcripts = pd.read_csv(root / "data/processed/transcripts.csv")


def confusion(name: str) -> dict:
    cm = pd.read_csv(root / f"outputs/task3/confusion_{name}.csv", index_col=0)
    return {"labels": cm.columns.tolist(), "rows": cm.to_numpy().tolist()}


shares = frame.groupby("content_type")[["share_positive", "share_neutral", "share_negative"]].mean()
data = {
    "n_videos": len(frame), "n_comments": len(comments),
    "content": frame["content_type"].value_counts().to_dict(),
    "presenter": frame["presenter_type"].value_counts().to_dict(),
    "language": frame["language"].value_counts().to_dict(),
    "split": frame["split"].value_counts().to_dict(),
    "creators": frame.groupby("split")["author_id"].nunique().to_dict(),
    "scores": {t: g.set_index("model")[["n", "accuracy", "macro_f1", "macro_f1_lo", "macro_f1_hi", "kappa"]]
               .to_dict("index") for t, g in overall.groupby("task")},
    "sentiment": shares.round(4).to_dict("index"),
    "sentiment_lang": pd.crosstab(comments["language"], comments["sentiment"], normalize="index").round(4).to_dict("index"),
    "gate": {"n": len(gate), "speech": int((gate["speech_ratio"] >= 0.2).sum()), "minutes": float(gate["seconds"].sum() / 60)},
    "transcripts": {"flagged": int(transcripts["needs_manual_check"].sum()), "ar": int((transcripts["language"] == "ar").sum()),
                    "en": int((transcripts["language"] == "en").sum())},
    "confusion_presenter": confusion("presenter_type_llm_lora"),
    "task4": pd.read_csv(root / "outputs/task4/extractor_scores.csv").query("label == 'MACRO'")
               .pivot(index="target", columns="model", values="f1").round(4).to_dict("index"),
    "gap_check": json.loads((root / "outputs/task1/gap_check.json").read_text(encoding="utf-8")),
    "sentiment_check": json.loads((root / "outputs/task1/task1_summary.json").read_text(encoding="utf-8"))["agreement_by_language"],
    "second_reading": json.loads((root / "outputs/task3/second_reading.json").read_text(encoding="utf-8"))["tasks"],
    "impact": json.loads((root / "outputs/task4/impact_results.json").read_text(encoding="utf-8")),
}


def without_nan(value):
    """JSON has no NaN, so missing numbers become null."""
    if isinstance(value, dict):
        return {k: without_nan(v) for k, v in value.items()}
    if isinstance(value, list):
        return [without_nan(v) for v in value]
    return None if isinstance(value, float) and value != value else value


out.write_text(json.dumps(without_nan(data), indent=1, allow_nan=False), encoding="utf-8")
print("written", out)
