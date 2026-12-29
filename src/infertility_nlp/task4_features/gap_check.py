"""Does the doctor-patient gap in comment support survive when the sentiment model is replaced by reference labels?

The sentiment model reads many plain questions as negative, which could create the gap on its own. This compares the gap
on the same labelled comments, once with the model's labels and once with the reference labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

POINTS = {"positive": 1.0, "negative": -1.0}


def _gap(frame: pd.DataFrame, column: str) -> float:
    means = frame.groupby("presenter_type")[column].mean()
    return float(means.get("doctor", np.nan) - means.get("patient", np.nan))


def compare_gap(sheet: pd.DataFrame, comments: pd.DataFrame, dataset: pd.DataFrame, iterations: int = 1000,
                seed: int = 0) -> dict:
    """Mean support per comment, doctors minus patients; ranges resample whole videos."""
    labelled = sheet[sheet["manual_label"].fillna("").astype(str).str.strip() != ""]
    d = (labelled[["comment_id", "post_id", "manual_label"]]
         .merge(comments[["comment_id", "sentiment"]], on="comment_id")
         .merge(dataset[["post_id", "presenter_type"]], on="post_id"))
    d = d[d["presenter_type"].isin(["doctor", "patient"])]
    d = d.assign(reference=d["manual_label"].map(POINTS).fillna(0.0), model=d["sentiment"].map(POINTS).fillna(0.0))
    result = {"n_doctor": int((d["presenter_type"] == "doctor").sum()),
              "n_patient": int((d["presenter_type"] == "patient").sum())}
    if not result["n_doctor"] or not result["n_patient"]:
        return result
    videos = [g for _, g in d.groupby("post_id")]
    rng = np.random.default_rng(seed)
    draws = [pd.concat([videos[i] for i in rng.integers(0, len(videos), len(videos))]) for _ in range(iterations)]
    for column in ("model", "reference"):
        lo, hi = np.nanpercentile([_gap(x, column) for x in draws], [2.5, 97.5])
        result[column] = {"gap": _gap(d, column), "ci_lo": float(lo), "ci_hi": float(hi)}
    return result
