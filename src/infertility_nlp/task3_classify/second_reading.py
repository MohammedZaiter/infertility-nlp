"""Compare the reference labels with a second, independent reading of the same videos.

The second reading never replaces the labels the models were trained on. It shows how stable the reference labels are
and whether the ranking of the models depends on who (or what) made them.
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from ..evaluation import score

TASKS = ("content_type", "presenter_type")
SKIP = "skip"


def compare(dataset: pd.DataFrame, second: pd.DataFrame, predictions: dict[str, pd.DataFrame],
            iterations: int = 1000, seed: int = 0) -> dict:
    """Agreement per task (all, and test videos only) and the saved test predictions scored on the second reading."""
    usable = second[second["content_type"] != SKIP]
    both = dataset.merge(usable[["post_id", *TASKS]], on="post_id", suffixes=("", "_second"))
    result: dict = {"label_source": second["label_source"].value_counts().to_dict(), "n_read": len(second),
                    "n_skipped": len(second) - len(usable), "tasks": {}}
    for task in TASKS:
        entry = {}
        for part, d in (("all", both), ("test", both[both["split"] == "test"])):
            a, b = d[task].astype(str), d[f"{task}_second"].astype(str)
            entry[part] = {"n": len(d), "same": int((a == b).sum()), "agreement": float((a == b).mean()),
                           "kappa": float(cohen_kappa_score(a, b))}
        preds = predictions[task].merge(usable[["post_id", task]].rename(columns={task: "second"}), on="post_id")
        models = [c for c in preds.columns if c not in ("post_id", "language", "gold", "second")]
        entry["models"] = [{**score(m, task, preds["second"], preds[m], iterations, seed).as_dict(),
                            "macro_f1_first": score(m, task, preds["gold"], preds[m], 1, seed).macro_f1} for m in models]
        result["tasks"][task] = entry
    return result
