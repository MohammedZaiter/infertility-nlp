"""Shared evaluation: macro-F1, Cohen's kappa, bootstrap confidence intervals, McNemar test."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score, confusion_matrix,
                             f1_score)


@dataclass(frozen=True)
class Scores:
    model: str
    task: str
    n: int
    accuracy: float
    macro_f1: float
    macro_f1_lo: float
    macro_f1_hi: float
    kappa: float

    def as_dict(self) -> dict:
        return asdict(self)


def bootstrap_macro_f1(y_true, y_pred, iterations: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for macro-F1 (resampling test items)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    labels = np.unique(y_true)
    stats = []
    for _ in range(iterations):
        idx = rng.integers(0, len(y_true), len(y_true))
        stats.append(f1_score(y_true[idx], y_pred[idx], labels=labels, average="macro", zero_division=0))
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def score(model: str, task: str, y_true, y_pred, iterations: int = 1000, seed: int = 0) -> Scores:
    y_true, y_pred = list(map(str, y_true)), list(map(str, y_pred))
    labels = sorted(set(y_true))
    lo, hi = bootstrap_macro_f1(y_true, y_pred, iterations, seed)
    return Scores(
        model=model, task=task, n=len(y_true),
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        macro_f1_lo=lo, macro_f1_hi=hi,
        kappa=float(cohen_kappa_score(y_true, y_pred)) if len(set(y_true) | set(y_pred)) > 1 else float("nan"),
    )


def per_class_report(y_true, y_pred) -> pd.DataFrame:
    rep = classification_report(list(map(str, y_true)), list(map(str, y_pred)), output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T.rename_axis("label").reset_index()


def confusion(y_true, y_pred, labels: list[str] | None = None) -> pd.DataFrame:
    labels = labels or sorted(set(map(str, y_true)) | set(map(str, y_pred)))
    cm = confusion_matrix(list(map(str, y_true)), list(map(str, y_pred)), labels=labels)
    return pd.DataFrame(cm, index=pd.Index(labels, name="gold"), columns=pd.Index(labels, name="pred"))


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test: does model B fix significantly more items than it breaks vs model A?"""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_right, b_right = pred_a == y_true, pred_b == y_true
    b_only, a_only = int((b_right & ~a_right).sum()), int((a_right & ~b_right).sum())
    n = a_only + b_only
    p = 1.0 if n == 0 else float(binomtest(b_only, n, 0.5).pvalue)
    return {"b_fixes": b_only, "b_breaks": a_only, "p_value": p}


def multilabel_scores(model: str, task: str, gold: pd.DataFrame, pred: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """Per-label F1 and kappa for multi-label targets (binary columns named after labels)."""
    rows = []
    for label in labels:
        g, p = gold[label].astype(int).to_numpy(), pred[label].astype(int).to_numpy()
        rows.append({
            "model": model, "task": task, "label": label, "support": int(g.sum()),
            "f1": float(f1_score(g, p, zero_division=0)),
            "kappa": float(cohen_kappa_score(g, p)) if len(set(g) | set(p)) > 1 else float("nan"),
        })
    df = pd.DataFrame(rows)
    macro = {"model": model, "task": task, "label": "MACRO", "support": int(df["support"].sum()),
             "f1": float(df["f1"].mean()), "kappa": float(df["kappa"].mean())}
    return pd.concat([df, pd.DataFrame([macro])], ignore_index=True)
