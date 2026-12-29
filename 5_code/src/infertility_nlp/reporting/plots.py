"""Publication-style figures (matplotlib, colour-blind-safe Okabe–Ito palette)."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

log = logging.getLogger(__name__)
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.titleweight": "bold"})
SYNTH_NOTE = "SYNTHETIC DEMO DATA — not research findings"


def _finish(fig, path: Path, synthetic: bool) -> Path:
    if synthetic:
        fig.text(0.99, 0.01, SYNTH_NOTE, ha="right", va="bottom", fontsize=7, color="#D55E00")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def model_comparison(scores: pd.DataFrame, out: Path, synthetic: bool) -> Path:
    s = scores[scores["subset"].isna()] if "subset" in scores else scores
    tasks = list(s["task"].unique())
    fig, axes = plt.subplots(1, len(tasks), figsize=(5.2 * len(tasks), 3.6), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        d = s[s["task"] == task].sort_values("macro_f1")
        err = np.vstack([d["macro_f1"] - d["macro_f1_lo"], d["macro_f1_hi"] - d["macro_f1"]])
        colors = [PALETTE[3] if m.startswith(("majority", "keyword", "llm_fewshot")) else PALETTE[0] for m in d["model"]]
        ax.barh(d["model"], d["macro_f1"], xerr=err, color=colors, capsize=3)
        for y, (v, high) in enumerate(zip(d["macro_f1"], d["macro_f1_hi"])):
            ax.text(max(v, high) + 0.02, y, f"{v:.2f}", va="center", fontsize=8)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Test macro-F1 (95% bootstrap CI)")
        ax.set_title(task.replace("_", " "))
    fig.suptitle("Task 3 — zero-training baselines (orange) vs trained models (blue)", fontsize=10)
    return _finish(fig, out / "task3_model_comparison.png", synthetic)


def confusion_heatmap(cm: pd.DataFrame, title: str, path: Path, synthetic: bool) -> Path:
    norm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cm.columns)), [c.replace("_", " ") for c in cm.columns], fontsize=7, rotation=35, ha="right")
    ax.set_yticks(range(len(cm.index)), [c.replace("_", " ") for c in cm.index], fontsize=7)
    for i in range(len(cm.index)):
        for j in range(len(cm.columns)):
            ax.text(j, i, int(cm.values[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if norm.values[i, j] > 0.6 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("reference label")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised")
    return _finish(fig, path, synthetic)


def sentiment_by_content(frame: pd.DataFrame, out: Path, synthetic: bool) -> Path:
    cols = ["share_positive", "share_neutral", "share_negative", "share_unclear"]
    d = frame.dropna(subset=["share_positive"]).groupby("content_type")[cols].mean().sort_values("share_positive")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    left = np.zeros(len(d))
    for c, color in zip(cols, [PALETTE[2], "#BBBBBB", PALETTE[3], "#666666"]):
        ax.barh(d.index.str.replace("_", " "), d[c], left=left, color=color, label=c.replace("share_", ""))
        left += d[c].to_numpy()
    ax.set_xlabel("mean share of comments")
    ax.legend(ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    ax.set_title("Task 1 — comment sentiment by content type", pad=18)
    return _finish(fig, out / "task1_sentiment_by_content.png", synthetic)


def impact_figures(frame: pd.DataFrame, impact: dict, out: Path, min_comments: int, synthetic: bool) -> list[Path]:
    paths = []
    d = frame[frame["n_comments"] >= min_comments].copy()
    groups = {"emotional\n(not cognitive)": (d["need_emotional"] == 1) & (d["need_cognitive"] == 0),
              "cognitive\n(not emotional)": (d["need_cognitive"] == 1) & (d["need_emotional"] == 0)}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    data = [d.loc[m, "net_support"].dropna() for m in groups.values()]
    axes[0].boxplot(data, tick_labels=list(groups), patch_artist=True, boxprops={"facecolor": "#CFE3F2"})
    c = impact["q1"]["contrast"]
    axes[0].set_title(f"Q1 net supportiveness\nΔ={c.get('mean_diff', float('nan')):.2f}, Cliff's d={c.get('cliffs_delta', float('nan')):.2f}")
    axes[0].set_ylabel("net support (pos − neg) / clear comments")

    q2 = frame[frame["claim_credibility"].isin(["accurate", "misleading"])]
    data = [q2.loc[q2["claim_credibility"] == k, "log_views"] for k in ("accurate", "misleading")]
    axes[1].boxplot(data, tick_labels=["accurate", "misleading"], patch_artist=True, boxprops={"facecolor": "#F6DCC2"})
    c = impact["q2"]["contrast_log_views"]
    gap = f"Δlog views={c['mean_diff']:.2f}" if "mean_diff" in c else "too few videos to compare"
    axes[1].set_title(f"Q2 reach by credibility\n{gap}")
    axes[1].set_ylabel("log(1 + views)")

    by = impact["q3"]["by_need"]
    needs = [n for n in by if "mean_a" in by[n]]
    x = np.arange(len(needs))
    axes[2].bar(x - 0.2, [by[n]["mean_a"] for n in needs], 0.4, label="doctor", color=PALETTE[0])
    axes[2].bar(x + 0.2, [by[n]["mean_b"] for n in needs], 0.4, label="patient", color=PALETTE[1])
    axes[2].set_xticks(x, needs)
    axes[2].set_ylabel("mean net support")
    axes[2].legend(frameon=False, fontsize=7)
    axes[2].set_title("Q3 reception: doctor vs patient\nby need addressed")
    paths.append(_finish(fig, out / "task4_impact_q1_q3.png", synthetic))

    table = pd.DataFrame(impact["q4"]["table"])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["share_of_need_comments"], 0.4, label="share of need-expressing comments", color=PALETTE[3])
    ax.bar(x + 0.2, table["share_of_creator_coverage"], 0.4, label="share of creator coverage", color=PALETTE[2])
    for i, g in enumerate(table["relative_gap"]):
        ax.text(i, max(table.loc[i, "share_of_need_comments"], table.loc[i, "share_of_creator_coverage"]) + 0.01,
                f"×{g:.1f}", ha="center", fontsize=8)
    ax.set_xticks(x, table["need"])
    ax.set_ylabel("share")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Q4 unmet-need map (×: comment share / coverage share)")
    paths.append(_finish(fig, out / "task4_unmet_need_map.png", synthetic))
    return paths


def extractor_comparison(scores: pd.DataFrame, out: Path, synthetic: bool) -> Path:
    d = scores[scores["label"] == "MACRO"].pivot_table(index="target", columns="model", values="f1")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    width = 0.8 / max(len(d.columns), 1)
    for i, m in enumerate(d.columns):
        ax.bar(np.arange(len(d)) + i * width, d[m], width, label=m, color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(np.arange(len(d)) + width * (len(d.columns) - 1) / 2, [t.replace("_", "\n") for t in d.index])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("macro-F1 on held-out gold")
    ax.legend(frameon=False, fontsize=7, ncol=len(d.columns))
    ax.set_title("Task 4 — feature extractors vs held-out gold sample")
    return _finish(fig, out / "task4_extractor_comparison.png", synthetic)
