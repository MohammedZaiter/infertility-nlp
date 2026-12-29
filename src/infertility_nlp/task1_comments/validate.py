"""Validate automated sentiment against a ~10% hand-labelled sample before trusting it."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..evaluation import confusion, score

INSTRUCTIONS = (
    "Label each comment on its own as positive / neutral / negative / unclear. Emojis carry sentiment; "
    "sarcasm aimed at the creator is negative; use 'unclear' only for genuinely unreadable comments."
)


def export_sample(classified: pd.DataFrame, path: Path, fraction: float, seed: int) -> pd.DataFrame:
    """Stratified (by predicted label) sample for blind hand-labelling. Model output is NOT in the sheet."""
    n = max(1, int(round(len(classified) * fraction)))
    sample = (classified.groupby("sentiment", group_keys=False)
              .apply(lambda g: g.sample(max(1, int(round(n * len(g) / len(classified)))), random_state=seed))
              .sample(frac=1, random_state=seed))
    sheet = sample[["comment_id", "post_id", "text"]].assign(manual_label="", notes="")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(path, index=False, encoding="utf-8-sig")
    (path.parent / (path.stem + "_INSTRUCTIONS.txt")).write_text(INSTRUCTIONS, encoding="utf-8")
    return sheet


def agreement(labelled_sheet: pd.DataFrame, classified: pd.DataFrame, model_name: str) -> tuple[dict, pd.DataFrame]:
    """Accuracy, macro-F1 and Cohen's kappa between model and manual labels."""
    done = labelled_sheet[labelled_sheet["manual_label"].fillna("").str.strip() != ""]
    if done.empty:
        raise ValueError("The hand-label sheet has no filled 'manual_label' values yet")
    merged = done.merge(classified[["comment_id", "sentiment"]], on="comment_id", how="inner")
    gold = merged["manual_label"].str.strip().str.lower()
    s = score(model_name, "comment_sentiment", gold, merged["sentiment"], iterations=500)
    return s.as_dict(), confusion(gold, merged["sentiment"])
