"""Fixed, stratified train / validation / test split, created once and persisted.

The split file is the contract for every model: nothing is ever tuned on ``test``.
All videos of one creator go to the same part. Otherwise a model could recognise a creator's bio or style
instead of learning the label, and the test score would be too high.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

log = logging.getLogger(__name__)

CANDIDATE_SPLITS = 300  # grouped splits tried; the one with the best label balance is kept


def creator_groups(df: pd.DataFrame) -> pd.Series:
    """One group per creator; a video with an unknown creator is its own group."""
    own = "video:" + df["post_id"].astype(str)
    if "author_id" not in df.columns:
        return own
    author = df["author_id"].fillna("").astype(str).str.strip()
    return author.where(author != "", own)


def _stratify_or_none(labels: pd.Series) -> pd.Series | None:
    """Stratify only when every class has at least 2 members (sklearn requirement)."""
    counts = labels.value_counts()
    return labels if (counts >= 2).all() else None


def _holdout(ids: pd.DataFrame, stratify_on: str, size: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rest, held out) with no creator in both and label counts as close to ``size`` as possible."""
    if ids["group"].is_unique:
        return tuple(train_test_split(ids, test_size=size, random_state=seed,
                                      stratify=_stratify_or_none(ids[stratify_on])))
    totals = ids[stratify_on].value_counts()

    def imbalance(held: pd.DataFrame) -> float:
        counts = held[stratify_on].value_counts().reindex(totals.index, fill_value=0)
        return float((counts / totals - size).abs().mean() + abs(len(held) / len(ids) - size))

    candidates = GroupShuffleSplit(CANDIDATE_SPLITS, test_size=size, random_state=seed).split(ids, groups=ids["group"])
    rest, held = min(candidates, key=lambda c: imbalance(ids.iloc[c[1]]))
    return ids.iloc[rest], ids.iloc[held]


def make_splits(df: pd.DataFrame, stratify_on: str, test_size: float, val_size: float, seed: int) -> pd.DataFrame:
    if not 0 < test_size < 1 or not 0 < val_size < 1 or test_size + val_size >= 1:
        raise ValueError("test_size and val_size must be in (0, 1) and sum to < 1")
    ids = df[["post_id", stratify_on]].assign(group=creator_groups(df))
    train_val, test = _holdout(ids, stratify_on, test_size, seed)
    train, val = _holdout(train_val, stratify_on, val_size / (1 - test_size), seed)
    parts = [train.assign(split="train"), val.assign(split="val"), test.assign(split="test")]
    return pd.concat(parts)[["post_id", "split"]].reset_index(drop=True)


def load_or_create_splits(df: pd.DataFrame, path: Path, stratify_on: str, test_size: float,
                          val_size: float, seed: int) -> pd.DataFrame:
    """Reuse the persisted split if it covers the data; otherwise create and save one."""
    if path.exists():
        splits = pd.read_csv(path, dtype=str)
        if set(df["post_id"]) <= set(splits["post_id"]):
            return splits
        log.warning("Existing split %s does not cover all post ids; regenerating", path)
    splits = make_splits(df, stratify_on, test_size, val_size, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(path, index=False)
    log.info("Saved split to %s: %s", path, splits["split"].value_counts().to_dict())
    return splits


def attach_splits(df: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    out = df.drop(columns=["split"], errors="ignore").merge(splits, on="post_id", how="left")
    if out["split"].isna().any():
        raise ValueError("Some post ids have no split assignment")
    return out
