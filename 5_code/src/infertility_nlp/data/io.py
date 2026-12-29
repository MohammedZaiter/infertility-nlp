"""Load, normalise and validate the team's video metadata and gold labels."""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pandas as pd

from ..task1_comments.text import detect_language
from .ethics import mask_pii, pseudonymise

log = logging.getLogger(__name__)

VIDEO_REQUIRED = ["post_id"]
VIDEO_TEXT = ["caption", "hashtags", "bio", "transcript"]
VIDEO_NUMERIC = ["likes", "comments", "shares", "views"]
GOLD_REQUIRED = ["post_id", "content_type", "presenter_type"]

# Common spellings of the canonical column names seen in Apify exports and annotation sheets.
_ALIASES = {
    "post_id": ["postid", "post id", "id", "video_id", "videoid", "aweme_id"],
    "caption": ["text", "desc", "description", "video_caption"],
    "hashtags": ["hashtag", "tags"],
    "bio": ["author_bio", "signature", "authormeta.signature", "account_description", "creator_bio"],
    "likes": ["diggcount", "digg_count", "like_count", "likes_count"],
    "comments": ["commentcount", "comment_count", "comments_count"],
    "shares": ["sharecount", "share_count", "shares_count"],
    "views": ["playcount", "play_count", "view_count", "views_count"],
    "post_date": ["createtimeiso", "create_time", "date", "posted_at", "createtime"],
    "author_id": ["author", "username", "authormeta.name", "uniqueid", "creator"],
    "content_type": ["content type", "contenttype", "content"],
    "presenter_type": ["presenter type", "presenter", "creator_type", "creator type", "presentertype"],
}


def _canon(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower())


def read_table(path: str | Path) -> pd.DataFrame:
    """Read CSV / XLSX / JSON / JSONL into a DataFrame (post ids kept as strings)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, dtype=str).fillna("")
    if suffix == ".jsonl":
        return pd.DataFrame([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return pd.json_normalize(data if isinstance(data, list) else data.get("items", data))
    raise ValueError(f"Unsupported file type: {path.suffix}")


def normalise_columns(df: pd.DataFrame, column_map: dict | None = None) -> pd.DataFrame:
    """Rename columns to canonical names using an explicit map first, then known aliases."""
    explicit = {k: v for k, v in (column_map or {}).items() if k in df.columns}
    out = df.rename(columns=explicit)
    lookup = {_canon(c): c for c in out.columns}
    renames = {}
    for canonical, aliases in _ALIASES.items():
        if canonical in out.columns:
            continue
        for alias in [canonical, *aliases]:
            if alias in lookup:
                renames[lookup[alias]] = canonical
                break
    return out.rename(columns=renames)


def _clean_post_id(value: object) -> str:
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text  # Excel turns long ids into floats


def _norm_label(value: object) -> str:
    return re.sub(r"[\s/\-]+", "_", str(value).strip().lower())


def load_videos(path: str | Path, column_map: dict | None = None) -> pd.DataFrame:
    df = normalise_columns(read_table(path), column_map)
    missing = [c for c in VIDEO_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"videos file is missing required columns {missing}; found {list(df.columns)}")
    df = df.copy()
    df["post_id"] = df["post_id"].map(_clean_post_id)
    for col in VIDEO_TEXT:
        df[col] = df[col].fillna("").astype(str) if col in df.columns else ""
    for col in VIDEO_NUMERIC:
        if col not in df.columns:
            log.warning("videos file has no '%s' column; filling with 0", col)
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int64")
    if "post_date" in df.columns:
        df["post_date"] = pd.to_datetime(df["post_date"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d")
    if "author_id" in df.columns:  # never keep raw handles
        df["author_id"] = df["author_id"].map(pseudonymise)
    for col in ("caption", "bio", "transcript"):
        df[col] = df[col].map(mask_pii)
    if "language" not in df.columns:
        df["language"] = (df["caption"] + " " + df["transcript"]).map(detect_language)
    dupes = df["post_id"].duplicated().sum()
    if dupes:
        log.warning("Dropping %d duplicated post ids", dupes)
        df = df.drop_duplicates("post_id")
    return df.reset_index(drop=True)


def load_gold(path: str | Path, column_map: dict | None = None) -> pd.DataFrame:
    df = normalise_columns(read_table(path), column_map)
    missing = [c for c in GOLD_REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"gold file is missing required columns {missing}; found {list(df.columns)}")
    df = df.copy()
    df["post_id"] = df["post_id"].map(_clean_post_id)
    for col in ("content_type", "presenter_type"):
        df[col] = df[col].map(_norm_label)
    empty = (df["content_type"] == "") | (df["presenter_type"] == "")
    if empty.any():
        log.warning("Dropping %d gold rows with an empty label", int(empty.sum()))
        df = df[~empty]
    return df.drop_duplicates("post_id").reset_index(drop=True)


def merge_videos_gold(videos: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """Inner-join metadata with gold labels and report coverage."""
    extra = [c for c in gold.columns if c not in videos.columns or c == "post_id"]
    merged = videos.merge(gold[extra], on="post_id", how="inner")
    log.info("Gold coverage: %d / %d videos have gold labels", len(merged), len(videos))
    if merged.empty:
        raise ValueError("No overlap between video post ids and gold post ids — check the id columns")
    return merged


def build_input_text(row: pd.Series, fields: list[str]) -> str:
    """Concatenate the approved text fields with section markers the models can learn from."""
    parts = []
    for field in fields:
        value = str(row.get(field, "") or "").strip()
        if value:
            parts.append(f"[{field.upper()}] {value}")
    return " ".join(parts) if parts else "[EMPTY]"
