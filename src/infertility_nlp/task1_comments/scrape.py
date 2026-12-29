"""Collect TikTok comment threads for the assigned Post IDs with the Apify TikTok Comments Scraper.

The token is read from the ``APIFY_TOKEN`` environment variable only — never from config or code.
Raw handles are pseudonymised before anything touches disk.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pandas as pd

from ..data.ethics import mask_pii, pseudonymise

log = logging.getLogger(__name__)

COMMENT_COLUMNS = ["post_id", "comment_id", "parent_id", "author_hash", "text", "likes", "reply_count", "created_at"]


def post_url(post_id: str, author: str | None = None) -> str:
    """TikTok resolves /video/<id> without the real handle, so a placeholder user is fine."""
    return f"https://www.tiktok.com/@{author or 'i'}/video/{post_id}"


def _first(item: dict, *keys: str, default=""):
    for key in keys:
        if key in item and item[key] not in (None, ""):
            return item[key]
    return default


def _post_id_from_url(url: str) -> str:
    tail = str(url).rstrip("/").split("/video/")[-1]
    return tail.split("?")[0]


def normalise_items(items: list[dict]) -> pd.DataFrame:
    """Map Apify comment items onto the pipeline schema (tolerant of field-name drift)."""
    rows = []
    for it in items:
        pid = _first(it, "postId", "awemeId", "aweme_id")
        if not pid:
            pid = _post_id_from_url(_first(it, "videoWebUrl", "postUrl", "submittedVideoUrl"))
        rows.append({
            "post_id": str(pid),
            "comment_id": str(_first(it, "cid", "id", "commentId")),
            "parent_id": str(_first(it, "repliesToId", "replyToId", "parentId", default="")),
            "author_hash": pseudonymise(_first(it, "uniqueId", "uid", "username", "author")),
            "text": mask_pii(_first(it, "text", "comment")),
            "likes": int(_first(it, "diggCount", "likes", default=0) or 0),
            "reply_count": int(_first(it, "replyCommentTotal", "replyCount", default=0) or 0),
            "created_at": str(_first(it, "createTimeISO", "createTime", default="")),
        })
    df = pd.DataFrame(rows, columns=COMMENT_COLUMNS)
    return df.drop_duplicates("comment_id").reset_index(drop=True)


def _dataset_id(run) -> str:
    """apify-client 1.x/2.x returns a dict, 3.x a typed object."""
    if run is None:
        raise RuntimeError("Apify returned no run: check your token and remaining credit")
    return run["defaultDatasetId"] if isinstance(run, dict) else run.default_dataset_id


def collect_comments(post_ids: list[str], out_path: Path, actor: str, comments_per_post: int,
                     max_replies: int, batch_size: int = 50, max_retries: int = 3) -> pd.DataFrame:
    """Run the Apify actor in batches; resumable (already-scraped post ids are skipped)."""
    token = os.environ.get("APIFY_TOKEN")
    if not token:
        raise RuntimeError("Set the APIFY_TOKEN environment variable to scrape comments (see README).")
    try:
        from apify_client import ApifyClient
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("pip install apify-client to scrape comments") from exc

    existing = pd.read_csv(out_path, dtype=str) if out_path.exists() else pd.DataFrame(columns=COMMENT_COLUMNS)
    todo = [p for p in post_ids if p not in set(existing["post_id"])]
    log.info("Scraping comments for %d posts (%d already done)", len(todo), len(post_ids) - len(todo))
    client = ApifyClient(token)
    frames = [existing]
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        run_input = {"postURLs": [post_url(p) for p in batch], "commentsPerPost": comments_per_post,
                     "maxRepliesPerComment": max_replies}
        for attempt in range(1, max_retries + 1):
            try:
                run = client.actor(actor).call(run_input=run_input)
                break
            except Exception as exc:  # network / actor errors: back off and retry
                log.warning("Apify batch %d failed (attempt %d/%d): %s", start, attempt, max_retries, exc)
                if attempt == max_retries:
                    raise
                time.sleep(2 ** attempt)
        # outside the retry loop: a finished run is already billed, so never start it again
        items = list(client.dataset(_dataset_id(run)).iterate_items())
        frames.append(normalise_items(items))
        merged = pd.concat(frames, ignore_index=True).drop_duplicates("comment_id")
        merged.to_csv(out_path, index=False)  # checkpoint after every batch
    return pd.read_csv(out_path, dtype=str) if out_path.exists() else existing
