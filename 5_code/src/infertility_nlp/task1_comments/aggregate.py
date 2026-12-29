"""Per-video audience features from per-comment sentiment (inputs to Task 4)."""
from __future__ import annotations

import pandas as pd


def reply_depths(comments: pd.DataFrame) -> pd.Series:
    """Depth of each comment in its thread: top-level = 0, reply = 1, reply-to-reply = 2 ..."""
    parent = dict(zip(comments["comment_id"].astype(str), comments["parent_id"].fillna("").astype(str)))
    cache: dict[str, int] = {}

    def depth(cid: str) -> int:
        path: list[str] = []
        node = cid
        while node not in cache:
            path.append(node)
            p = parent.get(node, "")
            if not p or p not in parent or p in path:
                # Thread root (depth 0) or a reply whose parent was not scraped (depth 1); also breaks cycles.
                cache[node] = 1 if p and p not in parent else 0
                path.pop()
                break
            node = p
        d = cache[node]
        for n in reversed(path):
            d += 1
            cache[n] = d
        return cache[cid]

    return comments["comment_id"].astype(str).map(depth)


def video_features(comments: pd.DataFrame, all_post_ids: list[str] | None = None) -> pd.DataFrame:
    """Shares of positive/negative/neutral/unclear, net supportiveness, volume and reply depth per video.

    net_support = (positive - negative) / (number of *clear* comments), in [-1, 1].
    """
    df = comments.copy()
    df["depth"] = reply_depths(df)
    df["is_reply"] = df["depth"] > 0
    counts = pd.crosstab(df["post_id"], df["sentiment"]).reindex(columns=["positive", "neutral", "negative", "unclear"],
                                                                 fill_value=0)
    n = counts.sum(axis=1)
    clear = n - counts["unclear"]
    feats = pd.DataFrame({
        "n_comments": n,
        "share_positive": counts["positive"] / n,
        "share_negative": counts["negative"] / n,
        "share_neutral": counts["neutral"] / n,
        "share_unclear": counts["unclear"] / n,
        "net_support": (counts["positive"] - counts["negative"]) / clear.where(clear > 0),
    })
    depth = df.groupby("post_id").agg(max_reply_depth=("depth", "max"), mean_reply_depth=("depth", "mean"),
                                      reply_share=("is_reply", "mean"), comment_likes=("likes", lambda s: pd.to_numeric(s, errors="coerce").sum()))
    if "reply_count" in df:  # TikTok reports how many replies each comment got, even when they were not scraped
        replies = pd.to_numeric(df["reply_count"], errors="coerce").fillna(0).groupby(df["post_id"]).agg(["sum", "mean"])
        depth["replies_received"], depth["mean_replies_per_comment"] = replies["sum"], replies["mean"]
        depth["max_reply_depth"] = depth["max_reply_depth"].where(
            (depth["max_reply_depth"] > 0) | (replies["sum"] == 0), 1)
    feats = feats.join(depth).reset_index().rename(columns={"index": "post_id"})
    if all_post_ids is not None:  # videos with zero comments still get a row (volume = 0)
        feats = pd.DataFrame({"post_id": all_post_ids}).merge(feats, on="post_id", how="left")
        feats["n_comments"] = feats["n_comments"].fillna(0).astype(int)
    return feats
