"""Impact analysis on the extracted features.

Q1 Supportiveness vs need type      — do emotional-support videos attract more supportive audiences than
                                       cognitive/educational ones?
Q2 Misinformation reach             — does misleading content get more engagement than accurate content?
Q3 Presenter credibility gap        — do doctors and patients get different reception for the same need type?
Q4 Unmet-need map                   — needs voiced in comments but under-addressed by creators.

Each question gets: a descriptive contrast with an effect size (Cliff's delta) and bootstrap CI, a
non-parametric test, and an adjusted regression with HC3 robust errors. Primary p-values are corrected
with Benjamini–Hochberg. Videos with fewer than ``min_comments`` comments are excluded from audience
outcomes because their sentiment shares are too noisy.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

log = logging.getLogger(__name__)
NEEDS = ["behavioural", "relational", "emotional", "cognitive"]


def cliffs_delta(a, b) -> float:
    """P(a > b) - P(a < b); |d| < .147 negligible, < .33 small, < .474 medium, else large."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    gt = (a[:, None] > b[None, :]).sum()
    lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (len(a) * len(b)))


def boot_diff(a, b, iterations: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    diffs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(iterations)]
    return float(a.mean() - b.mean()), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def contrast(df: pd.DataFrame, outcome: str, mask_a, mask_b, name_a: str, name_b: str, seed: int) -> dict:
    a, b = df.loc[mask_a, outcome].dropna(), df.loc[mask_b, outcome].dropna()
    if len(a) < 5 or len(b) < 5:
        return {"outcome": outcome, "group_a": name_a, "group_b": name_b, "n_a": len(a), "n_b": len(b),
                "note": "too few videos for a contrast"}
    diff, lo, hi = boot_diff(a, b, seed=seed)
    return {"outcome": outcome, "group_a": name_a, "group_b": name_b, "n_a": len(a), "n_b": len(b),
            "mean_a": float(a.mean()), "mean_b": float(b.mean()), "median_a": float(a.median()),
            "median_b": float(b.median()), "mean_diff": diff, "diff_ci_lo": lo, "diff_ci_hi": hi,
            "cliffs_delta": cliffs_delta(a, b), "mannwhitney_p": float(mannwhitneyu(a, b).pvalue)}


def without_perfect_leverage(df: pd.DataFrame, formula: str) -> pd.DataFrame:
    """Drop rows the model fits exactly, such as the only video in a language.

    They do not change any other coefficient, but HC3 divides by (1 - leverage), so they make the p-values depend on
    rounding: the same data gave p = 0.0006 on one computer and 1.0 on another.
    """
    while len(df):
        fit = smf.ols(formula, data=df).fit()
        alone = fit.get_influence().hat_matrix_diag > 1 - 1e-8
        if not alone.any():
            break
        df = df.loc[fit.model.data.row_labels[~alone]]
    return df


def ols(df: pd.DataFrame, formula: str, term: str) -> dict:
    try:
        fit = smf.ols(formula, data=without_perfect_leverage(df, formula)).fit(cov_type="HC3")
    except Exception as exc:  # singular designs on tiny subsets
        return {"formula": formula, "term": term, "error": str(exc)}
    matched = [t for t in fit.params.index if t == term or t.startswith(term)]
    if not matched:
        return {"formula": formula, "term": term, "error": "term not in model"}
    t = matched[0]
    ci = fit.conf_int().loc[t]
    return {"formula": formula, "term": t, "coef": float(fit.params[t]), "ci_lo": float(ci[0]), "ci_hi": float(ci[1]),
            "p": float(fit.pvalues[t]), "n": int(fit.nobs), "r2": float(fit.rsquared)}


def build_frame(videos: pd.DataFrame, comment_feats: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    df = videos.merge(comment_feats, on="post_id", how="left").merge(features, on="post_id", how="left",
                                                                    suffixes=("", "_feat"))
    df["log_views"] = np.log1p(df["views"].astype(float))
    interactions = df[["likes", "comments", "shares"]].astype(float).sum(axis=1)
    df["engagement_rate"] = interactions / df["views"].astype(float).clip(lower=1)
    df["misleading"] = (df["claim_credibility"] == "misleading").astype(int)
    for n in NEEDS:
        df[f"need_{n}"] = pd.to_numeric(df[f"need_{n}"], errors="coerce").fillna(0).astype(int)
    if "language" not in df:
        df["language"] = "und"
    return df


def q1_support_vs_need(df: pd.DataFrame, min_comments: int, seed: int) -> dict:
    d = df[df["n_comments"] >= min_comments]
    emo = (d["need_emotional"] == 1) & (d["need_cognitive"] == 0)
    cog = (d["need_cognitive"] == 1) & (d["need_emotional"] == 0)
    return {
        "question": "Do emotional-support videos attract more supportive audiences than cognitive/educational ones?",
        "contrast": contrast(d, "net_support", emo, cog, "emotional (not cognitive)", "cognitive (not emotional)", seed),
        "contrast_share_negative": contrast(d, "share_negative", emo, cog, "emotional", "cognitive", seed),
        "regression": ols(d, "net_support ~ need_emotional + need_cognitive + need_behavioural + need_relational"
                             " + C(presenter_type) + log_views + C(language)", "need_emotional"),
        "regression_cognitive": ols(d, "net_support ~ need_emotional + need_cognitive + need_behavioural + "
                                       "need_relational + C(presenter_type) + log_views + C(language)", "need_cognitive"),
    }


def q2_misinformation_reach(df: pd.DataFrame, min_comments: int, seed: int) -> dict:
    d = df[df["claim_credibility"].isin(["misleading", "accurate"])]
    mis, acc = d["claim_credibility"] == "misleading", d["claim_credibility"] == "accurate"
    dc = d[d["n_comments"] >= min_comments]
    return {
        "question": "Does lower-quality (misleading) content get more engagement than accurate content?",
        "n_misleading": int(mis.sum()), "n_accurate": int(acc.sum()),
        "contrast_log_views": contrast(d, "log_views", mis, acc, "misleading", "accurate", seed),
        "contrast_engagement_rate": contrast(d, "engagement_rate", mis, acc, "misleading", "accurate", seed),
        "contrast_share_negative": contrast(dc, "share_negative", dc["claim_credibility"] == "misleading",
                                            dc["claim_credibility"] == "accurate", "misleading", "accurate", seed),
        "regression_log_views": ols(d, "log_views ~ misleading + C(content_type) + C(presenter_type) + C(language)",
                                    "misleading"),
        "regression_engagement": ols(d, "engagement_rate ~ misleading + C(content_type) + C(presenter_type)",
                                     "misleading"),
    }


def q3_presenter_gap(df: pd.DataFrame, min_comments: int, seed: int) -> dict:
    d = df[(df["n_comments"] >= min_comments) & df["presenter_type"].isin(["doctor", "patient"])].copy()
    d["is_doctor"] = (d["presenter_type"] == "doctor").astype(int)
    out = {"question": "Do doctors and patients get measurably different reception for the same need type?",
           "by_need": {}}
    for need in NEEDS:
        sub = d[d[f"need_{need}"] == 1]
        out["by_need"][need] = contrast(sub, "net_support", sub["is_doctor"] == 1, sub["is_doctor"] == 0,
                                        "doctor", "patient", seed)
    out["interaction_cognitive"] = ols(d, "net_support ~ is_doctor * need_cognitive + log_views + C(language)",
                                       "is_doctor:need_cognitive")
    # Doctors here speak mostly Arabic and patients English, so pooling alone could show a language effect.
    out["overall"] = contrast(d, "net_support", d["is_doctor"] == 1, d["is_doctor"] == 0, "doctor", "patient", seed)
    out["by_language"] = {
        lang: contrast(g, "net_support", g["is_doctor"] == 1, g["is_doctor"] == 0, "doctor", "patient", seed)
        for lang, g in d.groupby("language") if len(g) >= 10}
    out["adjusted_doctor"] = ols(d, "net_support ~ is_doctor + need_cognitive + need_emotional + log_views + C(language)",
                                 "is_doctor")
    return out


def q4_unmet_needs(df: pd.DataFrame, cneeds: pd.DataFrame, seed: int, iterations: int = 2000) -> dict:
    """Comment-side expression rate vs creator-side coverage rate per need, with video-level bootstrap."""
    rng = np.random.default_rng(seed)
    per_video = cneeds.groupby("post_id")[[f"cneed_{n}" for n in NEEDS]].agg(["sum", "count"])
    videos = df.set_index("post_id")
    ids = videos.index.to_numpy()
    rows = []
    for need in NEEDS:
        s = per_video[(f"cneed_{need}", "sum")].reindex(ids).fillna(0).to_numpy()
        c = per_video[(f"cneed_{need}", "count")].reindex(ids).fillna(0).to_numpy()
        v = videos[f"need_{need}"].to_numpy()
        expressed = s.sum() / max(c.sum(), 1)
        addressed = v.mean()
        boots = []
        for _ in range(iterations):
            i = rng.integers(0, len(ids), len(ids))
            boots.append((s[i].sum() / max(c[i].sum(), 1)) / max(v[i].mean(), 1e-9))
        rows.append({"need": need, "comment_expression_rate": float(expressed),
                     "creator_coverage_rate": float(addressed),
                     "expression_share_of_need_comments": float(s.sum()),
                     "gap_ratio": float(expressed / max(addressed, 1e-9)),
                     "gap_ratio_ci_lo": float(np.quantile(boots, 0.025)),
                     "gap_ratio_ci_hi": float(np.quantile(boots, 0.975))})
    table = pd.DataFrame(rows)
    total_need_comments = table["expression_share_of_need_comments"].sum()
    table["share_of_need_comments"] = table["expression_share_of_need_comments"] / max(total_need_comments, 1)
    table["share_of_creator_coverage"] = table["creator_coverage_rate"] / table["creator_coverage_rate"].sum()
    table["relative_gap"] = table["share_of_need_comments"] / table["share_of_creator_coverage"]
    return {"question": "Which needs are highly expressed in comments but under-addressed by creators?",
            "table": table.drop(columns="expression_share_of_need_comments").to_dict(orient="records"),
            "most_under_addressed": table.sort_values("relative_gap", ascending=False)["need"].iloc[0]}


def run_impact(videos: pd.DataFrame, comment_feats: pd.DataFrame, features: pd.DataFrame, cneeds: pd.DataFrame,
               min_comments: int, seed: int) -> tuple[dict, pd.DataFrame]:
    df = build_frame(videos, comment_feats, features)
    res = {"n_videos": len(df), "n_videos_with_min_comments": int((df["n_comments"] >= min_comments).sum()),
           "q1": q1_support_vs_need(df, min_comments, seed), "q2": q2_misinformation_reach(df, min_comments, seed),
           "q3": q3_presenter_gap(df, min_comments, seed), "q4": q4_unmet_needs(df, cneeds, seed)}
    primary = {
        "q1_net_support_emotional_vs_cognitive": res["q1"]["contrast"].get("mannwhitney_p"),
        "q1_regression_need_emotional": res["q1"]["regression"].get("p"),
        "q2_log_views_misleading": res["q2"]["contrast_log_views"].get("mannwhitney_p"),
        "q2_regression_log_views": res["q2"]["regression_log_views"].get("p"),
        "q3_doctor_vs_patient_cognitive": res["q3"]["by_need"]["cognitive"].get("mannwhitney_p"),
        "q3_interaction": res["q3"]["interaction_cognitive"].get("p"),
        "q3_doctor_adjusted_for_language": res["q3"]["adjusted_doctor"].get("p"),
    }
    valid = {k: v for k, v in primary.items() if v is not None and not np.isnan(v)}
    if valid:
        reject, adj, _, _ = multipletests(list(valid.values()), alpha=0.05, method="fdr_bh")
        res["multiple_testing"] = {k: {"p": p, "p_bh": float(a), "significant_bh_0.05": bool(r)}
                                   for (k, p), a, r in zip(valid.items(), adj, reject)}
    return res, df


def headline(res: dict) -> dict:
    """The main number of each question, to compare runs that use different feature extractors."""
    return {"q1_difference": res["q1"]["contrast"].get("mean_diff"), "q1_p": res["q1"]["contrast"].get("mannwhitney_p"),
            "q1_adjusted": res["q1"]["regression"].get("coef"), "q1_adjusted_p": res["q1"]["regression"].get("p"),
            "q2_n_misleading": res["q2"]["n_misleading"], "q2_adjusted_p": res["q2"]["regression_log_views"].get("p"),
            "q3_adjusted": res["q3"]["adjusted_doctor"].get("coef"), "q3_adjusted_p": res["q3"]["adjusted_doctor"].get("p"),
            "q4_relative_gap": {r["need"]: r["relative_gap"] for r in res["q4"]["table"]}}
