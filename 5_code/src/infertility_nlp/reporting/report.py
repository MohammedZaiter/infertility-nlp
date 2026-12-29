"""Assemble outputs/reports/EVALUATION_REPORT.md from every stage's saved results (no re-computation)."""
from __future__ import annotations

import json
import re
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots

log = logging.getLogger(__name__)


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    if df is None or df.empty:
        return "_(no rows)_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("–" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def label_source_lines(ds: pd.DataFrame) -> list[str]:
    """State who made the reference labels, so AI-drafted labels are never presented as expert ones."""
    if "label_source" not in ds:
        return []
    counts = ds["label_source"].value_counts().to_dict()
    lines = [f"- Reference labels made by: {counts}."]
    if counts.get("ai"):
        lines.append(f"- **Limitation:** {counts['ai']} of {len(ds)} reference labels were drafted by an AI model from the "
                     "caption and bio only and were not confirmed by a person. For these, scores measure agreement with "
                     "that AI, not with an expert.")
    return lines


def annotator(source: dict | None) -> str:
    """Words for who labelled a sheet, from its label_source counts. Unknown stays unknown."""
    kinds = {k for k in (source or {}) if k}
    if kinds == {"human"}:
        return "labelled by a person"
    if kinds == {"ai"}:
        return "labelled by an AI model (Claude), not by a person"
    return "labelled partly by AI and partly by a person" if kinds == {"ai", "human"} else "labelled (source not recorded)"


def second_reading_lines(second: dict) -> list[str]:
    """How stable the reference labels are, and what the model scores become on the second reading."""
    if not second:
        return []
    who = "an AI model (Claude), like the first" if set(second["label_source"]) == {"ai"} else str(second["label_source"])
    lines = [f"\n**Second reading of the labels.** {second['n_read']} videos (all test videos and all flagged ones) were read "
             f"again without showing the first label, this time with the transcript. Made by {who}. "
             f"{second['n_skipped']} were left out because their text says too little. This checks consistency. It is "
             "**not** a check by a person.\n"]
    rows = [{"task": t, "videos": part, "n": e[part]["n"], "same label": e[part]["same"], "agreement": e[part]["agreement"],
             "kappa": e[part]["kappa"]} for t, e in second["tasks"].items() for part in ("all", "test")]
    lines.append(md_table(pd.DataFrame(rows)))
    lines.append("\nMacro-F1 of the saved test predictions on both label sets:\n")
    rows = [{"task": t, "model": m["model"], "first labels": m["macro_f1_first"], "second labels": m["macro_f1"]}
            for t, e in second["tasks"].items() for m in e["models"]]
    lines.append(md_table(pd.DataFrame(rows).sort_values(["task", "first labels"], ascending=[True, False])))
    return lines


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def shareable_cues(cues: list[str], videos: pd.DataFrame, min_creators: int = 5) -> list[str]:
    """Keep only word cues used by several creators, so a creator's own name never reaches the report."""
    text = (videos["caption"].fillna("") + " " + videos["bio"].fillna("")).map(
        lambda t: set(re.findall(r"\w+", t.lower())))
    return [c for c in cues if videos.loc[text.map(set(c.split()).issubset), "author_id"].nunique() >= min_creators]


def _fmt_contrast(c: dict) -> str:
    if "mean_diff" not in c:
        return f"{c.get('note', 'n/a')} (n={c.get('n_a', 0)} vs {c.get('n_b', 0)})"
    return (f"{c['group_a']} mean {c['mean_a']:.3f} (n={c['n_a']}) vs {c['group_b']} mean {c['mean_b']:.3f} "
            f"(n={c['n_b']}); Δ = {c['mean_diff']:.3f} [95% CI {c['diff_ci_lo']:.3f}, {c['diff_ci_hi']:.3f}], "
            f"Cliff's δ = {c['cliffs_delta']:.2f}, Mann–Whitney p = {c['mannwhitney_p']:.2g}")


def _fmt_reg(r: dict) -> str:
    if "coef" not in r:
        return f"regression not estimable ({r.get('error', '')})"
    return (f"β({r['term']}) = {r['coef']:.3f} [95% CI {r['ci_lo']:.3f}, {r['ci_hi']:.3f}], p = {r['p']:.2g}, "
            f"n = {r['n']}, HC3 robust SEs")


def write_report(cfg: dict, paths) -> Path:
    figs = paths.figures
    figs.mkdir(parents=True, exist_ok=True)
    ds = pd.read_csv(paths.processed / "dataset.csv", dtype={"post_id": str}, keep_default_na=False)
    synthetic = "is_synthetic" in ds and ds["is_synthetic"].astype(str).str.lower().eq("true").any()
    t1 = _load_json(paths.outputs / "task1" / "task1_summary.json")
    t2 = _load_json(paths.outputs / "task2" / "task2_summary.json")
    t3_info = _load_json(paths.outputs / "task3" / "run_info.json")
    impact = _load_json(paths.outputs / "task4" / "impact_results.json")
    t3_scores_path = paths.outputs / "task3" / "scores.csv"
    t3 = pd.read_csv(t3_scores_path) if t3_scores_path.exists() else pd.DataFrame()
    t4_path = paths.outputs / "task4" / "extractor_scores.csv"
    t4 = pd.read_csv(t4_path) if t4_path.exists() else pd.DataFrame()
    selection = _load_json(paths.outputs / "task4" / "extractor_selection.json")

    L: list[str] = []
    L.append("# Infertility on TikTok — Evaluation Report")
    L.append(f"_Generated {date.today().isoformat()} by `python -m infertility_nlp.pipeline report`._\n")
    if synthetic:
        L.append("> **⚠ SYNTHETIC DEMO RUN.** These numbers come from the generated look-alike dataset, not the "
                 "team's 1,000 videos. They show that the pipeline runs and that the analysis recovers effects "
                 "that were planted on purpose. They are **not research findings**. Re-run on the real data "
                 "(`data/raw/videos.csv`, `data/raw/gold_labels.csv`) to obtain the real report.\n")

    L.append("## 1. Data and split")
    L.append(f"- Videos with gold labels: **{len(ds)}**; split: {ds['split'].value_counts().to_dict()} "
             f"(stratified on `{cfg['split']['stratify_on']}`, fixed in `data/processed/splits.csv`).")
    L.extend(label_source_lines(ds))
    for task in ("content_type", "presenter_type"):
        L.append(f"- `{task}` distribution: {ds[task].value_counts().to_dict()}")
    if "language" in ds:
        L.append(f"- Language: {ds['language'].value_counts().to_dict()}")

    L.append("\n## 2. Task 1 — comment sentiment")
    if t1:
        L.append(f"- Comments classified: **{t1.get('n_comments')}** with backend **{t1.get('backend')}**; "
                 f"languages {t1.get('language_distribution')}.")
        L.append(f"- Label distribution: {t1.get('sentiment_distribution')}")
        if t1.get("agreement"):
            ag = pd.DataFrame(t1["agreement"])[["model", "n", "accuracy", "macro_f1", "macro_f1_lo", "macro_f1_hi", "kappa"]]
            L.append(f"\nAgreement with a ~10% sample of comments (n = {t1.get('validation_n')}), "
                     f"{annotator(t1.get('validation_label_source'))}:\n")
            L.append(md_table(ag))
            if t1.get("agreement_by_language"):
                L.append("\nMain model by language:\n")
                L.append(md_table(pd.DataFrame(t1["agreement_by_language"])[["language", "n", "accuracy", "macro_f1", "kappa"]]))
            L.append("\nVADER is kept only as the weak lexicon baseline required by the spec.")
    cf_path = paths.processed / "video_comment_features.csv"
    if cf_path.exists():
        frame_path = paths.processed / "analysis_frame.csv"
        if frame_path.exists():
            frame = pd.read_csv(frame_path, dtype={"post_id": str})
            L.append(f"\n![sentiment by content]({(Path('..') / 'figures' / plots.sentiment_by_content(frame, figs, synthetic).name).as_posix()})")

    L.append("\n## 3. Task 2 — transcription")
    if t2:
        transcripts = paths.processed / "transcripts.csv"
        if transcripts.exists():
            reasons = pd.read_csv(transcripts, dtype=str).get("check_reason", pd.Series(dtype=str))
            failed = int(reasons.fillna("").str.startswith("error:").sum())
            if failed:
                L.append(f"- **Transcription failed for {failed} of {len(reasons)} files**, so the models below did not "
                         "see what is said in those videos.")
        L.append(f"- Media files processed: {t2.get('n')} (source {t2.get('source')}); speech gate: {t2.get('gate')}.")
        L.append(f"- Flagged for manual check: {t2.get('needs_manual_check')}; hallucination patterns: "
                 f"{t2.get('hallucination_flags')}.")
        if t2.get("source", {}).get("provided"):
            L.append("- No media files were present, so the stage used transcripts supplied with the metadata. "
                     "With media in `data/media/`, the stage runs Silero-VAD gating + Whisper large-v3.")

    L.append("\n## 4. Task 3 — content-type and presenter-type classifiers")
    if not t3.empty:
        overall = t3[t3["subset"].isna()] if "subset" in t3 else t3
        cols = ["task", "model", "n", "accuracy", "macro_f1", "macro_f1_lo", "macro_f1_hi", "kappa"]
        L.append("Test-set results (macro-F1 with 95% bootstrap CI; κ = Cohen's kappa vs the reference labels):\n")
        L.append(md_table(overall[cols].sort_values(["task", "macro_f1"], ascending=[True, False])))
        L.append(f"\n![model comparison]({(Path('..') / 'figures' / plots.model_comparison(t3, figs, synthetic).name).as_posix()})")
        if not overall["model"].str.startswith("llm").any():
            L.append("\n> **Approach B (few-shot vs LoRA/QLoRA LLM) was not run in this execution.** The code path is "
                     "implemented (`llm.py`, `task3_classify/run.py`) and smoke-tested with a tiny model "
                     "(`tests/test_models_tiny.py`); run it with `--models llm_fewshot llm_lora` on a machine that "
                     "can download the base LLM, or in `notebooks/colab_gpu_run.ipynb`.")
        if "subset" in t3 and t3["subset"].notna().any():
            L.append("\nBy language (subsets with ≥ 10 test items):\n")
            L.append(md_table(t3[t3["subset"].notna()][["task", "model", "subset", "n", "macro_f1", "kappa"]]))
        for task, info in t3_info.items():
            best = info.get("best_model")
            L.append(f"\n**{task}** — best model: `{best}` (train/val/test = {info.get('n_train')}/"
                     f"{info.get('n_val')}/{info.get('n_test')}).")
            for name, sig in info.get("significance", {}).items():
                L.append(f"- McNemar {name}: fixes {sig['b_fixes']}, breaks {sig['b_breaks']}, p = {sig['p_value']:.2g}")
            if info.get("encoder_history"):
                hist = pd.DataFrame(info["encoder_history"])
                L.append(f"- Encoder validation macro-F1 by epoch: {', '.join(f'{v:.3f}' for v in hist['val_macro_f1'])}")
            if info.get("lora_loss_first_last"):
                a, b = info["lora_loss_first_last"]
                L.append(f"- LoRA training loss: {a:.3f} → {b:.3f}")
            cm_path = paths.outputs / "task3" / f"confusion_{task}_{best}.csv"
            if cm_path.exists():
                cm = pd.read_csv(cm_path, index_col=0)
                fig = plots.confusion_heatmap(cm, f"{task} — {best}", figs / f"task3_confusion_{task}.png", synthetic)
                L.append(f"\n![confusion {task}]({(Path('..') / 'figures' / fig.name).as_posix()})")
                off = cm.where(~np.eye(len(cm), dtype=bool)).stack().sort_values(ascending=False).head(3)
                L.append("\nMost frequent confusions (gold → predicted): " +
                         "; ".join(f"{g} → {p} ({int(n)})" for (g, p), n in off.items() if n > 0))
            if info.get("tfidf_top_features"):
                creators = pd.read_csv(paths.processed / "dataset.csv", dtype=str)
                feats = {k: ", ".join(shareable_cues(v, creators)[:6]) for k, v in info["tfidf_top_features"].items()}
                L.append("\nMost indicative TF-IDF features per class (sanity check that the model reads sensible cues):\n")
                L.append(md_table(pd.DataFrame(list(feats.items()), columns=["label", "top features"])))

    L.extend(second_reading_lines(_load_json(paths.outputs / "task3" / "second_reading.json")))

    L.append("\n## 5. Task 4 — feature extraction")
    if not t4.empty:
        macro = t4[t4["label"] == "MACRO"][["target", "model", "f1", "kappa", "support"]]
        gold = _load_json(paths.outputs / "task4" / "gold_info.json")
        L.append(f"Reference sample {annotator(gold.get('label_source'))}: {gold.get('n_train', '?')} videos to train, "
                 f"{gold.get('n_test', '?')} held out to test, no creator in both. Macro-F1 and mean κ; needs and emotions are "
                 "averaged over their four labels:\n")
        L.append(md_table(macro.sort_values(["target", "f1"], ascending=[True, False])))
        per_label = t4[t4["label"] != "MACRO"].pivot_table(index=["target", "label", "support"], columns="model", values="f1")
        L.append("\nF1 per label (support = positive test videos):\n")
        L.append(md_table(per_label.reset_index()))
        if not t4["model"].str.startswith("llm").any():
            L.append("\n**No LLM was fine-tuned for Task 4 in this run.** It needs a GPU; the notebook for it is ready.")
        L.append(f"\n![extractors]({(Path('..') / 'figures' / plots.extractor_comparison(t4, figs, synthetic).name).as_posix()})")
        if selection:
            L.append(f"\nRules or supervised, chosen per target by 5-fold CV (10 repeats) on the gold-train part only: `{selection}`")
    else:
        L.append("The extractors ran on every video, but there are **no scores**: `data/annotation/task4_gold_sample.csv` "
                 "has not been labelled yet. Section 6 therefore uses rule-based features that are not validated.")
    cn_path = paths.outputs / "task4" / "comment_need_tagger_scores.csv"
    if cn_path.exists():
        L.append("\nComment need tagger (feeds Q4) vs comment-level truth:\n")
        L.append(md_table(pd.read_csv(cn_path)))

    L.append("\n## 6. Impact analysis")
    if impact:
        frame = pd.read_csv(paths.processed / "analysis_frame.csv", dtype={"post_id": str})
        figs_imp = plots.impact_figures(frame, impact, figs, cfg["task4"]["min_comments_for_analysis"], synthetic)
        L.append(f"Videos analysed: {impact['n_videos']} ({impact['n_videos_with_min_comments']} with ≥ "
                 f"{cfg['task4']['min_comments_for_analysis']} comments for audience outcomes).\n")
        q1, q2, q3, q4 = impact["q1"], impact["q2"], impact["q3"], impact["q4"]
        L.append(f"**Q1. {q1['question']}**\n- Net supportiveness: {_fmt_contrast(q1['contrast'])}\n"
                 f"- Share of negative comments: {_fmt_contrast(q1['contrast_share_negative'])}\n"
                 f"- Adjusted (needs, presenter, log views, language): {_fmt_reg(q1['regression'])}; "
                 f"{_fmt_reg(q1['regression_cognitive'])}")
        L.append(f"\n**Q2. {q2['question']}**\n- log views: {_fmt_contrast(q2['contrast_log_views'])}\n"
                 f"- Engagement rate: {_fmt_contrast(q2['contrast_engagement_rate'])}\n"
                 f"- Audience pushback (share negative): {_fmt_contrast(q2['contrast_share_negative'])}\n"
                 f"- Adjusted for content and presenter type: {_fmt_reg(q2['regression_log_views'])}")
        L.append(f"\n**Q3. {q3['question']}**")
        for need, c in q3["by_need"].items():
            L.append(f"- {need}: {_fmt_contrast(c)}")
        L.append(f"- All needs together: {_fmt_contrast(q3['overall'])}")
        for lang, c in q3["by_language"].items():
            L.append(f"- Only {lang} videos: {_fmt_contrast(c)}")
        L.append(f"- Adjusted for language, needs and views: {_fmt_reg(q3['adjusted_doctor'])}")
        L.append(f"- Interaction doctor × cognitive: {_fmt_reg(q3['interaction_cognitive'])}")
        methods = _load_json(paths.outputs / "task4" / "method_sensitivity.json")
        if len(methods) > 1:
            rows = [{"features from": k, **{n: v for n, v in m.items() if n != "q4_relative_gap"},
                     **{f"q4_{n}": g for n, g in m["q4_relative_gap"].items()}} for k, m in methods.items()]
            sensitivity = pd.DataFrame(rows).set_index("features from").T.rename_axis("result").reset_index()
        else:
            sensitivity = None
        gap = _load_json(paths.outputs / "task1" / "gap_check.json")
        if "model" in gap:
            L.append(f"- Check on {gap['n_doctor']} labelled comments to doctors and {gap['n_patient']} to patients: the gap per "
                     f"comment is {gap['model']['gap']:.2f} with the sentiment model and {gap['reference']['gap']:.2f} "
                     f"[95% CI {gap['reference']['ci_lo']:.2f}, {gap['reference']['ci_hi']:.2f}] with the reference labels, "
                     f"{annotator(t1.get('validation_label_source'))}")
        L.append(f"\n**Q4. {q4['question']}**\n")
        L.append(md_table(pd.DataFrame(q4["table"])))
        L.append(f"\nMost under-addressed need: **{q4['most_under_addressed']}** (word-list tagger; "
                 "indicative: comments are tagged with word lists that have not been scored, while videos may be tagged "
                 "by a trained model, so the two sides are not measured in the same way).")
        for f in figs_imp:
            L.append(f"\n![impact]({(Path('..') / 'figures' / f.name).as_posix()})")
        if impact.get("multiple_testing"):
            mt = pd.DataFrame(impact["multiple_testing"]).T.reset_index().rename(columns={"index": "test"})
            L.append("\nBenjamini–Hochberg correction across the primary tests:\n")
            L.append(md_table(mt, "{:.3g}"))
        if sensitivity is not None:
            L.append("\nDo the findings depend on how the features are read? The same analysis with the chosen mix, with rules only "
                     "and with the supervised models only:\n")
            L.append(md_table(sensitivity, "{:.3g}"))
        if synthetic:
            L.append("\n_Planted effects in the synthetic generator: E1 emotional > cognitive support; E2 misleading "
                     "content gets more views and more negative comments; E3 doctors better received than "
                     "patients on cognitive content; E4 emotional/relational needs over-expressed in comments. "
                     "Recovering them is a correctness check of the analysis code._")

    L.append("\n## 7. Honest limitations")
    if synthetic:
        L.append("- Synthetic comments and transcripts are built from templates, so the hand-written lexicons (sentiment "
                 "lexicon, comment need tagger) score unrealistically well here; trained models and LLMs are the "
                 "components whose synthetic scores transfer best. Real accuracy must come from the hand-labelled "
                 "samples.")
    L.append(("- Task 4 features have no labels yet, so their accuracy is unknown.\n" if t4.empty else
              "- Task 4 labels come from a small sample, so its scores are uncertain, and errors in the features carry over into "
              "the impact analysis.\n") +
             "- Impact analyses are observational: associations, not causal effects (no randomisation of content).\n"
             "- Engagement is a snapshot at scrape time; older videos have had more time to accumulate views.\n"
             "- Arabic dialect transcripts and comments are the weakest link; flagged items need manual review.\n"
             "- The guideline knowledge base must be checked by the clinical supervisor before the misinformation "
             "feature is used in any publication (`verified_by_supervisor` is false for every entry).")

    out = paths.reports / "EVALUATION_REPORT.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("Report written to %s", out)
    return out
