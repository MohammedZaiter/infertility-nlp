"""Dashboard for the saved results of the real-data run, plus a live try-out of the rule-based features.

    pip install -e ".[app]"
    streamlit run app/dashboard.py

It only reads results/, reports/, docs/ and knowledge/. No private data, GPU or model download is needed.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # so the app also runs without "pip install -e ."

from infertility_nlp.data.ethics import mask_pii  # noqa: E402
from infertility_nlp.task1_comments.sentiment import SARCASM_RE, lexicon_sentiment  # noqa: E402
from infertility_nlp.task1_comments.text import detect_language, normalise_arabic  # noqa: E402
from infertility_nlp.task4_features.claims import ClaimChecker  # noqa: E402
from infertility_nlp.task4_features.extract import rule_features  # noqa: E402
from infertility_nlp.task4_features.lexicons import (  # noqa: E402
    EMOTION_CUES, JOURNEY_CUES, NEED_CUES, find_entities)

RESULTS, REPORTS, DOCS = ROOT / "results", ROOT / "reports", ROOT / "docs"

# Colours: one blue for the main series, orange for comparisons, a blue ramp for counts.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RAMP = ["#cce3fd", "#0e3d7e"]
INK, MUTED = "#191919", "#666666"

MODEL_NAMES = {
    "majority": "Majority class", "keyword": "Keyword rules", "tfidf_lr": "TF-IDF + logistic regression",
    "encoder": "XLM-RoBERTa, fine-tuned", "llm_fewshot": "Qwen, few-shot", "llm_lora": "Qwen, QLoRA fine-tuned",
    "main:transformer": "Transformer models (main)", "baseline:lexicon": "Word lists", "baseline:vader": "VADER",
    "rules": "Word lists", "supervised": "Trained on labels",
}
ZERO_TRAINING = {"majority", "keyword", "llm_fewshot"}
TARGET_NAMES = {"eshre_needs": "ESHRE needs", "emotions": "Emotions", "journey_stage": "Treatment stage",
                "claim_credibility": "Claim credibility"}
TASK_NAMES = {"content_type": "Content type", "presenter_type": "Presenter type"}
PAGES = ["Overview", "Task 1: comments", "Task 2: transcripts", "Task 3: classifiers", "Task 4: features",
         "Impact", "Requirements", "Try it"]

EXAMPLE_VIDEOS = {
    "Doctor explaining a test": "Let me explain what AMH means. AMH reflects your ovarian reserve, but it does not "
                                "predict whether you can get pregnant naturally. Ask your doctor before starting IVF.",
    "Patient story": "This was our third failed transfer and I'm heartbroken. I cried all night, but my husband "
                     "keeps telling me to hope. The two week wait is the hardest part.",
    "Misleading promotion": "This supplement guarantees pregnancy. It doubles your chances and works every time, "
                            "the secret they don't want you to know. Contact me at coach@example.com.",
    "Arabic support message": "لا تحزني يا حبيبتي، الأمل موجود ان شاء الله. انا تعبت من كلام الناس وزوجي معي.",
}
EXAMPLE_COMMENTS = ["Thank you, this was so helpful ❤️", "Great, another miracle cure 🙄",
                    "This is false, stop spreading lies", "مبروك يا رب يرزقك", "How much does it cost?"]


# ---------------------------------------------------------------- loading
# Read one JSON result file. Cached, so each file is read once
@st.cache_data
def load_json(relative: str) -> dict:
    return json.loads((RESULTS / relative).read_text(encoding="utf-8"))


# Read one CSV result file
@st.cache_data
def load_csv(relative: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / relative)


# The checker that compares claims with the guideline statements
@st.cache_resource
def claim_checker() -> ClaimChecker:
    return ClaimChecker(ROOT / "knowledge" / "guidelines.jsonl")


# The requirements checklist as one table: one row per requirement, with its section
@st.cache_data
def load_requirements() -> pd.DataFrame:
    rows, section = [], ""
    for line in (DOCS / "REQUIREMENTS_CHECKLIST.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) == 3 and cells[0] != "Requirement" and not set(cells[0]) <= {"-"}:
            rows.append({"Section": section, "Requirement": cells[0], "Status": cells[1].strip("*"),
                         "Evidence or gap": plain_text(cells[2])})
    return pd.DataFrame(rows)


# One section of a markdown report, without its heading and without images
@st.cache_data
def report_section(file: str, heading: str) -> str:
    text = (REPORTS / file).read_text(encoding="utf-8")
    match = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    return re.sub(r"!\[.*?\]\(.*?\)", "", match.group(1)).strip() if match else ""


# ---------------------------------------------------------------- small helpers
# Markdown links and backticks removed, for use inside tables
def plain_text(text: str) -> str:
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text).replace("`", "").replace("**", "")


# A readable name for a model or method id
def pretty(name: str) -> str:
    return MODEL_NAMES.get(name, name.replace("_", " "))


# A p-value as text
def p_text(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


# The cues of a word list that occur in the text (same matching rule as lexicons.cue_hits)
def matched_cues(text: str, cues: list[str]) -> list[str]:
    low = normalise_arabic((text or "").lower()).replace("_", " ")
    return [c for c in cues if (re.search(rf"(?<!\w){re.escape(c)}(?!\w)", low) if c.isascii()
                                else normalise_arabic(c) in low)]


# The notice shown on every page: who made the reference labels
def preliminary_notice() -> None:
    st.warning("**Preliminary results.** All reference labels were made by AI and no person has checked them.",
               icon=":material/warning:")


# A row of headline numbers. items = (label, value, help text or None)
def tiles(items: list[tuple]) -> None:
    for column, (label, value, *rest) in zip(st.columns(len(items)), items):
        column.metric(label, value, help=rest[0] if rest else None, border=True)


# ---------------------------------------------------------------- charts
# Horizontal bars with a 95% range and the value written at the end. colour = column that picks the colour
def bar_with_range(df: pd.DataFrame, label: str, value: str, lo: str | None, hi: str | None, colour: str | None = None,
                   colours: dict | None = None, title: str = "Macro-F1", domain=(0, 1)) -> alt.LayerChart:
    order = df.sort_values(value, ascending=False)[label].tolist()
    base = alt.Chart(df).encode(y=alt.Y(f"{label}:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)))
    tooltip = [alt.Tooltip(f"{label}:N"), alt.Tooltip(f"{value}:Q", format=".2f", title=title)]
    if lo:
        tooltip += [alt.Tooltip(f"{lo}:Q", format=".2f", title="95% range, low"),
                    alt.Tooltip(f"{hi}:Q", format=".2f", title="95% range, high")]
    fill = alt.Color(f"{colour}:N", title=None, scale=alt.Scale(domain=list(colours), range=list(colours.values())),
                     legend=alt.Legend(orient="top")) if colour else alt.value(BLUE)
    layers = [base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        x=alt.X(f"{value}:Q", title=title, scale=alt.Scale(domain=list(domain))), color=fill, tooltip=tooltip)]
    end = value
    if lo:
        layers.append(base.mark_rule(color=INK, strokeWidth=1.5).encode(x=f"{lo}:Q", x2=f"{hi}:Q"))
        end = hi
    layers.append(base.mark_text(align="left", dx=6, color=INK).encode(x=f"{end}:Q", text=alt.Text(f"{value}:Q", format=".2f")))
    return alt.layer(*layers).properties(height=alt.Step(34))


# A confusion table as a heat map: rows are the reference label, columns the model's answer
def confusion_chart(table: pd.DataFrame) -> alt.LayerChart:
    long = table.melt(id_vars="gold", var_name="predicted", value_name="count")
    long["gold"], long["predicted"] = long["gold"].str.replace("_", " "), long["predicted"].str.replace("_", " ")
    labels = table["gold"].str.replace("_", " ").tolist()
    base = alt.Chart(long).encode(
        x=alt.X("predicted:N", sort=labels, title="Model answer", axis=alt.Axis(labelAngle=-30, orient="top", labelLimit=200, labelOverlap=False)),
        y=alt.Y("gold:N", sort=labels, title="Reference label", axis=alt.Axis(labelLimit=200)))
    cells = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("count:Q", scale=alt.Scale(range=RAMP), legend=None),
        tooltip=[alt.Tooltip("gold:N", title="Reference"), alt.Tooltip("predicted:N", title="Model"), "count:Q"])
    half = max(long["count"].max() / 2, 1)
    numbers = base.mark_text(fontWeight="bold").encode(
        text="count:Q", color=alt.condition(alt.datum.count > half, alt.value("white"), alt.value(INK)))
    return (cells + numbers).properties(height=60 + 44 * len(labels))


# Differences with their 95% range around a zero line (a forest plot)
def difference_chart(df: pd.DataFrame, title: str) -> alt.LayerChart:
    order = df["group"].tolist()
    base = alt.Chart(df).encode(y=alt.Y("group:N", sort=order, title=None, axis=alt.Axis(labelLimit=300)))
    tooltip = [alt.Tooltip("group:N", title="Videos"), alt.Tooltip("diff:Q", format=".2f", title="Difference"),
               alt.Tooltip("lo:Q", format=".2f", title="95% range, low"), alt.Tooltip("hi:Q", format=".2f", title="95% range, high"),
               alt.Tooltip("p:N", title="p"), alt.Tooltip("n:N", title="Videos compared")]
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED, strokeDash=[4, 4]).encode(x="x:Q")
    ranges = base.mark_rule(color=BLUE, strokeWidth=2).encode(x=alt.X("lo:Q", title=title), x2="hi:Q")
    points = base.mark_point(color=BLUE, filled=True, size=120, opacity=1).encode(x="diff:Q", tooltip=tooltip)
    return (zero + ranges + points).properties(height=44 * len(df) + 40)


# ---------------------------------------------------------------- pages
def page_overview() -> None:
    st.title("Infertility on TikTok")
    st.caption("An end-to-end NLP / LLM pipeline. Ali Tarhini, Mohammad Zaiter, Ali Khalil.")
    preliminary_notice()
    t1, t2, t3 = load_json("task1/task1_summary.json"), load_json("task2/task2_summary.json"), load_json("task3/run_info.json")
    impact = load_json("task4/impact_results.json")
    split = t3["content_type"]
    tiles([("Videos", impact["n_videos"]), ("Comments", f"{t1['n_comments']:,}"),
           ("Transcripts", t2["gate"]["speech"], f"Speech was found in {t2['gate']['speech']} of {t2['n']} clips"),
           ("Train / validation / test", f"{split['n_train']} / {split['n_val']} / {split['n_test']}",
            "Fixed split. No creator appears in two parts")])

    st.subheader("How the pipeline works")
    st.graphviz_chart("""
digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef5fe", color="#257de0", fontname="Helvetica", fontsize=11];
  edge [color="#666666"];
  data [label="Videos and labels\\ncaption, bio, hashtags"]; media [label="Sound files"];
  prep [label="Prepare\\nclean, hide names, fixed split"];
  t1 [label="Task 1\\ncomment sentiment"]; t2 [label="Task 2\\nspeech gate, Whisper"];
  t3 [label="Task 3\\ncontent type, presenter type"]; t4 [label="Task 4\\nneeds, emotions, stage, claims"];
  imp [label="Impact analysis\\nfour questions"]; rep [label="Report and figures"];
  data -> prep; media -> t2; prep -> t1; prep -> t3; t2 -> t3; t2 -> t4; t1 -> imp; t4 -> imp; t3 -> rep; imp -> rep; }""")

    st.subheader("Main results")
    scores = load_csv("task3/scores.csv")
    best = scores[scores["subset"].isna()].sort_values("macro_f1").groupby("task").tail(1).set_index("task")
    q3 = impact["q3"]["adjusted_doctor"]
    left, right = st.columns(2)
    with left:
        st.markdown("**Classifiers (Task 3), best model on the test set**")
        tiles([(TASK_NAMES[t], f"{best.loc[t, 'macro_f1']:.2f}", f"Macro-F1 of {pretty(best.loc[t, 'model'])}")
               for t in TASK_NAMES if t in best.index])
    with right:
        st.markdown("**Impact: doctors against patients**")
        tiles([("Gap in net support", f"{q3['coef']:.2f}",
                f"Adjusted for language, needs and views. 95% range {q3['ci_lo']:.2f} to {q3['ci_hi']:.2f}"),
               ("p", p_text(q3["p"]))])
    st.caption("Use the menu on the left to open each task. The page **Try it** runs the rule-based features live.")


def page_task1() -> None:
    st.title("Task 1: comment sentiment")
    preliminary_notice()
    summary, gap = load_json("task1/task1_summary.json"), load_json("task1/gap_check.json")
    languages = summary["language_distribution"]
    tiles([("Comments", f"{summary['n_comments']:,}"), ("English", f"{languages.get('en', 0):,}"),
           ("Arabic", f"{languages.get('ar', 0):,}"), ("Sentiment method", summary["backend"])])

    left, right = st.columns(2)
    with left:
        st.subheader("Sentiment of all comments")
        shares = pd.DataFrame({"sentiment": list(summary["sentiment_distribution"]),
                               "share": list(summary["sentiment_distribution"].values())})
        base = alt.Chart(shares).encode(y=alt.Y("sentiment:N", sort="-x", title=None))
        st.altair_chart(alt.layer(
            base.mark_bar(cornerRadiusEnd=4, height=22, color=BLUE).encode(
                x=alt.X("share:Q", title="Share of comments", axis=alt.Axis(format="%")),
                tooltip=["sentiment:N", alt.Tooltip("share:Q", format=".1%")]),
            base.mark_text(align="left", dx=6, color=INK).encode(x="share:Q", text=alt.Text("share:Q", format=".0%")),
        ).properties(height=200), width="stretch")
    with right:
        st.subheader("Agreement with the labelled sample")
        agreement = pd.DataFrame(summary["agreement"]).assign(method=lambda d: d["model"].map(pretty))
        st.altair_chart(bar_with_range(agreement, "method", "macro_f1", "macro_f1_lo", "macro_f1_hi"), width="stretch")
        st.caption(f"{int(agreement['n'].iloc[0])} comments. Lines show the 95% range.")

    st.subheader("Scores by method and language")
    table = pd.concat([pd.DataFrame(summary["agreement"]).assign(language="all"),
                       pd.DataFrame(summary.get("agreement_by_language", []))])
    table = table.assign(method=table["model"].map(pretty))[["method", "language", "n", "accuracy", "macro_f1", "kappa"]]
    st.dataframe(table.round(2), hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Where the main model is wrong")
        st.altair_chart(confusion_chart(load_csv("task1/sentiment_confusion_main.csv")), width="stretch")
    with right:
        st.subheader("Check of the doctor and patient gap")
        st.markdown("The same gap per comment, once with the model's sentiment and once with the separately labelled comments.")
        tiles([("With the model", f"{gap['model']['gap']:.2f}", f"95% range {gap['model']['ci_lo']:.2f} to {gap['model']['ci_hi']:.2f}"),
               ("With the labels", f"{gap['reference']['gap']:.2f}",
                f"95% range {gap['reference']['ci_lo']:.2f} to {gap['reference']['ci_hi']:.2f}")])
        st.caption(f"{gap['n_doctor']} comments under doctor videos, {gap['n_patient']} under patient videos.")
    figure = REPORTS / "figures" / "task1_sentiment_by_content.png"
    if figure.exists():
        st.subheader("Sentiment by content type")
        st.image(str(figure))


def page_task2() -> None:
    st.title("Task 2: transcripts")
    summary = load_json("task2/task2_summary.json")
    gate = summary["gate"]
    tiles([("Clips", summary["n"]), ("With speech", gate["speech"], "Passed the speech gate and were transcribed with Whisper large-v3"),
           ("Music or no speech", gate["no_speech"], "Skipped, so Whisper cannot invent text for them"),
           ("To check by a person", summary["needs_manual_check"], "Low confidence, mostly Arabic dialect"),
           ("Possible invented text", summary["hallucination_flags"], "Repeated phrases or typical filler lines")])
    gate_df = pd.DataFrame({"result": ["Speech, transcribed", "Music or no speech, skipped"],
                            "clips": [gate["speech"], gate["no_speech"]]})
    base = alt.Chart(gate_df).encode(y=alt.Y("result:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)))
    st.subheader("Speech gate")
    st.altair_chart(alt.layer(
        base.mark_bar(cornerRadiusEnd=4, height=22, color=BLUE).encode(x=alt.X("clips:Q", title="Clips"), tooltip=["result:N", "clips:Q"]),
        base.mark_text(align="left", dx=6, color=INK).encode(x="clips:Q", text="clips:Q"),
    ).properties(height=130), width="stretch")
    st.info("Word error rate was not measured: no clip has a transcript written by a person yet.", icon=":material/info:")


def page_task3() -> None:
    st.title("Task 3: classifiers")
    preliminary_notice()
    scores, info = load_csv("task3/scores.csv"), load_json("task3/run_info.json")
    left, right = st.columns(2)
    task = left.selectbox("Task", list(TASK_NAMES), format_func=TASK_NAMES.get)
    subsets = {"All test videos": None, "Arabic only": "lang=ar", "English only": "lang=en"}
    subset = subsets[right.selectbox("Test videos", list(subsets))]
    part = scores[(scores["task"] == task) & (scores["subset"].isna() if subset is None else scores["subset"] == subset)].copy()
    part["name"] = part["model"].map(pretty)
    part["kind"] = part["model"].map(lambda m: "No training" if m in ZERO_TRAINING else "Trained")

    st.subheader("Model comparison")
    st.altair_chart(bar_with_range(part, "name", "macro_f1", "macro_f1_lo", "macro_f1_hi", colour="kind",
                                   colours={"Trained": BLUE, "No training": ORANGE}), width="stretch")
    st.caption(f"{int(part['n'].iloc[0])} test videos. Lines show the 95% range. Higher is better.")
    with st.expander("Scores as a table"):
        st.dataframe(part[["name", "kind", "n", "accuracy", "macro_f1", "macro_f1_lo", "macro_f1_hi", "kappa"]].round(2),
                     hide_index=True, width="stretch")

    st.subheader("Where a model is wrong")
    models = [m for m in MODEL_NAMES if (RESULTS / f"task3/confusion_{task}_{m}.csv").exists()]
    best = info[task].get("best_model", models[-1])
    model = st.selectbox("Model", models, index=models.index(best) if best in models else 0, format_func=pretty)
    left, right = st.columns(2)
    left.altair_chart(confusion_chart(load_csv(f"task3/confusion_{task}_{model}.csv")), width="stretch")
    per_class = load_csv(f"task3/per_class_{task}.csv")
    per_class = per_class[(per_class["model"] == model) & ~per_class["label"].isin(["accuracy", "macro avg", "weighted avg"])]
    right.markdown("**Scores per class**")
    right.dataframe(per_class[["label", "precision", "recall", "f1-score", "support"]].round(2), hide_index=True, width="stretch")

    st.subheader(f"Is {pretty(best)} really better?")
    tests = pd.DataFrame([{"Compared with": pretty(k.split("_vs_")[1]), "Videos it gets right and the other wrong": v["b_fixes"],
                           "Videos it gets wrong and the other right": v["b_breaks"], "p": p_text(v["p_value"])}
                          for k, v in info[task].get("significance", {}).items()])
    st.dataframe(tests, hide_index=True, width="stretch")
    st.caption("Paired test on the same test videos (McNemar).")

    second = load_json("task3/second_reading.json")["tasks"].get(task)
    if second:
        st.subheader("How stable are the reference labels?")
        st.markdown("An AI read the labels a second time. This shows how often both readings agree.")
        tiles([("Videos read twice", second["all"]["n"]), ("Same label", f"{second['all']['agreement']:.0%}"),
               ("Kappa", f"{second['all']['kappa']:.2f}"), ("Same label, test videos", f"{second['test']['agreement']:.0%}")])


def page_task4() -> None:
    st.title("Task 4: features")
    preliminary_notice()
    scores, gold = load_csv("task4/extractor_scores.csv"), load_json("task4/gold_info.json")
    selection = load_json("task4/extractor_selection.json")
    tiles([("Labelled videos for training", gold["n_train"]), ("Labelled videos for testing", gold["n_test"]),
           ("Labelled by", ", ".join(f"{k.upper()} ({v})" for k, v in gold["label_source"].items()))])

    st.subheader("Four methods on four features")
    macro = scores[scores["label"] == "MACRO"].copy()
    macro["feature"], macro["method"] = macro["target"].map(TARGET_NAMES), macro["model"].map(pretty)
    methods = [pretty(m) for m in ("rules", "supervised", "llm_fewshot", "llm_lora") if m in set(macro["model"])]
    features = [TARGET_NAMES[t] for t in TARGET_NAMES if t in set(macro["target"])]
    st.altair_chart(alt.Chart(macro).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("f1:Q", title="Macro-F1", scale=alt.Scale(domain=[0, 1])),
        y=alt.Y("method:N", sort=methods, title=None, axis=alt.Axis(labels=False, ticks=False)),
        color=alt.Color("method:N", sort=methods, title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=methods, range=[BLUE, ORANGE, AQUA, YELLOW][:len(methods)])),
        row=alt.Row("feature:N", sort=features, title=None, header=alt.Header(labelAngle=0, labelAlign="left", labelFontWeight="bold")),
        tooltip=["feature:N", "method:N", alt.Tooltip("f1:Q", format=".2f", title="Macro-F1"),
                 alt.Tooltip("kappa:Q", format=".2f")],
    ).properties(height=92, width=760))
    st.caption("The simple methods score higher than the language model on this small labelled set.")
    with st.expander("Scores as a table"):
        wide = macro.pivot(index="feature", columns="method", values="f1").reindex(index=features, columns=methods)
        st.dataframe(wide.round(2), width="stretch")

    st.subheader("Scores per label")
    target = st.selectbox("Feature", [t for t in TARGET_NAMES if t in set(scores["target"])], format_func=TARGET_NAMES.get)
    detail = scores[(scores["target"] == target) & (scores["label"] != "MACRO")].assign(method=lambda d: d["model"].map(pretty))
    st.dataframe(detail.pivot(index="label", columns="method", values="f1").reindex(columns=methods).round(2), width="stretch")

    st.subheader("Method used for the impact analysis")
    st.markdown("Chosen per feature by cross-validation on the training videos only.")
    chosen = pd.DataFrame({"Feature": [TARGET_NAMES.get(k, k.replace("need_", "Need: ").replace("emo_", "Emotion: ")) for k in selection],
                           "Method": [pretty(v) for v in selection.values()]})
    st.dataframe(chosen, hide_index=True, width="stretch")


def page_impact() -> None:
    st.title("Impact: how is the content received?")
    preliminary_notice()
    impact = load_json("task4/impact_results.json")
    q3, overall, adjusted = impact["q3"], impact["q3"]["overall"], impact["q3"]["adjusted_doctor"]

    st.subheader("Doctors receive less supportive comments than patients")
    st.markdown("Net support is the share of positive comments minus the share of negative comments, from -1 to 1. "
                f"Only the {impact['n_videos_with_min_comments']} videos with enough comments are used.")
    tiles([("Doctors", f"{overall['mean_a']:.2f}", f"Mean net support, {overall['n_a']} videos"),
           ("Patients", f"{overall['mean_b']:.2f}", f"Mean net support, {overall['n_b']} videos"),
           ("Difference", f"{overall['mean_diff']:.2f}", f"95% range {overall['diff_ci_lo']:.2f} to {overall['diff_ci_hi']:.2f}"),
           ("After adjusting", f"{adjusted['coef']:.2f}",
            f"For language, needs and views. 95% range {adjusted['ci_lo']:.2f} to {adjusted['ci_hi']:.2f}, p {p_text(adjusted['p'])}")])

    rows = [("All videos", overall)] + [(f"Need: {need}", c) for need, c in q3["by_need"].items()] + \
           [({"ar": "Arabic only", "en": "English only"}.get(lang, lang), c) for lang, c in q3["by_language"].items()]
    forest = pd.DataFrame([{"group": g, "diff": c["mean_diff"], "lo": c["diff_ci_lo"], "hi": c["diff_ci_hi"],
                            "p": p_text(c["mannwhitney_p"]), "n": f"{c['n_a']} doctor, {c['n_b']} patient"} for g, c in rows])
    forest.loc[len(forest)] = {"group": "Adjusted for language, needs and views", "diff": adjusted["coef"], "lo": adjusted["ci_lo"],
                               "hi": adjusted["ci_hi"], "p": p_text(adjusted["p"]), "n": str(adjusted["n"])}
    st.altair_chart(difference_chart(forest, "Net support of doctors minus patients (95% range)"), width="stretch")
    st.caption("Left of the dashed line: doctors receive less support. A range that crosses the line is not a clear difference.")
    with st.expander("Numbers as a table"):
        st.dataframe(forest.rename(columns={"group": "Videos", "diff": "Difference", "lo": "Low", "hi": "High", "n": "Videos compared"})
                     .round(2), hide_index=True, width="stretch")

    careful = report_section("IMPACT_FINDINGS.md", "Why to be careful")
    if careful:
        st.subheader("Why to be careful")
        st.markdown(careful)

    st.subheader("The other three questions")
    tab1, tab2, tab4 = st.tabs(["Emotional against educational", "Misleading content and reach", "Needs voiced but not addressed"])
    with tab1:
        q1 = impact["q1"]
        st.markdown(f"**{q1['question']}**")
        c, r = q1["contrast"], q1["regression"]
        tiles([("Emotional videos", f"{c['mean_a']:.2f}", f"{c['n_a']} videos"), ("Educational videos", f"{c['mean_b']:.2f}", f"{c['n_b']} videos"),
               ("Difference", f"{c['mean_diff']:.2f}", f"p {p_text(c['mannwhitney_p'])}"),
               ("After adjusting", f"{r['coef']:.2f}", f"For who speaks, views and language. p {p_text(r['p'])}")])
        st.caption("The difference disappears after adjusting: patients make most emotional videos.")
    with tab2:
        q2 = impact["q2"]
        st.markdown(f"**{q2['question']}**")
        c, r = q2["contrast_log_views"], q2["regression_log_views"]
        tiles([("Misleading videos", q2["n_misleading"]), ("Accurate videos", q2["n_accurate"]),
               ("Difference in views (log)", f"{c['mean_diff']:.2f}", f"p {p_text(c['mannwhitney_p'])}"),
               ("After adjusting", f"{r['coef']:.2f}", f"For content, speaker and language. p {p_text(r['p'])}")])
        st.caption("Not shown: the difference does not hold after adjusting or after correcting for several tests.")
    with tab4:
        q4 = impact["q4"]
        st.markdown(f"**{q4['question']}**")
        needs = pd.DataFrame(q4["table"])
        long = needs.melt(id_vars="need", value_vars=["share_of_need_comments", "share_of_creator_coverage"], var_name="side", value_name="share")
        sides = {"share_of_need_comments": "Voiced in comments", "share_of_creator_coverage": "Covered by creators"}
        long["side"] = long["side"].map(sides)
        st.altair_chart(alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("share:Q", title="Share of all needs", axis=alt.Axis(format="%")),
            y=alt.Y("side:N", sort=list(sides.values()), title=None, axis=alt.Axis(labels=False, ticks=False)),
            color=alt.Color("side:N", sort=list(sides.values()), title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=list(sides.values()), range=[BLUE, ORANGE])),
            row=alt.Row("need:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left", labelFontWeight="bold")),
            tooltip=["need:N", "side:N", alt.Tooltip("share:Q", format=".0%")],
        ).properties(height=54, width=760))
        st.caption(f"Largest gap: {q4['most_under_addressed']} needs. The ranking depends on the method, see the table below.")
        methods = load_json("task4/method_sensitivity.json")
        st.dataframe(pd.DataFrame({pretty(m) if m != "chosen" else "Chosen per feature": v["q4_relative_gap"] for m, v in methods.items()}).round(2),
                     width="stretch")
        st.caption("Share in comments divided by share covered by creators. Above 1 means voiced more than covered.")

    st.subheader("Correction for several tests")
    tests = pd.DataFrame([{"Test": k.replace("_", " "), "p": p_text(v["p"]), "p after correction": p_text(v["p_bh"]),
                           "Holds": "Yes" if v["significant_bh_0.05"] else "No"} for k, v in impact["multiple_testing"].items()])
    st.dataframe(tests, hide_index=True, width="stretch")
    st.caption("Benjamini-Hochberg correction at 0.05. These are associations, not causes.")


def page_requirements() -> None:
    st.title("Requirements of the brief")
    table = load_requirements()
    counts = table["Status"].value_counts()
    tiles([(status, int(counts.get(status, 0))) for status in ("Done", "Partly", "Not done", "Not available")])
    left, right = st.columns(2)
    sections = left.multiselect("Task", table["Section"].unique().tolist(), placeholder="All tasks")
    statuses = right.multiselect("Status", table["Status"].unique().tolist(), placeholder="Every status")
    shown = table[table["Section"].isin(sections or table["Section"]) & table["Status"].isin(statuses or table["Status"])]
    st.dataframe(shown, hide_index=True, width="stretch", height=38 * (len(shown) + 1))
    st.caption("Source: docs/REQUIREMENTS_CHECKLIST.md")


def page_try_it() -> None:
    st.title("Try it")
    st.info("This page runs the **word-list and guideline-search methods** live. They need no GPU. "
            "The fine-tuned language models are not loaded here; their scores are on the task pages.", icon=":material/info:")
    video_tab, comment_tab = st.tabs(["A video text", "A comment"])
    with video_tab:
        example = st.selectbox("Example", list(EXAMPLE_VIDEOS))
        text = st.text_area("Caption or transcript", EXAMPLE_VIDEOS[example], height=130)
        if text.strip():
            show_video_features(text)
    with comment_tab:
        example = st.selectbox("Example comment", EXAMPLE_COMMENTS)
        comment = st.text_input("Comment", example)
        if comment.strip():
            show_comment_sentiment(comment)


# Run the rule-based Task 4 features on one text and show every result with the words that triggered it
def show_video_features(text: str) -> None:
    clean = mask_pii(text)
    if clean != text:
        st.markdown("**Text after hiding personal details** (done before anything is stored)")
        st.code(clean, language=None, wrap_lines=True)
    checker = claim_checker()
    row = rule_features(pd.Series([clean]), checker).iloc[0]

    st.subheader("Needs and emotions")
    found = [{"Feature": f"{kind}: {name}", "Found": "Yes" if row[f"{prefix}_{name}"] else "No",
              "Words that matched": ", ".join(matched_cues(clean, cues[name]))}
             for kind, prefix, cues in (("Need", "need", NEED_CUES), ("Emotion", "emo", EMOTION_CUES)) for name in cues]
    st.dataframe(pd.DataFrame(found), hide_index=True, width="stretch")

    stage = row["journey_stage"]
    entities = find_entities(clean)
    tiles([("Treatment stage", "none found" if stage == "not_applicable" else stage.replace("_", " "), ", ".join(matched_cues(clean, JOURNEY_CUES.get(stage, []))) or None),
           ("Clinical terms", len(entities)), ("Medical claims", int(row["n_claims"])),
           ("Claim credibility", row["claim_credibility"].replace("_", " "))])
    if entities:
        st.subheader("Clinical terms")
        st.dataframe(pd.DataFrame(entities, columns=["Term", "Type"]), hide_index=True, width="stretch")

    st.subheader("Claims checked against the guideline statements")
    verdicts = checker.score_video(clean).claims
    if not verdicts:
        st.markdown("No sentence makes a medical claim.")
    by_id = {e["id"]: e for e in checker.entries}
    icons = {"contradicted": ":material/cancel:", "supported": ":material/check_circle:", "unverifiable": ":material/help:"}
    for verdict in verdicts:
        with st.container(border=True):
            st.markdown(f"{icons[verdict.verdict]} **{verdict.verdict.capitalize()}**: {verdict.claim}")
            for evidence_id in verdict.evidence_ids:
                entry = by_id[evidence_id]
                st.caption(f"[{evidence_id}] {entry['statement']} ({entry['source']})")
    st.caption("The guideline statements still need approval by a clinician. The result is a research signal, not a verdict.")


# Score one comment with the word-list sentiment method
def show_comment_sentiment(comment: str) -> None:
    label, score = lexicon_sentiment(comment)
    language = {"ar": "Arabic", "en": "English"}.get(detect_language(comment), "Not clear")
    sarcasm = bool(SARCASM_RE.search(comment)) or "🙄" in comment
    tiles([("Sentiment", label), ("Score", f"{score:+.0f}"), ("Language", language), ("Sarcasm cue", "Yes" if sarcasm else "No")])
    agreement = {a["model"]: a for a in load_json("task1/task1_summary.json")["agreement"]}
    st.caption(f"Word-list method. On the labelled sample it agreed on {agreement['baseline:lexicon']['accuracy']:.0%} of comments; "
               f"the transformer models used in the real run agreed on {agreement['main:transformer']['accuracy']:.0%}.")


PAGE_FUNCTIONS = {"Overview": page_overview, "Task 1: comments": page_task1, "Task 2: transcripts": page_task2,
                  "Task 3: classifiers": page_task3, "Task 4: features": page_task4, "Impact": page_impact,
                  "Requirements": page_requirements, "Try it": page_try_it}


def main() -> None:
    st.set_page_config(page_title="Infertility on TikTok", page_icon=":material/monitoring:", layout="wide")
    with st.sidebar:
        st.markdown("### Infertility on TikTok")
        linked = st.query_params.get("page")   # ?page=Impact opens that page directly
        page = st.radio("Page", PAGES, index=PAGES.index(linked) if linked in PAGES else 0, label_visibility="collapsed")
        st.divider()
        st.caption("Saved results of the real-data run. Raw videos, comments and account names are not included.")
    PAGE_FUNCTIONS[page]()


main()
