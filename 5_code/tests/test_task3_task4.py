import numpy as np
import pandas as pd
import pytest

from infertility_nlp.reporting.report import shareable_cues
from infertility_nlp import evaluation
from infertility_nlp.config import PROJECT_ROOT
from infertility_nlp.llm import parse_json
from infertility_nlp.task3_classify import baselines
from infertility_nlp.task3_classify.run import pick_few_shot, run_task3, user_prompt
from infertility_nlp.task4_features import claims, impact, lexicons


# ---------------------------------------------------------------- evaluation
def test_scores_perfect_and_chance():
    s = evaluation.score("m", "t", list("aabb"), list("aabb"), iterations=50)
    assert s.macro_f1 == 1.0 and s.kappa == pytest.approx(1.0)
    s = evaluation.score("m", "t", list("aabb"), list("aaaa"), iterations=50)
    assert s.kappa == pytest.approx(0.0) and s.macro_f1 < 0.5


def test_mcnemar_counts_and_significance():
    y = np.array(["a"] * 40)
    a = np.array(["b"] * 30 + ["a"] * 10)
    b = np.array(["a"] * 40)
    r = evaluation.mcnemar(y, a, b)
    assert r["b_fixes"] == 30 and r["b_breaks"] == 0 and r["p_value"] < 0.001


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.choice(list("abc"), 300)
    p = np.where(rng.random(300) < 0.7, y, rng.choice(list("abc"), 300))
    s = evaluation.score("m", "t", y, p, iterations=300)
    assert s.macro_f1_lo <= s.macro_f1 <= s.macro_f1_hi


# ---------------------------------------------------------------- Task 3
def test_keyword_baseline_uses_cues_and_falls_back_to_majority():
    m = baselines.KeywordBaseline("presenter_type").fit(["x"] * 3, ["patient", "patient", "doctor"])
    assert m.predict(["Reproductive endocrinologist | MD", "nothing relevant"]) == ["doctor", "patient"]


def test_tfidf_logreg_learns_separable_task():
    texts = [f"book your consultation offer {i}" for i in range(30)] + [f"my journey failed transfer {i}" for i in range(30)]
    labels = ["promotion"] * 30 + ["personal_story"] * 30
    m = baselines.TfidfLogReg().fit(texts, labels, texts, labels)
    assert m.predict(["special offer, book now", "our failed transfer"]) == ["promotion", "personal_story"]
    assert "promotion" in m.top_features()


def test_prompt_contains_all_labels_and_item():
    p = user_prompt("presenter_type", ["doctor", "patient"], "I am an MD", [("ttc 2 years", "patient")])
    assert "doctor" in p and "patient" in p and "I am an MD" in p and p.rstrip().endswith("Label:")


def test_few_shot_pick_covers_every_class():
    train = pd.DataFrame({"text": [f"t{i}" for i in range(12)], "y": list("aaaabbbbcccc")})
    shots = pick_few_shot(train, "y", 2, 0)
    assert sorted(l for _, l in shots) == list("aabbcc")


def test_run_task3_refuses_visual_fields(tmp_path):
    cfg = {"seed": 0, "task3": {"input_fields": ["transcript", "thumbnail_caption"]}}
    with pytest.raises(ValueError):
        run_task3(pd.DataFrame(), cfg, tmp_path, tmp_path, ["majority"])


def test_parse_json_tolerates_chatter():
    assert parse_json('Sure! {"needs": ["emotional"]} hope it helps') == {"needs": ["emotional"]}
    assert parse_json("no json here") == {}


# ---------------------------------------------------------------- Task 4
def test_entity_gazetteer_normalises_surface_forms():
    ents = dict(lexicons.find_entities("After 2 rounds of in vitro fertilization and Femara, my AMH and PCOS..."))
    assert ents == {"IVF": "TREATMENT", "AMH": "MARKER", "letrozole": "MEDICATION", "PCOS": "CONDITION"}


@pytest.fixture(scope="module")
def checker():
    return claims.ClaimChecker(PROJECT_ROOT / "knowledge" / "guidelines.jsonl")


def test_claim_checker_flags_misinformation_with_evidence(checker):
    v = checker.score_video("Eating pineapple core guarantees implantation.")
    assert v.label == "misleading" and v.n_contradicted == 1 and v.evidence_ids


def test_claim_checker_supports_guideline_consistent_claims(checker):
    v = checker.score_video("Smoking reduces fertility in both women and men.")
    assert v.label == "accurate" and "G06" in v.evidence_ids


def test_claim_checker_no_claim(checker):
    assert checker.score_video("POV: your mother-in-law asks again").label == "no_claim"


def test_cliffs_delta_bounds():
    assert impact.cliffs_delta([3, 4, 5], [0, 1, 2]) == 1.0
    assert impact.cliffs_delta([0, 1], [0, 1]) == 0.0


def test_q4_gap_table_flags_under_addressed_need():
    videos = pd.DataFrame({"post_id": ["a", "b"], "need_behavioural": [1, 1], "need_relational": [0, 0],
                           "need_emotional": [0, 1], "need_cognitive": [1, 1]})
    cneeds = pd.DataFrame({"post_id": ["a", "a", "b", "b"], "comment_id": list("wxyz"),
                           "cneed_behavioural": [0, 0, 0, 0], "cneed_relational": [1, 1, 1, 0],
                           "cneed_emotional": [0, 0, 1, 0], "cneed_cognitive": [0, 0, 0, 1]})
    res = impact.q4_unmet_needs(videos, cneeds, seed=0, iterations=50)
    assert res["most_under_addressed"] == "relational"


def test_comment_needs_reads_arabic_and_english():
    from infertility_nlp.task4_features.extract import comment_needs

    texts = ["هل ممكن يصير حمل بتوأم", "يارب ادعولي", "My husband is my rock", "هذا سهل", "I hope it works", ""]
    out = comment_needs(pd.DataFrame({"post_id": "p", "comment_id": range(len(texts)), "text": texts}))
    assert out["cneed_cognitive"].tolist() == [1, 0, 0, 0, 0, 0]  # "سهل" contains "هل" but is not a question
    assert out["cneed_emotional"].tolist() == [0, 1, 0, 0, 0, 0]
    assert out["cneed_relational"].tolist() == [0, 0, 1, 0, 0, 0]
    assert out["cemo_hope"].tolist() == [0, 0, 0, 0, 1, 0]


def test_q3_reports_the_gap_within_each_language():
    from infertility_nlp.task4_features.impact import q3_presenter_gap

    rows = [{"presenter_type": who, "language": lang, "n_comments": 9, "log_views": 5 + i % 3,
             "net_support": (0.4 if who == "patient" else -0.2) + 0.01 * i, "need_behavioural": 0,
             "need_relational": 0, "need_emotional": i % 2, "need_cognitive": (i // 2) % 2}
            for who in ("doctor", "patient") for lang in ("ar", "en") for i in range(8)]
    out = q3_presenter_gap(pd.DataFrame(rows), 5, 0)
    assert set(out["by_language"]) == {"ar", "en"}
    assert all(c["mean_diff"] < -0.5 for c in out["by_language"].values())
    assert out["adjusted_doctor"]["coef"] < -0.5


def test_report_cues_leave_out_words_used_by_one_creator():
    videos = pd.DataFrame({"author_id": [f"u{i}" for i in range(5)] + ["u9"] * 5,
                           "caption": ["ivf facts"] * 5 + ["jane doe clinic"] * 5, "bio": [""] * 10})
    assert shareable_cues(["facts", "jane doe", "jane"], videos) == ["facts"]
