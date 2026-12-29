"""Second reading of the labels, the doctor-patient gap check, and honest wording about who labelled."""
import numpy as np
import pandas as pd
import pytest

from infertility_nlp.reporting.report import annotator, second_reading_lines
from infertility_nlp.task3_classify import second_reading
from infertility_nlp.task4_features.gap_check import compare_gap


@pytest.fixture
def second():
    dataset = pd.DataFrame({"post_id": list("abcd"), "content_type": ["story", "story", "medical", "medical"],
                            "presenter_type": ["patient", "patient", "doctor", "doctor"], "split": ["test", "test", "test", "train"]})
    sheet = pd.DataFrame({"post_id": list("abcd"), "content_type": ["story", "medical", "medical", "skip"],
                          "presenter_type": ["patient", "patient", "doctor", "skip"], "label_source": "ai"})
    preds = {t: pd.DataFrame({"post_id": list("abc"), "language": "en", "gold": dataset[t][:3], "m": dataset[t][:3]})
             for t in second_reading.TASKS}
    return second_reading.compare(dataset, sheet, preds, iterations=20)


def test_second_reading_skips_unreadable_videos_and_rescores(second):
    content = second["tasks"]["content_type"]
    assert (second["n_read"], second["n_skipped"], content["all"]["n"], content["all"]["same"]) == (4, 1, 3, 2)
    assert content["models"][0]["macro_f1_first"] == 1.0
    assert content["models"][0]["macro_f1"] < 1.0


def test_report_never_calls_ai_labels_human(second):
    assert "not by a person" in annotator({"ai": 3})
    assert annotator({"human": 3}) == "labelled by a person"
    assert "not recorded" in annotator({}) and "not recorded" in annotator(None)
    assert "partly" in annotator({"human": 1, "ai": 1})
    assert "**not** a check by a person" in "\n".join(second_reading_lines(second))
    assert second_reading_lines({}) == []


def test_gap_check_uses_reference_labels_and_ignores_blank_rows():
    sheet = pd.DataFrame({"comment_id": list("1234"), "post_id": ["d", "d", "p", "p"],
                          "manual_label": ["neutral", "neutral", "positive", ""]})
    comments = pd.DataFrame({"comment_id": list("1234"), "sentiment": ["negative", "negative", "positive", "positive"]})
    dataset = pd.DataFrame({"post_id": ["d", "p"], "presenter_type": ["doctor", "patient"]})
    res = compare_gap(sheet, comments, dataset, iterations=20)
    assert (res["n_doctor"], res["n_patient"]) == (2, 1)
    assert (res["model"]["gap"], res["reference"]["gap"]) == (-2.0, -1.0)


def test_a_single_video_in_a_language_does_not_break_the_p_value():
    from infertility_nlp.task4_features.impact import ols, without_perfect_leverage

    rng = np.random.default_rng(0)
    d = pd.DataFrame({"x": [0, 1] * 20, "language": ["en"] * 20 + ["ar"] * 20}).assign(y=lambda f: f["x"] + rng.normal(0, 0.2, 40))
    lone = pd.concat([d, pd.DataFrame({"x": [1], "language": ["und"], "y": [9.0]})], ignore_index=True)
    formula = "y ~ x + C(language)"
    assert len(without_perfect_leverage(lone, formula)) == 40
    assert ols(lone, formula, "x") == ols(d, formula, "x")


def test_creator_folds_keep_creators_together_and_repeat_exactly():
    from infertility_nlp.task4_features.extract import creator_folds

    groups = np.array([f"c{i % 13}" for i in range(60)])
    a, b = (creator_folds(groups, np.random.default_rng(3)) for _ in range(2))
    assert (a == b).all() and set(a) == set(range(5))
    assert all(len(set(a[groups == g])) == 1 for g in set(groups))
