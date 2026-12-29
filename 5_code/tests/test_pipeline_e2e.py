"""End-to-end: the whole CPU-only path (no downloads) on a small synthetic batch in a temp folder."""
import json

import pandas as pd

from infertility_nlp.config import PROJECT_ROOT
from infertility_nlp.pipeline import main


def test_pipeline_runs_end_to_end(tmp_path):
    sets = [f"paths.{k}={tmp_path / k}" for k in
            ("raw_dir", "interim_dir", "processed_dir", "annotation_dir", "media_dir", "models_dir", "outputs_dir")]
    sets += [f"paths.knowledge_dir={PROJECT_ROOT / 'knowledge'}", "task1.sentiment_backend=lexicon",
             "task3.bootstrap_iterations=50", "task4.gold_sample_size=120"]
    common = ["--set", *sets]
    main(["demo-data", "--n-videos", "300", *common])
    for stage in ("prepare", "task1", "task2"):
        main([stage, *common])
    main(["task3", "--models", "majority", "keyword", "tfidf_lr", *common])
    main(["task4", *common])
    main(["report", *common])

    scores = pd.read_csv(tmp_path / "outputs_dir" / "task3" / "scores.csv")
    overall = scores[scores["subset"].isna()]
    for task in ("content_type", "presenter_type"):
        s = overall[overall["task"] == task].set_index("model")["macro_f1"]
        assert s["tfidf_lr"] > s["majority"]  # trained model beats the trivial baseline
    impact = json.loads((tmp_path / "outputs_dir" / "task4" / "impact_results.json").read_text())
    assert {"q1", "q2", "q3", "q4", "multiple_testing"} <= set(impact)
    report = (tmp_path / "outputs_dir" / "reports" / "EVALUATION_REPORT.md").read_text(encoding="utf-8")
    assert "SYNTHETIC DEMO RUN" in report and "Task 3" in report
    assert any((tmp_path / "outputs_dir" / "figures").glob("*.png"))
