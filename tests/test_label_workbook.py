import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import label_workbook as lw  # noqa: E402
from collect_tiktok import LABEL_COLUMNS, write_csv  # noqa: E402

A, B, C = "7000000000000000135", "7000000000000000269", "7000000000000000421"


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "processed").mkdir()
    write_csv(tmp_path / "processed/splits.csv", [{"post_id": A, "split": "test"}, {"post_id": B, "split": "train"},
                                                 {"post_id": C, "split": "train"}], ["post_id", "split"])
    row = {"url": "https://example.com/v", "caption": "=IVF, يا رب", "bio": "b", "content_type": "promotion",
           "presenter_type": "coach", "label_source": "ai"}
    write_csv(tmp_path / "labels_to_fill.csv", [{**row, "post_id": f"id_{p}", "check": c}
                                               for p, c in ((A, ""), (B, "yes"), (C, ""))], LABEL_COLUMNS)
    write_csv(tmp_path / "task4_gold_sample.csv", [{"post_id": p, "text": f"text {p}"} for p in (A, B)], lw.TASK4_COLUMNS)
    write_csv(tmp_path / "comment_sentiment_sample.csv", [{"comment_id": A, "post_id": B, "text": "?"}],
              ["comment_id", "post_id", "text", "manual_label", "notes"])
    knowledge = tmp_path / "guidelines.jsonl"
    knowledge.write_text(json.dumps({"id": "G01", "statement": "s", "source": "w"}), encoding="utf-8")
    lw.make(tmp_path, knowledge)
    return tmp_path


def fill(folder, tab, row, **values):
    book = load_workbook(folder / lw.WORKBOOK)
    names = [c.value for c in book[tab][1]]
    for name, value in values.items():
        book[tab].cell(row, names.index(name) + 1).value = value
    book.save(folder / lw.WORKBOOK)


def test_workbook_holds_test_and_flagged_videos_with_exact_ids(folder):
    ids = [r["id"] for r in lw._rows(load_workbook(folder / lw.WORKBOOK), lw.VIDEO_TAB)]
    assert ids == [f"id_{A}", f"id_{B}"]


def test_filled_rows_come_back_and_unfinished_rows_do_not(folder):
    fill(folder, lw.VIDEO_TAB, 2, content_type="personal_story", presenter_type="patient", checked="yes")
    fill(folder, lw.TASK4_TAB, 2, need_emotional="x", journey_stage="not_applicable", claim_credibility="no_claim")
    fill(folder, lw.TASK4_TAB, 3, need_emotional="x")
    fill(folder, lw.COMMENT_TAB, 2, manual_label="neutral")
    assert lw.read(folder) == {"videos": 1, "task4": 1, "comments": 1}
    labels = pd.read_csv(folder / "checked/labels_to_fill.csv", dtype=str).set_index("post_id")
    assert labels.loc[f"id_{A}", ["content_type", "presenter_type", "label_source"]].tolist() == ["personal_story", "patient", "human"]
    assert labels.loc[f"id_{B}", "label_source"] == "ai"
    task4 = pd.read_csv(folder / "checked/task4_gold_sample.csv", dtype=str)
    assert task4.loc[0, ["need_emotional", "need_cognitive"]].tolist() == ["1", "0"]


def test_empty_task4_sheet_is_not_written(folder):
    lw.read(folder)
    assert not (folder / "checked/task4_gold_sample.csv").exists()


def test_wrong_label_is_refused(folder):
    fill(folder, lw.COMMENT_TAB, 2, manual_label="happy")
    with pytest.raises(SystemExit, match="happy"):
        lw.read(folder)


def test_make_never_replaces_a_workbook(folder):
    with pytest.raises(SystemExit, match="already exists"):
        lw.make(folder, folder / "guidelines.jsonl")
