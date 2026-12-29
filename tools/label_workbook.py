"""One Excel workbook for all hand labels, with dropdowns and ids that Excel cannot damage.

    python label_workbook.py make  FOLDER   # sheets in FOLDER -> LABEL_WORKBOOK.xlsx and GUIDELINES_TO_CHECK.xlsx
    python label_workbook.py read  FOLDER   # filled workbook -> FOLDER/checked/*.csv (the original files stay as they are)
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from collect_tiktok import CONTENT_TYPES, LABEL_COLUMNS, PRESENTER_TYPES, SKIP, plain_id, read_csv, write_csv

WORKBOOK, GUIDELINES = "LABEL_WORKBOOK.xlsx", "GUIDELINES_TO_CHECK.xlsx"
VIDEO_TAB, TASK4_TAB, COMMENT_TAB = "1 Video labels", "2 Task 4 features", "3 Comments"
SENTIMENTS = ["positive", "neutral", "negative", "unclear"]
JOURNEY = ["before_treatment", "during_treatment", "after_treatment", "not_applicable"]
CREDIBILITY = ["accurate", "misleading", "no_claim"]
TICKS = [f"need_{n}" for n in ("behavioural", "relational", "emotional", "cognitive")] + \
        [f"emo_{e}" for e in ("grief", "hope", "anxiety", "coping")]
TASK4_COLUMNS = ["post_id", "text", *TICKS, "journey_stage", "claim_credibility", "entities"]
HEADER, TO_FILL = PatternFill("solid", fgColor="5B2245"), PatternFill("solid", fgColor="FFF6D6")
MAX_CELL, SHUFFLE_SEED = 32000, 42

HELP = [
    ("HOW TO USE", "Fill only the yellow cells. Click a yellow cell and choose from its list. Save with Ctrl+S and keep the file name."),
    (VIDEO_TAB, "Use the caption, the bio and what is said in the video. Never judge a person by face or appearance (ethics rule). If both labels are right, set checked = yes. If one is wrong, change it, then set checked = yes. "
                "Choose skip if the video is not about infertility."),
    ("medical_education", "Explains medical facts, tests or treatments."),
    ("personal_story", "The creator's own fertility journey, results or events."),
    ("emotional_support", "Comfort or encouragement for people who struggle."),
    ("promotion", "Advertises a clinic, product, service or offer."),
    ("lifestyle_tips", "Advice on diet, exercise, sleep, stress or habits."),
    ("humor_entertainment", "Jokes, memes or skits."),
    ("patient / doctor", "patient: a person or couple with infertility. doctor: a physician, embryologist or other clinician."),
    ("coach / clinic_brand / other", "coach: fertility, nutrition or wellness coach. clinic_brand: a clinic or company account. other: anyone else."),
    (TASK4_TAB, "Read the text only. Put x where the answer is yes and leave the cell empty for no. Then always choose "
                "journey_stage and claim_credibility. A row counts only when both are chosen."),
    ("need_behavioural", "Gives practical advice: food, exercise, sleep, habits."),
    ("need_relational", "About partner, family, friends or what people say."),
    ("need_emotional", "Addresses feelings: comfort, hope, pain."),
    ("need_cognitive", "Gives information: explains a test, a cause or a treatment."),
    ("emo_grief / emo_hope", "grief: sadness or loss is expressed. hope: optimism is expressed."),
    ("emo_anxiety / emo_coping", "anxiety: fear or worry is expressed. coping: a way of dealing with it is described."),
    ("journey_stage", "Where the person in the video is: before, during or after treatment. General information: not_applicable."),
    ("claim_credibility", "accurate: its medical claims fit the guidelines. misleading: a claim goes against them. no_claim: no medical claim. "
                          "Not sure about a claim? Ask the clinical supervisor."),
    (COMMENT_TAB, "Judge each comment on its own. A plain question is neutral. Sarcasm against the creator is negative. "
                  "Use unclear only when it cannot be understood."),
]


def _clean(value: object) -> str:
    return ILLEGAL_CHARACTERS_RE.sub("", str(value or ""))[:MAX_CELL]


def _add_tab(book: Workbook, title: str, columns: list[str], rows: list[list[str]], widths: dict[str, int],
             choices: dict[str, list[str]]) -> None:
    ws = book.create_sheet(title)
    ws.append(columns)
    for cell in ws[1]:
        cell.font, cell.fill = Font(bold=True, color="FFFFFF"), HEADER
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for r, row in enumerate(rows, start=2):
        for c, value in enumerate(row, start=1):
            cell = ws.cell(r, c)
            cell.value = _clean(value) or None
            if cell.value:
                cell.data_type = "s"  # a caption starting with = is text, not a formula
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if columns[c - 1] == "url" and value:
                cell.hyperlink, cell.font = value, Font(color="0563C1", underline="single")
            if columns[c - 1] in choices or columns[c - 1] == "notes":
                cell.fill = TO_FILL
        ws.row_dimensions[r].height = 90
    for c, name in enumerate(columns, start=1):
        letter = get_column_letter(c)
        ws.column_dimensions[letter].width = widths.get(name, 14)
        if name in choices:
            rule = DataValidation(type="list", formula1=f'"{",".join(choices[name])}"', allow_blank=True,
                                  showErrorMessage=True, errorTitle="Not in the list", error="Choose a value from the list.")
            ws.add_data_validation(rule)
            rule.add(f"{letter}2:{letter}{len(rows) + 1}")
    ws.column_dimensions["A"].hidden = True
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions


def make(folder: Path, knowledge: Path) -> None:
    for name in (WORKBOOK, GUIDELINES):
        if (folder / name).exists():
            raise SystemExit(f"{name} already exists. It may hold finished labels, so it is not replaced.")
    test_ids = {plain_id(r["post_id"]) for r in read_csv(folder / "processed" / "splits.csv") if r["split"] == "test"}
    videos = [r for r in read_csv(folder / "labels_to_fill.csv") if r["check"] == "yes" or plain_id(r["post_id"]) in test_ids]
    videos.sort(key=lambda r: plain_id(r["post_id"]) not in test_ids)  # the test videos decide the scores, so they come first
    task4 = read_csv(folder / "task4_gold_sample.csv")
    random.Random(SHUFFLE_SEED).shuffle(task4)  # so that a half-finished sheet still covers every kind of video
    comments = read_csv(folder / "comment_sentiment_sample.csv")

    book = Workbook()
    ws = book.active
    ws.title = "START HERE"
    for name, text in HELP:
        ws.append([name, text])
        ws.cell(ws.max_row, 1).font = Font(bold=True)
        for cell in ws[ws.max_row]:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        if name[0].isdigit() or name.isupper():
            for cell in ws[ws.max_row]:
                cell.fill = TO_FILL
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 30, 110
    _add_tab(book, VIDEO_TAB, ["id", "url", "caption", "bio", "content_type", "presenter_type", "checked"],
             [[f"id_{plain_id(r['post_id'])}", r["url"], r["caption"], r["bio"], r["content_type"], r["presenter_type"], ""]
              for r in videos],
             {"url": 30, "caption": 60, "bio": 35, "content_type": 22, "presenter_type": 16},
             {"content_type": [*CONTENT_TYPES, SKIP], "presenter_type": PRESENTER_TYPES, "checked": ["yes"]})
    _add_tab(book, TASK4_TAB, ["id", "text", *TICKS, "journey_stage", "claim_credibility"],
             [[f"id_{r['post_id']}", r["text"], *[""] * (len(TICKS) + 2)] for r in task4],
             {"text": 90, "journey_stage": 20, "claim_credibility": 18},
             {**{t: ["x"] for t in TICKS}, "journey_stage": JOURNEY, "claim_credibility": CREDIBILITY})
    _add_tab(book, COMMENT_TAB, ["id", "text", "manual_label", "notes"],
             [[f"id_{r['comment_id']}", r["text"], "", ""] for r in comments], {"text": 90, "notes": 30},
             {"manual_label": SENTIMENTS})
    book.save(folder / WORKBOOK)

    statements = [json.loads(line) for line in knowledge.read_text(encoding="utf-8").splitlines() if line.strip()]
    review = Workbook()
    review.remove(review.active)
    _add_tab(review, "Statements", ["id", "statement", "source", "url", "our_source_check", "correct", "notes"],
             [[s["id"], s["statement"], s["source"], check.get("url", ""),
               ". ".join(filter(None, [check.get("result", ""), check.get("note", "")])), "", ""]
              for s in statements for check in [s.get("source_check", {})]],
             {"statement": 70, "source": 40, "url": 35, "our_source_check": 45, "notes": 35}, {"correct": ["yes", "no"]})
    review["Statements"].column_dimensions["A"].hidden = False
    review.save(folder / GUIDELINES)
    print(f"{len(videos)} videos, {len(task4)} Task 4 rows, {len(comments)} comments, {len(statements)} statements")


def _rows(book, tab: str) -> list[dict[str, str]]:
    table = list(book[tab].iter_rows(values_only=True))
    return [{k: str(v).strip() if v is not None else "" for k, v in zip(table[0], row)} for row in table[1:] if row[0]]


def _check(row: dict[str, str], column: str, allowed: list[str], tab: str) -> str:
    value = row[column].lower()
    if value not in allowed:
        raise SystemExit(f"{tab}, {row['id']}: {column} is '{row[column]}', it must be one of {allowed}")
    return value


def read(folder: Path) -> dict[str, int]:
    book, out = load_workbook(folder / WORKBOOK), folder / "checked"
    out.mkdir(exist_ok=True)

    checked = {}
    for r in _rows(book, VIDEO_TAB):
        if not r["checked"]:
            continue
        content = _check(r, "content_type", [*CONTENT_TYPES, SKIP], VIDEO_TAB)
        presenter = "" if content == SKIP else _check(r, "presenter_type", PRESENTER_TYPES, VIDEO_TAB)
        checked[plain_id(r["id"])] = {"content_type": content, "presenter_type": presenter, "label_source": "human", "check": ""}
    labels = [{**r, **checked.get(plain_id(r["post_id"]), {})} for r in read_csv(folder / "labels_to_fill.csv")]
    write_csv(out / "labels_to_fill.csv", labels, LABEL_COLUMNS)

    texts = {r["post_id"]: r["text"] for r in read_csv(folder / "task4_gold_sample.csv")}
    task4 = []
    for r in _rows(book, TASK4_TAB):
        if not (r["journey_stage"] and r["claim_credibility"]):
            continue
        pid = plain_id(r["id"])
        task4.append({"post_id": pid, "text": texts[pid], **{t: int(bool(r[t]) and r[t] != "0") for t in TICKS},
                      "journey_stage": _check(r, "journey_stage", JOURNEY, TASK4_TAB),
                      "claim_credibility": _check(r, "claim_credibility", CREDIBILITY, TASK4_TAB), "entities": "", "label_source": "human"})
    if task4:  # an empty sheet would count as finished
        write_csv(out / "task4_gold_sample.csv", task4, [*TASK4_COLUMNS, "label_source"])

    typed = {plain_id(r["id"]): r for r in _rows(book, COMMENT_TAB)}
    comments = []
    for r in read_csv(folder / "comment_sentiment_sample.csv"):
        row = typed.get(r["comment_id"], {})
        label = _check(row, "manual_label", SENTIMENTS, COMMENT_TAB) if row.get("manual_label") else ""
        comments.append({**r, "manual_label": label, "notes": row.get("notes", ""), "label_source": "human" if label else ""})
    write_csv(out / "comment_sentiment_sample.csv", comments, ["comment_id", "post_id", "text", "manual_label", "notes", "label_source"])

    done = {"videos": len(checked), "task4": len(task4), "comments": sum(bool(c["manual_label"]) for c in comments)}
    print(f"finished so far: {done}")
    return done


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("make", "read"):
        raise SystemExit(__doc__)
    target = Path(sys.argv[2])
    if sys.argv[1] == "make":
        make(target, Path(__file__).resolve().parents[1] / "knowledge" / "guidelines.jsonl")
    else:
        read(target)
