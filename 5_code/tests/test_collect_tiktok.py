import csv
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
import collect_tiktok as ct  # noqa: E402

from infertility_nlp.data import io  # noqa: E402

A, B, C = "7301234567890123451", "7301234567890123452", "7301234567890123453"


def fake_fetch(url, media):
    pid = url.rsplit("/", 1)[1]
    if pid == C:
        raise RuntimeError("video is private")
    if media:
        (media / f"{pid}.mp4").write_bytes(b"x")
    return {"description": "أمل, hope\n#ivf #أطفال_الأنابيب", "uploader_id": "secretname", "like_count": 5, "comment_count": 2,
            "repost_count": 1, "view_count": 100, "timestamp": 1700000000}


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "links.txt").write_text(
        "\n".join(f"https://www.tiktok.com/@some.user-1/video/{p}?lang=en" for p in (A, B, A, C)), encoding="utf-8")
    return tmp_path


def label(folder, values, delimiter=","):
    rows = ct.read_csv(folder / "labels_to_fill.csv")
    with (folder / "labels_to_fill.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, ct.LABEL_COLUMNS, delimiter=delimiter)
        w.writeheader()
        w.writerows({**r, "bio": "IVF doctor", "content_type": values[0], "presenter_type": values[1]} for r in rows)


def test_collect_keeps_going_after_a_dead_link_and_hides_the_creator(folder):
    assert ct.collect(folder, True, 0, fake_fetch) == 1
    text = (folder / "videos.csv").read_text(encoding="utf-8-sig")
    assert A in text and B in text and "secretname" not in text
    assert C in (folder / "failed.txt").read_text() and (folder / "media" / f"{A}.mp4").exists()


@pytest.mark.parametrize("delimiter", [",", ";"])
def test_finished_files_load_in_the_pipeline_with_exact_ids(folder, delimiter):
    ct.collect(folder, False, 0, fake_fetch)
    label(folder, ("Medical Education", "Doctor"), delimiter)
    assert ct.finish(folder) == 2
    merged = io.merge_videos_gold(io.load_videos(folder / "videos.csv"), io.load_gold(folder / "gold_labels.csv"))
    assert set(merged["post_id"]) == {A, B}
    assert set(merged["language"]) == {"ar"}  # detected, because the collector does not supply it
    assert merged.loc[0, "views"] == 100 and merged.loc[0, "bio"] == "IVF doctor" and merged.loc[0, "content_type"] == "medical_education"


def test_rerun_keeps_typed_labels(folder):
    ct.collect(folder, False, 0, fake_fetch)
    label(folder, ("promotion", "coach"))
    ct.collect(folder, False, 0, fake_fetch)
    assert {r["content_type"] for r in ct.read_csv(folder / "labels_to_fill.csv")} == {"promotion"}


def test_typo_label_is_rejected(folder):
    ct.collect(folder, False, 0, fake_fetch)
    label(folder, ("promotoin", "coach"))
    with pytest.raises(SystemExit, match="typo"):
        ct.finish(folder)


def write_export(folder, name="dataset_x.csv", pid=A, lang="ar"):
    row = {"id": pid, "webVideoUrl": f"https://www.tiktok.com/@realname/video/{pid}", "text": "line one\nline two #ivf",
           "textLanguage": lang, "authorMeta/name": "realname", "authorMeta/signature": "Fertility doctor",
           "diggCount": "7", "commentCount": "3", "shareCount": "1", "playCount": "900", "createTimeISO": "2026-08-21T14:25:28.000Z"}
    ct.write_csv(folder / name, [row], list(row))


def test_apify_exports_are_merged_with_bios_and_other_languages_dropped(tmp_path):
    write_export(tmp_path, "dataset_1.csv", A)
    write_export(tmp_path, "dataset_2.csv", B)
    write_export(tmp_path, "dataset_3.csv", C, "fr")
    def no_network(url, media):
        raise AssertionError("exported videos must not be fetched")
    assert ct.collect(tmp_path, False, 0, no_network) == 0
    rows = ct.read_csv(tmp_path / "videos.csv")
    assert [r["post_id"] for r in rows] == [A, B] and rows[0]["bio"] == "Fertility doctor" and rows[0]["views"] == "900"
    assert "realname" not in (tmp_path / "videos.csv").read_text(encoding="utf-8-sig")
    assert ct.read_csv(tmp_path / "labels_to_fill.csv")[0]["bio"] == "Fertility doctor"


def test_failed_download_keeps_the_exported_row(tmp_path):
    write_export(tmp_path, pid=C)
    assert ct.collect(tmp_path, True, 0, fake_fetch) == 1
    assert len(ct.read_csv(tmp_path / "videos.csv")) == 1


def test_skip_leaves_the_video_out_of_the_gold_labels(folder):
    ct.collect(folder, False, 0, fake_fetch)
    rows = ct.read_csv(folder / "labels_to_fill.csv")
    rows[0]["content_type"] = "skip"
    rows[1].update(content_type="promotion", presenter_type="coach")
    ct.write_csv(folder / "labels_to_fill.csv", rows, ct.LABEL_COLUMNS)
    assert ct.finish(folder) == 1


def test_excel_damaged_ids_are_rejected(tmp_path):
    write_export(tmp_path, pid="7.67649E+18")
    with pytest.raises(SystemExit, match="Excel"):
        ct.collect(tmp_path, False, 0, fake_fetch)


def test_junk_videos_are_not_downloaded(tmp_path):
    write_export(tmp_path)
    ct.collect(tmp_path, False, 0, fake_fetch)
    rows = ct.read_csv(tmp_path / "labels_to_fill.csv")
    ct.write_csv(tmp_path / "labels_to_fill.csv", [{**rows[0], "content_type": "Skip"}], ct.LABEL_COLUMNS)
    ct.collect(tmp_path, True, 0, fake_fetch)
    assert not list((tmp_path / "media").iterdir())


def test_only_the_sound_is_kept(tmp_path):
    ffmpeg = pytest.importorskip("imageio_ffmpeg").get_ffmpeg_exe()
    video, target = tmp_path / "a.video.mp4", tmp_path / "a.mp4"
    subprocess.run([ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=d=2", "-f", "lavfi", "-i", "sine=d=2", "-c:a", "aac",
                    str(video)], check=True)
    ct.keep_sound_only(video, target)
    probe = subprocess.run([ffmpeg, "-i", str(target)], capture_output=True, text=True).stderr
    assert "Audio:" in probe and "Video:" not in probe and not video.exists()


def test_ai_labels_stay_marked_in_the_gold_file_and_after_collect(folder):
    ct.collect(folder, False, 0, fake_fetch)
    rows = ct.read_csv(folder / "labels_to_fill.csv")
    rows[0].update(content_type="promotion", presenter_type="coach", label_source="ai", check="yes")
    rows[1].update(content_type="promotion", presenter_type="coach")
    ct.write_csv(folder / "labels_to_fill.csv", rows, ct.LABEL_COLUMNS)
    ct.collect(folder, False, 0, fake_fetch)
    ct.finish(folder)
    assert [g["label_source"] for g in ct.read_csv(folder / "gold_labels.csv")] == ["ai", "human"]


def test_report_discloses_ai_labels():
    import pandas as pd
    from infertility_nlp.reporting.report import label_source_lines
    text = " ".join(label_source_lines(pd.DataFrame({"label_source": ["ai", "human"]})))
    assert "1 of 2 reference labels were drafted by an AI" in text
    assert "Limitation" not in " ".join(label_source_lines(pd.DataFrame({"label_source": ["human"]})))


def test_slideshow_sound_in_m4a_is_saved_as_mp4(tmp_path, monkeypatch):
    yt_dlp = pytest.importorskip("yt_dlp")
    ffmpeg = pytest.importorskip("imageio_ffmpeg").get_ffmpeg_exe()

    def fake_download(self, url, download):
        subprocess.run([ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i", "sine=d=1", "-c:a", "aac",
                        str(tmp_path / f"{A}.video.m4a")], check=True)
        return {"id": A}

    monkeypatch.setattr(yt_dlp.YoutubeDL, "extract_info", fake_download)
    ct.fetch("https://example.invalid", tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == [f"{A}.mp4"]
