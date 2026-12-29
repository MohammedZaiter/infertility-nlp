"""Turn a list of TikTok links into videos.csv and gold_labels.csv. Needs only: pip install "yt-dlp[default,curl-cffi]" imageio-ffmpeg

    python collect_tiktok.py collect            # Apify exports (dataset_*.csv) and/or links.txt -> videos.csv + labels_to_fill.csv
    python collect_tiktok.py collect --videos   # the same, and saves the SOUND of each video as media/<post_id>.mp4 for Whisper
    python collect_tiktok.py finish             # filled labels_to_fill.csv -> gold_labels.csv, adds bios to videos.csv

Run it inside the folder that holds the Apify exports (dataset_*.csv, any number of them) and/or links.txt (one link
per line). Safe to re-run: finished videos are skipped and labels you already typed are kept. Creator names are not
written to videos.csv, only a code. Type "skip" as content_type for unrelated videos.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

CONTENT_TYPES = ["medical_education", "personal_story", "emotional_support", "promotion", "lifestyle_tips",
                 "humor_entertainment"]
PRESENTER_TYPES = ["patient", "doctor", "coach", "clinic_brand", "other"]
VIDEO_COLUMNS = ["post_id", "caption", "hashtags", "bio", "author_id", "likes", "comments", "shares", "views",
                 "post_date"]
LABEL_COLUMNS = ["post_id", "url", "caption", "bio", "content_type", "presenter_type", "label_source", "check"]
LABEL_SOURCES = ["human", "ai"]
SKIP = "skip"
KEEP_LANGUAGES = {"en", "ar", "un", ""}  # un = TikTok could not tell; the project covers English and Arabic
MIN_PER_CLASS = 10
PAUSE_SECONDS = 2.0


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8-sig")
    delimiter = ";" if text.split("\n", 1)[0].count(";") > text.split("\n", 1)[0].count(",") else ","  # some Excels use ;
    return list(csv.DictReader(text.splitlines(keepends=True), delimiter=delimiter))


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as fh:  # utf-8-sig: Excel shows Arabic correctly
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def excel_safe_id(value: str) -> str:
    """Post ids are stored as id_<digits> in the sheet, because Excel rounds 19-digit numbers."""
    return f"id_{value}"


def plain_id(value: str) -> str:
    return re.sub(r"^id_", "", str(value).strip())


def author_code(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()[:16] if name else ""


def read_exports(folder: Path) -> tuple[dict[str, dict], dict[str, str]]:
    """Apify hashtag-scraper exports -> (rows for videos.csv, links), both by post_id."""
    videos, links, dropped = {}, {}, Counter()
    for path in sorted(folder.glob("dataset_*.csv")):
        for r in read_csv(path):
            pid = r.get("id", "")
            if not re.fullmatch(r"\d{15,}", pid) or not r.get("webVideoUrl"):
                raise SystemExit(f"{path.name}: unexpected video id or link {pid!r}. Export it again from Apify as CSV, and "
                                 "do not open and save it in Excel.")
            if r.get("textLanguage", "") not in KEEP_LANGUAGES:
                dropped[r["textLanguage"]] += 1
                continue
            text = r.get("text", "")
            links[pid] = r["webVideoUrl"]
            videos[pid] = {
                "post_id": pid, "caption": " ".join(text.split()), "hashtags": " ".join(re.findall(r"#\w+", text)),
                "bio": " ".join(r.get("authorMeta/signature", "").split()), "author_id": author_code(r.get("authorMeta/name", "")),
                "likes": r.get("diggCount") or 0, "comments": r.get("commentCount") or 0, "shares": r.get("shareCount") or 0,
                "views": r.get("playCount") or 0, "post_date": r.get("createTimeISO", "")[:10]}
    if videos:
        print(f"Apify exports: {len(videos)} videos kept, dropped by language: {dict(dropped) or 'none'}")
    return videos, links


def read_links(path: Path) -> dict[str, str]:
    """post_id -> clean link, duplicates removed."""
    if not path.exists() or not path.read_text(encoding="utf-8-sig").strip():
        return {}
    found = re.findall(r"https?://(?:www\.|m\.)?tiktok\.com/(@[\w.\-]*)/video/(\d+)", path.read_text(encoding="utf-8-sig"))
    if not found:
        raise SystemExit("No links like https://www.tiktok.com/@name/video/123 in links.txt. Short vm.tiktok.com links "
                         "do not work: open them in a browser and copy the long address.")
    return {pid: f"https://www.tiktok.com/{user}/video/{pid}" for user, pid in found}


def to_row(info: dict, post_id: str) -> dict:
    caption = info.get("description") or info.get("title") or ""
    author = str(info.get("uploader_id") or info.get("uploader") or "")
    stamp = info.get("timestamp")
    return {
        "post_id": post_id, "caption": " ".join(caption.split()), "hashtags": " ".join(re.findall(r"#\w+", caption)),
        "bio": "", "author_id": author_code(author),
        "likes": info.get("like_count") or 0, "comments": info.get("comment_count") or 0,
        "shares": info.get("repost_count") or 0, "views": info.get("view_count") or 0,
        "post_date": datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y-%m-%d") if stamp else "",
    }


def keep_sound_only(video: Path, target: Path) -> None:
    """Copy the audio track into target and delete the video: small to upload, and no faces are stored."""
    import imageio_ffmpeg

    partial = target.with_suffix(".tmp.mp4")
    done = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video), "-vn", "-c:a", "copy",
                           str(partial)], capture_output=True, text=True, errors="replace")
    if done.returncode != 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"no usable sound: {done.stderr.strip()[:150]}")
    partial.replace(target)
    video.unlink()


def fetch(url: str, media_dir: Path | None) -> dict:
    import yt_dlp

    options = {"quiet": True, "noprogress": True, "no_warnings": True, "retries": 3}
    if media_dir:
        options.update(outtmpl=str(media_dir / "%(id)s.video.%(ext)s"), format="worst[ext=mp4]/worst")
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=media_dir is not None)
    if media_dir:
        # photo slideshows arrive as .m4a or .mp3 instead of .mp4
        downloaded = [p for p in media_dir.glob(f"{info['id']}.video.*") if p.suffix != ".part"]
        if not downloaded:
            raise RuntimeError("nothing was downloaded")
        keep_sound_only(downloaded[0], media_dir / f"{info['id']}.mp4")
    return info


def save(folder: Path, videos: dict[str, dict], links: dict[str, str]) -> None:
    write_csv(folder / "videos.csv", list(videos.values()), VIDEO_COLUMNS)
    typed = {plain_id(r["post_id"]): r for r in read_csv(folder / "labels_to_fill.csv")}
    sheet = [{"post_id": excel_safe_id(pid), "url": links.get(pid, typed.get(pid, {}).get("url", "")),
              "caption": v["caption"], "bio": typed.get(pid, {}).get("bio") or v["bio"],
             **{c: typed.get(pid, {}).get(c, "") for c in LABEL_COLUMNS[4:]}}
             for pid, v in videos.items()]
    write_csv(folder / "labels_to_fill.csv", sheet, LABEL_COLUMNS)


def collect(folder: Path, with_videos: bool, pause: float = PAUSE_SECONDS, fetcher=fetch) -> int:
    """Returns the number of failed links."""
    exported, export_links = read_exports(folder)
    links = {**read_links(folder / "links.txt"), **export_links}
    if not links:
        raise SystemExit("Nothing to do: put an Apify export (dataset_*.csv) or a links.txt in this folder.")
    videos = {**{plain_id(r["post_id"]): r for r in read_csv(folder / "videos.csv")}, **exported}
    media = folder / "media" if with_videos else None
    if media:
        media.mkdir(exist_ok=True)
    junk = {plain_id(r["post_id"]) for r in read_csv(folder / "labels_to_fill.csv") if clean_label(r["content_type"]) == SKIP}
    todo = [p for p in links if p not in junk and ( p not in videos or (media and not (media / f"{p}.mp4").exists()))]
    print(f"{len(links)} links, {len(todo)} to do")
    failed = []
    for i, pid in enumerate(todo, 1):
        try:
            row = to_row(fetcher(links[pid], media), pid)
            if pid not in exported:
                videos[pid] = {**row, "bio": videos.get(pid, {}).get("bio", "")}
            print(f"[{i}/{len(todo)}] ok   {pid}")
        except Exception as exc:  # one dead or private video must not stop the rest
            failed.append(f"{links[pid]}\t{str(exc).splitlines()[0][:200]}")
            print(f"[{i}/{len(todo)}] FAIL {pid}: {str(exc).splitlines()[0][:120]}")
        if i % 10 == 0:
            save(folder, videos, links)
        time.sleep(pause)
    save(folder, videos, links)
    (folder / "failed.txt").write_text("\n".join(failed), encoding="utf-8")
    print(f"\nSaved {len(videos)} videos in videos.csv. Failed: {len(failed)} (see failed.txt)")
    print("Next: fill content_type and presenter_type in labels_to_fill.csv (content_type = skip for unrelated videos), "
          "then run: collect_tiktok.py finish")
    return len(failed)


def clean_label(value: str) -> str:
    return re.sub(r"[\s/\-]+", "_", (value or "").strip().lower())


def finish(folder: Path) -> int:
    """Returns the number of labelled videos."""
    sheet = {plain_id(r["post_id"]): r for r in read_csv(folder / "labels_to_fill.csv")}
    videos = read_csv(folder / "videos.csv")
    if not sheet or not videos:
        raise SystemExit("Run 'collect' first.")
    unknown_ids = set(sheet) - {plain_id(v["post_id"]) for v in videos}
    if unknown_ids:
        raise SystemExit(f"These ids in labels_to_fill.csv are not in videos.csv, do not edit post_id: {sorted(unknown_ids)[:5]}")
    gold, wrong, skipped = [], [], 0
    for pid, r in sheet.items():
        content, presenter = clean_label(r["content_type"]), clean_label(r["presenter_type"])
        if content == SKIP:
            skipped += 1
            continue
        if not content or not presenter:
            continue
        if content not in CONTENT_TYPES or presenter not in PRESENTER_TYPES:
            wrong.append(f"{pid}: {content} / {presenter}")
        source = r.get("label_source", "").strip().lower() or "human"
        if source not in LABEL_SOURCES:
            wrong.append(f"{pid}: label_source must be one of {LABEL_SOURCES}, found {source!r}")
        gold.append({"post_id": pid, "content_type": content, "presenter_type": presenter, "label_source": source})
    if wrong:
        raise SystemExit("Labels not in the list (typo?):\n  " + "\n  ".join(wrong[:20])
                         + f"\ncontent_type: {CONTENT_TYPES}\npresenter_type: {PRESENTER_TYPES}")
    if not gold:
        raise SystemExit("No row has both content_type and presenter_type filled in yet.")
    write_csv(folder / "videos.csv", [{**v, "bio": sheet.get(plain_id(v["post_id"]), {}).get("bio", "")} for v in videos],
              VIDEO_COLUMNS)
    write_csv(folder / "gold_labels.csv", gold, ["post_id", "content_type", "presenter_type", "label_source"])
    print(f"gold_labels.csv written: {len(gold)} labelled, {skipped} skipped, "
          f"{len(sheet) - len(gold) - skipped} not finished")
    print(f"  labelled by: {dict(Counter(g['label_source'] for g in gold))}")
    for column in ("content_type", "presenter_type"):
        counts = Counter(g[column] for g in gold)
        print(f"  {column}: {dict(counts)}")
        rare = [k for k, n in counts.items() if n < MIN_PER_CLASS]
        if rare:
            print(f"  WARNING: fewer than {MIN_PER_CLASS} videos for {rare}. Collect more of these.")
    print("Upload videos.csv and gold_labels.csv (and media/, if any) to a PRIVATE Kaggle dataset.")
    return len(gold)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["collect", "finish"])
    parser.add_argument("--videos", action="store_true", help="also save the sound of each video for Whisper")
    args = parser.parse_args()
    folder = Path.cwd()
    if args.step == "collect":
        collect(folder, args.videos)
    else:
        finish(folder)


if __name__ == "__main__":
    main()
