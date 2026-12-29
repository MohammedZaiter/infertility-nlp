"""Whisper large-v3 transcription (faster-whisper) behind the speech gate, with quality flags.

Flags raised for manual checking:
* low average log-probability or high no-speech probability;
* high compression ratio / repeated n-grams / boilerplate phrases (typical Whisper hallucinations);
* Arabic with low language confidence (dialect — Whisper is weaker than on MSA).
"""
from __future__ import annotations

import ctypes
import logging
import re
import site
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .gate import SR, gate_decision, speech_ratio

log = logging.getLogger(__name__)
MAX_INITIAL_FAILURES = 5
MEDIA_EXT = (".mp4", ".m4a", ".mp3", ".wav", ".webm", ".aac", ".ogg")
HALLUCINATION_PHRASES = re.compile(
    r"(thanks? for watching|subscribe to|like and subscribe|♪|\bmusic\b\s*$|amara\.org|subtitles by|"
    r"اشتركوا في القناة|ترجمة نانسي)", re.IGNORECASE)


@dataclass
class TranscriptRecord:
    post_id: str
    transcript: str = ""
    language: str = ""
    language_prob: float = float("nan")
    speech_ratio: float = float("nan")
    gate_backend: str = ""
    gate_decision: str = ""
    avg_logprob: float = float("nan")
    no_speech_prob: float = float("nan")
    compression_ratio: float = float("nan")
    hallucination_flag: bool = False
    needs_manual_check: bool = False
    check_reason: str = ""
    source: str = "whisper"


def compression_ratio(text: str) -> float:
    """Length before / after compression, with one byte per character.

    UTF-8 spends two bytes on each Arabic letter, which inflates the ratio and flags normal Arabic speech.
    """
    raw = bytes(ord(char) & 0xFF for char in text)
    return len(raw) / max(len(zlib.compress(raw)), 1) if raw else 0.0


def repeated_ngram_share(text: str, n: int = 3) -> float:
    toks = text.lower().split()
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    if not grams:
        return 0.0
    return 1 - len(set(grams)) / len(grams)


def looks_hallucinated(text: str, max_compression: float = 2.4) -> bool:
    if not text.strip():
        return False
    return (compression_ratio(text) > max_compression or repeated_ngram_share(text) > 0.5
            or bool(HALLUCINATION_PHRASES.search(text)))


def quality_flags(rec: TranscriptRecord, cfg: dict) -> TranscriptRecord:
    reasons = []
    if rec.gate_decision == "speech":
        if rec.avg_logprob < cfg["low_confidence_logprob"]:
            reasons.append("low_logprob")
        if rec.no_speech_prob > cfg["max_no_speech_prob"]:
            reasons.append("high_no_speech_prob")
        if looks_hallucinated(rec.transcript, cfg["max_compression_ratio"]):
            rec.hallucination_flag = True
            reasons.append("hallucination_pattern")
        if rec.language == "ar" and (rec.language_prob < 0.85 or rec.avg_logprob < -0.7):
            reasons.append("arabic_dialect_low_confidence")
    rec.needs_manual_check = bool(reasons)
    rec.check_reason = "|".join(reasons)
    return rec


def preload_cuda12_blas() -> bool:
    """CTranslate2 opens ``libcublas.so.12`` by name, but images built for CUDA 13 only ship version 13.

    The ``nvidia-cublas-cu12`` wheel provides it; loading it here first lets CTranslate2 find it.
    """
    for root in site.getsitepackages():
        lib = Path(root) / "nvidia" / "cublas" / "lib"
        if (lib / "libcublas.so.12").exists():
            for name in ("libcublasLt.so.12", "libcublas.so.12"):
                ctypes.CDLL(str(lib / name), mode=ctypes.RTLD_GLOBAL)
            return True
    return False


class WhisperTranscriber:
    def __init__(self, model_size: str, device: str = "auto", compute_type: str = "int8"):
        from faster_whisper import WhisperModel

        if device != "cpu":
            preload_cuda12_blas()
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def __call__(self, audio: np.ndarray) -> dict:
        segments, info = self.model.transcribe(
            audio, beam_size=5, vad_filter=True, condition_on_previous_text=False,  # limits run-on hallucination
            temperature=(0.0, 0.2, 0.4), compression_ratio_threshold=2.4, no_speech_threshold=0.6,
        )
        segs = list(segments)
        text = " ".join(s.text.strip() for s in segs).strip()
        weights = np.array([max(s.end - s.start, 1e-3) for s in segs]) if segs else np.array([1.0])
        return {
            "transcript": text, "language": info.language, "language_prob": float(info.language_probability),
            "avg_logprob": float(np.average([s.avg_logprob for s in segs], weights=weights)) if segs else float("nan"),
            "no_speech_prob": float(np.average([s.no_speech_prob for s in segs], weights=weights)) if segs else 1.0,
            "compression_ratio": compression_ratio(text),
        }


def load_audio(path: Path) -> np.ndarray:
    """Decode the first audio track to 16 kHz mono float32.

    Uses PyAV directly: faster-whisper 1.2.1's own ``decode_audio`` passes ``metadata_errors``, an
    argument that recent PyAV releases removed, so it fails on every file.
    """
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
    chunks = []
    with av.open(str(path)) as container:
        for packet in container.demux(audio=0):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:  # skip a damaged packet, keep the rest of the clip
                continue
            for frame in frames:
                frame.pts = None
                chunks += [out.to_ndarray().reshape(-1) for out in resampler.resample(frame)]
        chunks += [out.to_ndarray().reshape(-1) for out in resampler.resample(None)]
    if not chunks:
        raise ValueError(f"No audio decoded from {path.name}")
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def find_media(media_dir: Path, post_id: str) -> Path | None:
    for ext in MEDIA_EXT:
        p = media_dir / f"{post_id}{ext}"
        if p.exists():
            return p
    return None


def transcribe_all(post_ids: list[str], media_dir: Path, out_path: Path, cfg: dict) -> pd.DataFrame:
    """Gate + transcribe each available media file.

    Resumable: finished post ids are skipped, failed ones are tried again. Stops if the first
    ``MAX_INITIAL_FAILURES`` files all fail, because that means the setup is broken, not the files.
    """
    done = pd.read_csv(out_path, dtype={"post_id": str}) if out_path.exists() else pd.DataFrame()
    if not done.empty:
        done = done[~done["check_reason"].fillna("").str.startswith("error:")]
    finished = set(done["post_id"]) if not done.empty else set()
    todo = [(p, find_media(media_dir, p)) for p in post_ids if p not in finished]
    todo = [(p, m) for p, m in todo if m is not None]
    if not todo:
        log.info("No new media files to transcribe in %s", media_dir)
        return done
    model = WhisperTranscriber(cfg["whisper_model"], cfg.get("device", "auto"), cfg.get("compute_type", "int8"))
    records, failures = [], 0
    for i, (pid, path) in enumerate(todo, 1):
        rec = TranscriptRecord(post_id=pid)
        try:
            audio = load_audio(path)
            rec.speech_ratio, rec.gate_backend = speech_ratio(audio)
            rec.gate_decision = gate_decision(rec.speech_ratio, cfg["speech_ratio_threshold"])
            if rec.gate_decision == "speech":
                for k, v in model(audio).items():
                    setattr(rec, k, v)
            rec = quality_flags(rec, cfg)
        except Exception as exc:
            log.error("Transcription failed for %s: %s", pid, exc)
            rec.needs_manual_check, rec.check_reason = True, f"error:{type(exc).__name__}"
            failures += 1
            if failures == i == min(MAX_INITIAL_FAILURES, len(todo)):
                raise RuntimeError(f"The first {i} files all failed to transcribe; last error: {exc}") from exc
        records.append(asdict(rec))
        if i % 25 == 0 or i == len(todo):
            pd.concat([done, pd.DataFrame(records)], ignore_index=True).to_csv(out_path, index=False)
            log.info("Processed %d / %d (%d failed)", i, len(todo), failures)
    return pd.read_csv(out_path, dtype={"post_id": str})


def transcripts_from_metadata(videos: pd.DataFrame) -> pd.DataFrame:
    """When transcripts already exist in the metadata (or in demo mode), wrap them in the same schema."""
    rows = []
    for _, v in videos.iterrows():
        text = str(v.get("transcript", "") or "")
        has_speech = bool(text.strip())
        rows.append(asdict(TranscriptRecord(
            post_id=v["post_id"], transcript=text, gate_decision="speech" if has_speech else "no_speech",
            speech_ratio=1.0 if has_speech else 0.0, gate_backend="provided",
            hallucination_flag=looks_hallucinated(text), source="provided")))
    return pd.DataFrame(rows)
