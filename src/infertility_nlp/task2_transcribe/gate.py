"""Voice-activity / music gate run BEFORE Whisper.

Many infertility TikToks are music under on-screen text. Whisper hallucinates lyrics on those, so we
measure how much of the clip is speech and skip transcription below a threshold.

Primary: Silero VAD (bundled with faster-whisper). Fallback: a numpy heuristic based on the ~4 Hz
syllabic modulation of speech energy, which steady music lacks.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)
SR = 16_000


def silero_speech_ratio(audio: np.ndarray, sr: int = SR) -> float:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    stamps = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=300))
    speech = sum(s["end"] - s["start"] for s in stamps)
    return float(speech / max(len(audio), 1))


def heuristic_speech_ratio(audio: np.ndarray, sr: int = SR, frame_ms: int = 25, window_s: float = 1.0) -> float:
    """Share of 1-second windows whose energy envelope shows speech-like 2–8 Hz modulation.

    Speech alternates syllables and pauses ~4 times per second; music beds and silence do not.
    """
    if audio.size == 0:
        return 0.0
    frame = int(sr * frame_ms / 1000)
    n_frames = len(audio) // frame
    if n_frames < 8:
        return 0.0
    frames = audio[: n_frames * frame].reshape(n_frames, frame)
    energy = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    fps = 1000 / frame_ms
    win = int(window_s * fps)
    voiced = 0
    total = 0
    floor = max(np.percentile(energy, 10) * 3, 1e-4)
    for start in range(0, len(energy) - win + 1, win):
        seg = energy[start:start + win]
        total += 1
        if seg.mean() < floor:
            continue  # silence
        env = seg - seg.mean()
        spectrum = np.abs(np.fft.rfft(env)) ** 2
        freqs = np.fft.rfftfreq(len(env), d=1 / fps)
        band = spectrum[(freqs >= 2) & (freqs <= 8)].sum()
        ratio = band / (spectrum[1:].sum() + 1e-12)
        depth = seg.std() / (seg.mean() + 1e-12)  # modulation depth: speech dips between syllables
        if ratio > 0.5 and depth > 0.35:
            voiced += 1
    return voiced / max(total, 1)


def speech_ratio(audio: np.ndarray, sr: int = SR) -> tuple[float, str]:
    try:
        return silero_speech_ratio(audio, sr), "silero"
    except Exception as exc:  # faster-whisper missing or VAD model unavailable
        log.warning("Silero VAD unavailable (%s); using the weaker heuristic gate", exc)
        return heuristic_speech_ratio(audio, sr), "heuristic"


def gate_decision(ratio: float, threshold: float) -> str:
    return "speech" if ratio >= threshold else "no_speech"
