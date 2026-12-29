import numpy as np
import pandas as pd
import pytest

from infertility_nlp.task1_comments import aggregate, scrape, sentiment, text, validate
from infertility_nlp.task2_transcribe import gate, transcribe


# ---------------------------------------------------------------- Task 1
@pytest.mark.parametrize("comment,expected", [
    ("Sending you so much love ❤️", "positive"),
    ("This is misinformation", "negative"),
    ("Wow thanks for the totally original advice 🙄", "negative"),  # sarcasm at the creator
    ("Great, another clinic ad", "negative"),
    ("What clinic is this?", "neutral"),
    ("🙏🙏", "positive"),  # emoji-only still carries sentiment
    ("...", "unclear"),
    ("الله يرزقك يا رب", "positive"),
    ("كلام غير صحيح", "negative"),
    ("this is not helpful", "negative"),  # negation flips polarity
])
def test_lexicon_sentiment(comment, expected):
    assert sentiment.lexicon_sentiment(comment)[0] == expected


def test_language_detection():
    assert text.detect_language("hello there") == "en"
    assert text.detect_language("مرحبا بك") == "ar"
    assert text.detect_language("🙏🙏") == "und"


def test_reply_depths_handles_roots_chains_orphans_and_cycles():
    c = pd.DataFrame({"comment_id": ["a", "b", "c", "d", "e", "f"],
                      "parent_id": ["", "a", "b", "zzz", "f", "e"]})
    assert aggregate.reply_depths(c).tolist()[:4] == [0, 1, 2, 1]
    assert set(aggregate.reply_depths(c).tolist()[4:]) <= {0, 1}  # cycle terminates


def test_video_features_math():
    c = pd.DataFrame({"post_id": ["p"] * 5, "comment_id": list("abcde"), "parent_id": ["", "a", "", "", ""],
                      "likes": [1, 0, 2, 0, 0],
                      "sentiment": ["positive", "positive", "negative", "neutral", "unclear"]})
    f = aggregate.video_features(c, ["p", "q"]).set_index("post_id")
    assert f.loc["p", "n_comments"] == 5
    assert f.loc["p", "share_positive"] == pytest.approx(0.4)
    assert f.loc["p", "net_support"] == pytest.approx((2 - 1) / 4)  # unclear excluded from denominator
    assert f.loc["p", "max_reply_depth"] == 1
    assert f.loc["q", "n_comments"] == 0


def test_apify_items_are_normalised_and_pseudonymised():
    items = [{"cid": "1", "text": "hi @amy", "diggCount": 3, "replyCommentTotal": 1, "uniqueId": "amy",
              "createTimeISO": "2024-01-01T00:00:00Z", "videoWebUrl": "https://www.tiktok.com/@x/video/999?lang=en"},
             {"cid": "2", "text": "reply", "repliesToId": "1", "uniqueId": "bob", "postId": "999"}]
    df = scrape.normalise_items(items)
    assert df["post_id"].tolist() == ["999", "999"]
    assert df.loc[1, "parent_id"] == "1"
    assert not df["author_hash"].str.contains("amy|bob").any()
    assert "@amy" not in df.loc[0, "text"]


def test_validation_sample_and_agreement(tmp_path):
    classified = pd.DataFrame({"comment_id": [str(i) for i in range(100)], "post_id": "p", "text": "x",
                               "sentiment": ["positive"] * 50 + ["negative"] * 50})
    sheet = validate.export_sample(classified, tmp_path / "s.csv", 0.1, 0)
    assert len(sheet) == 10 and "sentiment" not in sheet.columns  # blind: model output hidden
    sheet["manual_label"] = classified.set_index("comment_id").loc[sheet["comment_id"], "sentiment"].to_numpy()
    scores, cm = validate.agreement(sheet, classified, "m")
    assert scores["accuracy"] == 1.0 and scores["kappa"] == pytest.approx(1.0)


# ---------------------------------------------------------------- Task 2
def _speech_like(seconds=6, sr=16000, seed=0):
    """Noise amplitude-modulated at a syllabic ~4 Hz rate with pauses — a crude speech proxy."""
    rng = np.random.default_rng(seed)
    t = np.arange(seconds * sr) / sr
    env = np.clip(np.sin(2 * np.pi * 4 * t), 0, None) ** 2
    return (rng.normal(0, 0.3, len(t)) * env).astype(np.float32)


def _music_like(seconds=6, sr=16000):
    t = np.arange(seconds * sr) / sr
    return (0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 330 * t)).astype(np.float32)


def test_heuristic_gate_separates_speech_from_steady_music_and_silence():
    assert gate.heuristic_speech_ratio(_speech_like()) > 0.6
    assert gate.heuristic_speech_ratio(_music_like()) < 0.2
    assert gate.heuristic_speech_ratio(np.zeros(16000 * 3, dtype=np.float32)) == 0.0
    assert gate.gate_decision(0.1, 0.2) == "no_speech"


@pytest.mark.parametrize("txt,flag", [
    ("Thanks for watching! Please subscribe to my channel.", True),
    ("la la la la la la la la la la la la la la la la", True),
    ("Today we got our beta results and they were positive.", False),
    ("", False),
])
def test_hallucination_detection(txt, flag):
    assert transcribe.looks_hallucinated(txt) is flag


def test_compression_ratio_does_not_depend_on_the_alphabet():
    latin = "abcdefgh ijklmnop " * 3
    arabic = latin.translate({ord(c): chr(0x0628 + i) for i, c in enumerate("abcdefghijklmnop")})
    assert transcribe.compression_ratio(arabic) == pytest.approx(transcribe.compression_ratio(latin), rel=0.1)


def test_quality_flags_mark_arabic_dialect_and_low_confidence():
    cfg = {"low_confidence_logprob": -1.0, "max_no_speech_prob": 0.6, "max_compression_ratio": 2.4}
    rec = transcribe.TranscriptRecord("p", transcript="نص قصير", language="ar", language_prob=0.6,
                                      gate_decision="speech", avg_logprob=-1.3, no_speech_prob=0.1)
    rec = transcribe.quality_flags(rec, cfg)
    assert rec.needs_manual_check and "arabic_dialect_low_confidence" in rec.check_reason
    assert "low_logprob" in rec.check_reason


def test_transcripts_from_metadata_marks_empty_as_no_speech():
    df = transcribe.transcripts_from_metadata(pd.DataFrame({"post_id": ["a", "b"], "transcript": ["hello", ""]}))
    assert df["gate_decision"].tolist() == ["speech", "no_speech"]


def _write_wav(path, seconds=2, sr=44100):
    import wave

    pcm = (np.sin(2 * np.pi * 220 * np.arange(seconds * sr) / sr) * 12000).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def test_load_audio_decodes_and_resamples_a_real_file(tmp_path):
    pytest.importorskip("av")
    _write_wav(tmp_path / "a.wav")
    audio = transcribe.load_audio(tmp_path / "a.wav")
    assert audio.dtype == np.float32 and abs(len(audio) - 32000) < 400
    assert 0.3 < np.abs(audio).max() < 0.45


TASK2_CFG = {"whisper_model": "x", "speech_ratio_threshold": 0.2, "low_confidence_logprob": -1.0,
             "max_no_speech_prob": 0.6, "max_compression_ratio": 2.4}


class _FakeWhisper:
    def __init__(self, *args):
        pass

    def __call__(self, audio):
        return {"transcript": "hello there", "language": "en", "language_prob": 0.99, "avg_logprob": -0.2,
                "no_speech_prob": 0.1, "compression_ratio": 1.0}


def test_transcribe_all_stops_when_every_file_fails(tmp_path, monkeypatch):
    ids = [str(i) for i in range(8)]
    for i in ids:
        (tmp_path / f"{i}.mp4").write_bytes(b"x")
    monkeypatch.setattr(transcribe, "WhisperTranscriber", _FakeWhisper)
    monkeypatch.setattr(transcribe, "load_audio", lambda p: (_ for _ in ()).throw(TypeError("broken setup")))
    with pytest.raises(RuntimeError, match="broken setup"):
        transcribe.transcribe_all(ids, tmp_path, tmp_path / "t.csv", TASK2_CFG)


def test_transcribe_all_retries_earlier_failures(tmp_path, monkeypatch):
    for i in ("ok", "bad"):
        (tmp_path / f"{i}.mp4").write_bytes(b"x")
    monkeypatch.setattr(transcribe, "WhisperTranscriber", _FakeWhisper)
    monkeypatch.setattr(transcribe, "speech_ratio", lambda a: (0.9, "test"))
    broken = {"bad"}

    def load(path):
        if path.stem in broken:
            raise ValueError("damaged")
        return np.zeros(16000, dtype=np.float32)

    monkeypatch.setattr(transcribe, "load_audio", load)
    out = tmp_path / "t.csv"
    first = transcribe.transcribe_all(["ok", "bad"], tmp_path, out, TASK2_CFG).set_index("post_id")
    assert first.loc["bad", "check_reason"] == "error:ValueError"
    broken.clear()
    second = transcribe.transcribe_all(["ok", "bad"], tmp_path, out, TASK2_CFG)
    assert len(second) == 2 and (second["transcript"] == "hello there").all()


def test_reply_counts_give_depth_when_replies_were_not_scraped():
    c = pd.DataFrame({"post_id": ["p", "p", "q"], "comment_id": ["1", "2", "3"], "parent_id": "", "likes": 0,
                      "reply_count": [4, 0, 0], "sentiment": "neutral"})
    f = aggregate.video_features(c).set_index("post_id")
    assert f.loc["p", "max_reply_depth"] == 1 and f.loc["p", "replies_received"] == 4
    assert f.loc["q", "max_reply_depth"] == 0
