import pandas as pd
import pytest

from infertility_nlp.config import apply_overrides
from infertility_nlp.data import ethics, io, splits, synthetic


def test_pseudonymise_is_stable_and_not_reversible():
    a = ethics.pseudonymise("@Some.User", salt="s")
    assert a == ethics.pseudonymise("@some.user ", salt="s")
    assert "some" not in a and a.startswith("u_")
    assert ethics.pseudonymise("", salt="s") == ""


def test_mask_pii_masks_handles_urls_emails_phones():
    text = "dm @clinic_xyz or mail me@x.com, call +1 (555) 123-4567, see https://x.io/a"
    out = ethics.mask_pii(text)
    assert "@clinic_xyz" not in out and "me@x.com" not in out and "555" not in out and "https" not in out
    assert "@user" in out and "[EMAIL]" in out and "[PHONE]" in out and "[URL]" in out


@pytest.mark.parametrize("field", ["face_embedding", "thumbnail", "gender", "avatar_url"])
def test_text_only_gate_rejects_visual_and_demographic_fields(field):
    with pytest.raises(ValueError, match="Ethics"):
        ethics.assert_text_only(["transcript", field])


def test_text_only_gate_accepts_text_fields():
    ethics.assert_text_only(["transcript", "caption", "bio"])


def test_normalise_columns_handles_aliases_and_explicit_map():
    df = pd.DataFrame({"Post ID": ["1"], "diggCount": ["5"], "Presenter": ["Doctor"]})
    out = io.normalise_columns(df, {"Presenter": "presenter_type"})
    assert {"post_id", "likes", "presenter_type"} <= set(out.columns)


def test_load_videos_and_gold(tmp_path):
    pd.DataFrame({"id": ["7.3e18", "123.0"], "desc": ["hi @bob", "x"], "playCount": ["10", "bad"],
                  "uniqueId": ["bob", "amy"]}).to_csv(tmp_path / "v.csv", index=False)
    pd.DataFrame({"post_id": ["123"], "Content Type": ["Personal Story"], "presenter type": ["Patient"]}).to_csv(
        tmp_path / "g.csv", index=False)
    v = io.load_videos(tmp_path / "v.csv")
    g = io.load_gold(tmp_path / "g.csv")
    assert v.loc[1, "post_id"] == "123"  # Excel float artefact removed
    assert v["views"].tolist() == [10, 0]
    assert v["author_id"].str.startswith("u_").all()
    assert "@bob" not in v.loc[0, "caption"]
    assert g.loc[0, "content_type"] == "personal_story"
    merged = io.merge_videos_gold(v, g)
    assert len(merged) == 1


def test_build_input_text_marks_fields():
    row = pd.Series({"transcript": "hello", "caption": "", "bio": "MD"})
    assert io.build_input_text(row, ["transcript", "caption", "bio"]) == "[TRANSCRIPT] hello [BIO] MD"


def test_splits_are_disjoint_stratified_and_persisted(tmp_path):
    df = pd.DataFrame({"post_id": [str(i) for i in range(200)], "y": ["a"] * 120 + ["b"] * 80})
    s = splits.load_or_create_splits(df, tmp_path / "s.csv", "y", 0.15, 0.15, 1)
    assert set(s["split"]) == {"train", "val", "test"}
    assert s["post_id"].is_unique and len(s) == 200
    test = df.merge(s)[lambda d: d["split"] == "test"]
    assert abs((test["y"] == "a").mean() - 0.6) < 0.05
    again = splits.load_or_create_splits(df, tmp_path / "s.csv", "y", 0.3, 0.3, 99)  # reused, not regenerated
    assert again["post_id"].tolist() == s["post_id"].tolist()
    assert again["split"].tolist() == s["split"].tolist()


def test_synthetic_generator_is_deterministic_and_marked():
    a, b = synthetic.generate(60, seed=3), synthetic.generate(60, seed=3)
    pd.testing.assert_frame_equal(a.videos, b.videos)
    assert a.videos["is_synthetic"].all() and len(a.gold) == 60
    assert set(a.comments["post_id"]) <= set(a.videos["post_id"])
    replies = a.comments[a.comments["parent_id"] != ""]
    assert replies["parent_id"].isin(a.comments["comment_id"]).all()


def test_config_overrides_parse_types():
    cfg = apply_overrides({"a": {"b": 1}}, ["a.b=3", "a.c=[x, y]", "d=true"])
    assert cfg == {"a": {"b": 3, "c": ["x", "y"]}, "d": True}
    with pytest.raises(ValueError):
        apply_overrides({}, ["novalue"])


def test_a_creator_is_never_in_two_parts_and_labels_stay_balanced():
    n = 240
    df = pd.DataFrame({"post_id": [str(i) for i in range(n)], "y": ["a"] * 200 + ["b"] * 40,
                       "author_id": [f"u{i // 4}" if i % 3 else "" for i in range(n)]})
    parts = splits.attach_splits(df, splits.make_splits(df, "y", 0.15, 0.15, 1))
    known = parts[parts["author_id"] != ""]
    assert (known.groupby("author_id")["split"].nunique() == 1).all()
    assert parts["post_id"].is_unique and len(parts) == n
    for part in ("val", "test"):
        rows = parts[parts["split"] == part]
        assert abs(len(rows) / n - 0.15) < 0.03 and 4 <= (rows["y"] == "b").sum() <= 8
