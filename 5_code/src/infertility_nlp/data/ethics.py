"""Data-protection helpers.

Rules enforced here (see docs/ETHICS.md):
* Commenter and creator handles are replaced by salted SHA-256 pseudonyms before anything is stored.
* @mentions, URLs, e-mail addresses and phone numbers are masked inside free text.
* Presenter type may only be inferred from text fields; ``assert_text_only`` guards the classifier input.
"""
from __future__ import annotations

import hashlib
import os
import re

import pandas as pd

_SALT_ENV = "INFERTILITY_NLP_SALT"
_DEFAULT_SALT = "infertility-nlp-local-salt"  # override with the env var for a real study

MENTION_RE = re.compile(r"(?<![\w.])@[\w.]{2,30}")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)")

# Fields a presenter/content classifier is allowed to see. Anything visual is forbidden.
ALLOWED_TEXT_FIELDS = {"transcript", "caption", "bio", "hashtags", "ocr_text", "account_description"}
FORBIDDEN_FIELD_HINTS = ("face", "image", "frame", "thumbnail", "cover", "avatar", "appearance",
                         "gender", "age", "ethnicity", "skin")


def pseudonymise(value: object, salt: str | None = None) -> str:
    """Stable, non-reversible id for a user handle (empty input -> empty string)."""
    if value is None or (isinstance(value, float) and pd.isna(value)) or str(value).strip() == "":
        return ""
    key = salt if salt is not None else os.environ.get(_SALT_ENV, _DEFAULT_SALT)
    digest = hashlib.sha256(f"{key}:{str(value).strip().lower()}".encode("utf-8")).hexdigest()
    return f"u_{digest[:16]}"


def mask_pii(text: object) -> str:
    """Mask e-mails, URLs, @mentions and phone numbers in free text."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    out = str(text)
    out = EMAIL_RE.sub("[EMAIL]", out)
    out = URL_RE.sub("[URL]", out)
    out = MENTION_RE.sub("@user", out)
    out = PHONE_RE.sub("[PHONE]", out)
    return out


def scrub_frame(df: pd.DataFrame, handle_cols: tuple[str, ...] = (), text_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    """Return a new frame with handles pseudonymised and PII masked in text columns."""
    out = df.copy()
    for col in handle_cols:
        if col in out.columns:
            out[col] = out[col].map(pseudonymise)
    for col in text_cols:
        if col in out.columns:
            out[col] = out[col].map(mask_pii)
    return out


def assert_text_only(fields: list[str]) -> None:
    """Raise if a classifier is configured to read a non-text (visual/demographic) field."""
    for field in fields:
        lowered = field.lower()
        if any(h in lowered for h in FORBIDDEN_FIELD_HINTS):
            raise ValueError(
                f"Ethics constraint: field '{field}' looks visual/demographic. Presenter type may only be "
                "inferred from textual signals (transcript, bio, caption, account description)."
            )
        if field not in ALLOWED_TEXT_FIELDS:
            raise ValueError(f"Field '{field}' is not an approved text field: {sorted(ALLOWED_TEXT_FIELDS)}")
