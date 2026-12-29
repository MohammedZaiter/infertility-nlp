"""Infertility on social media: an end-to-end NLP / LLM pipeline for TikTok content.

Tasks
-----
1. Comment collection (Apify) + per-comment sentiment -> per-video audience features.
2. Speech-gated Whisper transcription with confidence flags.
3. Content-type and presenter-type classifiers (baselines, encoder fine-tuning, LoRA LLM).
4. LLM feature extraction (ESHRE needs, claims/credibility, emotion, clinical NER, journey)
   and the impact analysis built on those features.
"""

__version__ = "1.0.0"
