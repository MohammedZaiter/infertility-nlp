"""Smoke tests for the deep-learning paths with tiny random-weight models (fast, CPU).

They check the training/inference plumbing (shapes, label mapping, LoRA wiring, label scoring),
not accuracy. Skipped automatically when the models cannot be downloaded (offline machine).
"""
import pandas as pd
import pytest

transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

TINY_ENCODER = "hf-internal-testing/tiny-random-RobertaForSequenceClassification"
TINY_LM = "hf-internal-testing/tiny-random-LlamaForCausalLM"


def _skip_if_offline(exc: Exception):
    pytest.skip(f"tiny model unavailable (offline?): {exc}")


def test_encoder_training_loop_and_prediction():
    from infertility_nlp.task3_classify.encoder import train_encoder

    texts = ["book your consultation", "my failed transfer", "special offer now", "our beta was negative"] * 4
    labels = ["promotion", "personal_story"] * 8
    try:
        clf = train_encoder(TINY_ENCODER, texts, labels, texts[:4], labels[:4], epochs=2, lr=1e-3,
                            batch_size=4, max_len=32, patience=5)
    except OSError as exc:
        _skip_if_offline(exc)
    preds = clf.predict(["book now", "negative beta"])
    assert len(preds) == 2 and set(preds) <= {"promotion", "personal_story"}
    assert [h["epoch"] for h in clf.history] == [1, 2]


def test_lora_training_and_label_scoring():
    from infertility_nlp import llm

    try:
        model, tok = llm.load_causal_lm(TINY_LM)
    except OSError as exc:
        _skip_if_offline(exc)
    lmodel = llm.add_lora(model, llm.LoraSettings(r=4, alpha=8, dropout=0.0))
    prompts = [llm.chat_prompt(tok, "Classify.", f"Video {i}") for i in range(4)]
    losses = llm.train_lora(lmodel, tok, list(zip(prompts, ["doctor", "patient"] * 2)), epochs=1, lr=1e-3,
                            batch_size=2, grad_accum=1, max_len=64)
    assert losses and all(l == l for l in losses)  # finite, no NaN
    scorer = llm.LabelScorer(lmodel, tok, ["doctor", "patient", "clinic_brand"])
    assert len(scorer.scores(prompts[0])) == 3
    assert set(scorer.predict(prompts)) <= {"doctor", "patient", "clinic_brand"}
    assert isinstance(llm.generate(lmodel, tok, prompts[:1], max_new_tokens=5)[0], str)


def test_task4_llm_extractors_run_and_save_the_adapter(tmp_path):
    from infertility_nlp.config import PROJECT_ROOT
    from infertility_nlp.task4_features import extract
    from infertility_nlp.task4_features.claims import ClaimChecker

    row = {**{t: 0 for t in extract.BINARY_TARGETS}, "journey_stage": "not_applicable", "claim_credibility": "no_claim"}
    gold = pd.DataFrame([{**row, "text": f"Our IVF story {i}"} for i in range(4)])
    cfg = {"seed": 0, "task3": {"llm_model": TINY_LM, "lora_r": 4, "lora_alpha": 8, "lora_dropout": 0.0,
                                "llm_epochs": 1, "llm_lr": 1e-3}}
    try:
        out = extract.run_llm_extractors(gold, gold[:2], ClaimChecker(PROJECT_ROOT / "knowledge/guidelines.jsonl"), cfg, tmp_path)
    except OSError as e:
        pytest.skip(f"tiny model not available: {e}")
    assert set(out) == {"llm_fewshot", "llm_lora"} and all(len(p) == 2 for p in out.values())
    assert (tmp_path / "lora_task4_extractor/adapter_config.json").exists()
