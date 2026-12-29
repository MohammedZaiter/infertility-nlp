"""Approach A — fine-tune a transformer encoder (BERT/RoBERTa/XLM-R) as a sequence classifier.

A plain PyTorch loop (stable across transformers versions) with class-weighted loss for the imbalanced
label sets and model selection on validation macro-F1 (the test split is never looked at).
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

log = logging.getLogger(__name__)


@dataclass
class EncoderClassifier:
    model: object
    tokenizer: object
    labels: list[str]
    max_len: int
    history: list[dict] = field(default_factory=list)

    def predict(self, texts: list[str], batch_size: int = 32) -> list[str]:
        import torch

        dev = next(self.model.parameters()).device
        self.model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tokenizer(texts[i:i + batch_size], truncation=True, max_length=self.max_len,
                                     padding=True, return_tensors="pt").to(dev)
                preds += self.model(**enc).logits.argmax(-1).tolist()
        return [self.labels[p] for p in preds]

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


def train_encoder(model_name: str, train_texts: list[str], train_labels: list[str], val_texts: list[str],
                  val_labels: list[str], epochs: int, lr: float, batch_size: int, max_len: int,
                  seed: int = 42, patience: int = 2) -> EncoderClassifier:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    labels = sorted(set(train_labels) | set(val_labels))
    lid = {l: i for i, l in enumerate(labels)}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=lid,
        ignore_mismatched_sizes=True).to(dev)  # allows starting from a checkpoint that already has a head

    y = np.array([lid[l] for l in train_labels])
    counts = np.bincount(y, minlength=len(labels)).astype(float)
    weights = torch.tensor((counts.sum() / np.maximum(counts, 1)) ** 0.5, dtype=torch.float, device=dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights / weights.mean())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * int(np.ceil(len(train_texts) / batch_size))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    clf = EncoderClassifier(model, tok, labels, max_len)
    rng = np.random.default_rng(seed)
    best_f1, best_state, bad = -1.0, None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_texts))
        total = 0.0
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            enc = tok([train_texts[i] for i in idx], truncation=True, max_length=max_len, padding=True,
                      return_tensors="pt").to(dev)
            target = torch.tensor(y[idx], device=dev)
            loss = loss_fn(model(**enc).logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += float(loss) * len(idx)
        val_f1 = f1_score(val_labels, clf.predict(val_texts), average="macro", zero_division=0)
        clf.history.append({"epoch": epoch, "train_loss": total / len(order), "val_macro_f1": val_f1})
        log.info("[%s] epoch %d loss %.4f val macro-F1 %.4f", model_name, epoch, total / len(order), val_f1)
        if val_f1 > best_f1:
            best_f1, best_state, bad = val_f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                log.info("Early stopping at epoch %d", epoch)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return clf
