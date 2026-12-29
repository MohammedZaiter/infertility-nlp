"""Shared small-LLM utilities: loading (optionally 4-bit = QLoRA), LoRA SFT, label scoring, JSON generation.

Classification uses *label scoring*: the model's log-likelihood of each candidate label (plus the end
token) after the prompt. Unlike free generation it can never produce an invalid label, so few-shot and
fine-tuned models are compared on equal terms.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import random
import re
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoraSettings:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05


def device_name() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_causal_lm(model_name: str, use_4bit: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {}
    if use_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError("QLoRA (4-bit) needs a CUDA GPU; set task3.llm_use_4bit=false on CPU")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs["device_map"] = "auto"
    else:
        kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if not use_4bit:
        model.to(device_name())
    model.eval()
    return model, tok


def add_lora(model, settings: LoraSettings, use_4bit: bool = False):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if use_4bit:
        model = prepare_model_for_kbit_training(model)
    cfg = LoraConfig(r=settings.r, lora_alpha=settings.alpha, lora_dropout=settings.dropout,
                     target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model


def chat_prompt(tok, system: str, user: str) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{system}\n\n{user}\n\nAnswer: "


def _end_ids(tok) -> list[int]:
    return [tok.eos_token_id] if tok.eos_token_id is not None else []


def train_lora(model, tok, examples: list[tuple[str, str]], epochs: int, lr: float, batch_size: int = 4,
               grad_accum: int = 4, max_len: int = 512, seed: int = 42, log_every: int = 20) -> list[float]:
    """Supervised fine-tuning on (prompt, target) pairs. Loss is computed on the target tokens only."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    dev = next(model.parameters()).device
    encoded = []
    for prompt, target in examples:
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tok(target, add_special_tokens=False)["input_ids"] + _end_ids(tok)
        p_ids = p_ids[-(max_len - len(t_ids)):]  # keep the end of the prompt (the item to classify)
        encoded.append((p_ids + t_ids, [-100] * len(p_ids) + t_ids))
    rng = random.Random(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = math.ceil(len(encoded) / (batch_size * grad_accum)) * epochs
    sched = get_linear_schedule_with_warmup(opt, max(1, int(0.06 * steps)), max(steps, 1))
    model.train()
    losses, step = [], 0
    for epoch in range(epochs):
        rng.shuffle(encoded)
        for b in range(0, len(encoded), batch_size):
            batch = encoded[b:b + batch_size]
            width = max(len(x) for x, _ in batch)
            ids = torch.full((len(batch), width), tok.pad_token_id, dtype=torch.long)
            labels = torch.full((len(batch), width), -100, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for i, (x, y) in enumerate(batch):
                ids[i, :len(x)], labels[i, :len(y)], mask[i, :len(x)] = torch.tensor(x), torch.tensor(y), 1
            out = model(input_ids=ids.to(dev), attention_mask=mask.to(dev), labels=labels.to(dev))
            (out.loss / grad_accum).backward()
            losses.append(float(out.loss))
            if (b // batch_size + 1) % grad_accum == 0 or b + batch_size >= len(encoded):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % log_every == 0:
                    log.info("epoch %d step %d/%d loss %.4f", epoch + 1, step, steps, sum(losses[-20:]) / len(losses[-20:]))
    model.eval()
    return losses


class LabelScorer:
    """argmax_label log P(label + <eos> | prompt), reusing the prompt's KV cache across labels."""

    def __init__(self, model, tok, labels: list[str], verbalise=None):
        self.model, self.tok, self.labels = model, tok, labels
        self.verbalise = verbalise or (lambda l: l.replace("_", " "))
        self.label_ids = [tok(self.verbalise(l), add_special_tokens=False)["input_ids"] + _end_ids(tok) for l in labels]

    def scores(self, prompt: str) -> list[float]:
        import torch

        dev = next(self.model.parameters()).device
        ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
        with torch.no_grad():
            out = self.model(input_ids=ids, use_cache=True)
            first = torch.log_softmax(out.logits[0, -1].float(), -1)
            totals = []
            for lab in self.label_ids:
                total = float(first[lab[0]])
                if len(lab) > 1:
                    cache = copy.deepcopy(out.past_key_values)
                    rest = torch.tensor([lab[:-1]], device=dev)
                    lp = torch.log_softmax(self.model(input_ids=rest, past_key_values=cache, use_cache=True).logits[0].float(), -1)
                    total += float(sum(lp[i, lab[i + 1]] for i in range(len(lab) - 1)))
                totals.append(total)
        return totals

    def predict(self, prompts: list[str], progress_every: int = 25) -> list[str]:
        preds = []
        for i, p in enumerate(prompts, 1):
            s = self.scores(p)
            preds.append(self.labels[max(range(len(s)), key=s.__getitem__)])
            if i % progress_every == 0:
                log.info("scored %d / %d", i, len(prompts))
        return preds


def generate(model, tok, prompts: list[str], max_new_tokens: int = 200) -> list[str]:
    import torch

    dev = next(model.parameters()).device
    outs = []
    for p in prompts:
        ids = tok(p, add_special_tokens=False, return_tensors="pt").to(dev)
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        outs.append(tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
    return outs


def parse_json(text: str) -> dict:
    """Extract the first JSON object from model output; {} if none parses."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
