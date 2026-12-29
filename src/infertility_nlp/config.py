"""Configuration loading, path resolution and reproducibility helpers."""
from __future__ import annotations

import copy
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class Paths:
    raw: Path
    interim: Path
    processed: Path
    annotation: Path
    media: Path
    models: Path
    outputs: Path
    knowledge: Path

    @property
    def figures(self) -> Path:
        return self.outputs / "figures"

    @property
    def reports(self) -> Path:
        return self.outputs / "reports"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.interim, self.processed, self.annotation, self.media,
                  self.models, self.outputs, self.figures, self.reports):
            p.mkdir(parents=True, exist_ok=True)
        return self


def _parse_scalar(value: str) -> Any:
    """Turn a CLI override string into a YAML scalar (int, float, bool, list...)."""
    return yaml.safe_load(value)


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Return a copy of ``cfg`` with ``key.sub=value`` overrides applied."""
    out = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got {item!r}")
        dotted, raw = item.split("=", 1)
        node = out
        keys = dotted.split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = _parse_scalar(raw)
    return out


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> dict:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    return apply_overrides(cfg, overrides)


def resolve_paths(cfg: dict, root: Path | None = None) -> Paths:
    base = root or PROJECT_ROOT
    p = cfg.get("paths", {})

    def r(key: str, default: str) -> Path:
        value = Path(p.get(key, default))
        return value if value.is_absolute() else base / value

    return Paths(
        raw=r("raw_dir", "data/raw"),
        interim=r("interim_dir", "data/interim"),
        processed=r("processed_dir", "data/processed"),
        annotation=r("annotation_dir", "data/annotation"),
        media=r("media_dir", "data/media"),
        models=r("models_dir", "models"),
        outputs=r("outputs_dir", "outputs"),
        knowledge=r("knowledge_dir", "knowledge"),
    )


def set_seed(seed: int) -> None:
    """Seed every RNG the pipeline touches so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is optional for the lightweight stages
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
