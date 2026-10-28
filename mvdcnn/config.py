"""Config loading, CLI overrides, seeding and shared path helpers."""
from __future__ import annotations

import copy
import os
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> dict:
    """Load a YAML config. A `_base_` key inherits from another YAML file.

    `overrides` are "dotted.key=value" strings (value parsed as YAML),
    e.g. ["train.epochs=2", "paths.raw_dir=data/dummy/dicom"].
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "_base_" in cfg:
        base = load_config(path.parent / cfg.pop("_base_"))
        cfg = _deep_merge(base, cfg)
    for item in overrides or []:
        key, _, raw = item.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def resolve(p: str | os.PathLike) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def work_path(cfg: dict, name: str) -> Path:
    return resolve(cfg["paths"]["work_dir"]) / name


def tier_dir(cfg: dict, tier: str) -> Path:
    d = resolve(cfg["paths"]["results_dir"]) / tier
    d.mkdir(parents=True, exist_ok=True)
    return d


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
