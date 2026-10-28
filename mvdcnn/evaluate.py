"""Held-out test evaluation (Tables 5.5 / 6.1) plus a real-views-only subset."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from .metrics import compute_metrics, format_metrics
from .model import build_model
from .train import get_device, make_loader, run_epoch


def load_checkpoint(path: Path, cfg: dict) -> nn.Module:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    return model


@torch.no_grad()
def predict(model: nn.Module, df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    device = get_device()
    model.to(device)
    _, y, p, idx = run_epoch(model, make_loader(df, cfg, train=False), nn.BCEWithLogitsLoss(), device)
    out = df.iloc[idx][["patient_id", "label"]].copy()
    out["prob_malignant"] = p
    out["pred"] = (p >= cfg["train"]["threshold"]).astype(int)
    if "n_synth_views" in df.columns:
        out["n_synth_views"] = df.iloc[idx]["n_synth_views"].fillna(0).astype(int).to_numpy()
    return out.reset_index(drop=True)


def evaluate(model: nn.Module, test_df: pd.DataFrame, cfg: dict, out_dir: Path) -> dict:
    preds = predict(model, test_df, cfg)
    preds.to_csv(out_dir / "test_predictions.csv", index=False)
    thr = cfg["train"]["threshold"]
    result = {"test": compute_metrics(preds["label"], preds["prob_malignant"], thr), "n_test": len(preds)}

    # Real-only subset: test cases whose four views are all original acquisitions.
    if "n_synth_views" in preds.columns:
        real = preds[preds["n_synth_views"] == 0]
        if len(real) and real["label"].nunique() == 2:
            result["test_real_views_only"] = compute_metrics(real["label"], real["prob_malignant"], thr)
            result["n_test_real_views_only"] = len(real)

    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"[evaluate] test set ({len(preds)} cases):\n{format_metrics(result['test'])}")
    if "test_real_views_only" in result:
        print(f"[evaluate] real-views-only subset ({result['n_test_real_views_only']} cases): "
              f"AUC {result['test_real_views_only']['auc']:.4f}")
    return result
