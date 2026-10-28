"""Stage 4 - Stratified patient-level train / validation / test split.

Each row is one patient, so the split is patient-level by construction: a
patient's real and synthesized views never straddle two subsets. The test set
is drawn first, then validation from the remainder. With the thesis' balanced
1,122 cases and 70/15/15 this gives 784 / 169 / 169 cases
(392B+392M / 84B+85M / 85B+84M), matching the slides.

Whole-case synthetic samples from oversampling (if any) are kept in train only.
"""
from __future__ import annotations

import math

import pandas as pd
from sklearn.model_selection import train_test_split


def split_cases(cases: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    sc, seed = cfg["split"], cfg["seed"]
    syn = cases.get("is_synthetic_case", pd.Series(False, index=cases.index)).fillna(False).astype(bool)
    pool, extra = cases[~syn], cases[syn]

    n = len(pool)
    trval, test = train_test_split(pool, test_size=sc["test_frac"], stratify=pool["label"], random_state=seed)
    val_size = max(2, min(math.ceil(n * sc["val_frac"]), len(trval) - 2))  # same rounding as the test split
    train, val = train_test_split(trval, test_size=val_size, stratify=trval["label"], random_state=seed)
    train = pd.concat([train, extra])
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True), "test": test.reset_index(drop=True)}


def describe(splits: dict[str, pd.DataFrame]) -> str:
    parts = []
    for k, df in splits.items():
        b, m = int((df["label"] == 0).sum()), int((df["label"] == 1).sum())
        parts.append(f"{k}={len(df)} ({b}B+{m}M)")
    return "  ".join(parts)
