"""Stage 3 - Hybrid class balancing (Sec. 4.3).

1. Random undersampling of the majority (benign) class, stratified by case
   type so the remaining cases stay representative.
2. If a class is still below the target size, the minority class is expanded
   with case-level SMOTE: each of the four views of a seed case is interpolated
   with the same view of one of its k nearest same-class neighbours, then
   lightly transformed (rotation/shift/intensity).

With the thesis setting `target_per_class: minority`, step 1 alone gives
662 benign -> 561 benign, 561 malignant (1,122 cases). Step 2 runs only when
`target_per_class` is an integer larger than a class's count.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd

from .config import load_config, seed_everything, work_path
from .preprocess import VIEW_COLS
from .view_completion import load_unit, perturb, save_unit


def undersample(df: pd.DataFrame, n: int, strat_col: str | None, rng: np.random.Generator) -> pd.DataFrame:
    if len(df) <= n:
        return df
    if not strat_col or strat_col not in df.columns:
        return df.sample(n=n, random_state=int(rng.integers(1 << 31)))
    # proportional allocation per stratum (largest-remainder rounding)
    sizes = df[strat_col].value_counts()
    quota = sizes / sizes.sum() * n
    take = np.floor(quota).astype(int)
    rem = n - take.sum()
    take[(quota - take).sort_values(ascending=False).index[:rem]] += 1
    parts = [g.sample(n=int(take[k]), random_state=int(rng.integers(1 << 31))) for k, g in df.groupby(strat_col)]
    return pd.concat(parts)


def case_features(df: pd.DataFrame, thumb: int = 32) -> np.ndarray:
    feats = []
    for _, r in df.iterrows():
        f = [cv2.resize(cv2.imread(r[v], cv2.IMREAD_GRAYSCALE), (thumb, thumb)).ravel() for v in VIEW_COLS]
        feats.append(np.concatenate(f).astype(np.float32) / 255.0)
    return np.stack(feats)


def smote_oversample(df: pd.DataFrame, n_new: int, cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Case-level SMOTE: interpolate a case with one of its k nearest same-class neighbours."""
    from sklearn.neighbors import NearestNeighbors

    if n_new <= 0 or len(df) < 2:
        return df.iloc[0:0]
    k = min(cfg["balancing"]["oversample_k"], len(df) - 1)
    X = case_features(df)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    _, idx = nn.kneighbors(X)
    size = cfg["preprocess"]["image_size"]
    vc = cfg["view_completion"]
    out_dir = work_path(cfg, "png/oversampled")
    rows = []
    label = int(df["label"].iloc[0])
    for n in range(n_new):
        i = int(rng.integers(len(df)))
        j = int(idx[i, rng.integers(1, k + 1)])
        a, b = df.iloc[i], df.iloc[j]
        lam = float(rng.uniform(0, 1))
        new = {"patient_id": f"SMOTE_{label}_{n:05d}", "label": label, "case_type": a["case_type"],
               "breast_density": a.get("breast_density", np.nan), "is_synthetic_case": True,
               "n_views": 4, "n_missing": 0, "n_synth_views": 4}
        for v in VIEW_COLS:
            va = load_unit(a[v], size)
            img = va + lam * (load_unit(b[v], size) - va)
            img = perturb(img, vc, rng)                     # conventional transforms
            p = out_dir / f"{new['patient_id']}_{v}.png"
            save_unit(img, p)
            new[v], new[f"{v}_synth"] = str(p), True
        rows.append(new)
    return pd.DataFrame(rows)


def balance(cases: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    bc = cfg["balancing"]
    rng = np.random.default_rng(cfg["seed"])
    counts = cases["label"].value_counts()
    target = int(counts.min()) if bc["target_per_class"] == "minority" else int(bc["target_per_class"])
    parts = []
    for lab in (0, 1):
        g = cases[cases["label"] == lab]
        g = undersample(g, target, bc.get("stratify_undersample_by"), rng)
        g = pd.concat([g, smote_oversample(g, target - len(g), cfg, rng)], ignore_index=True)
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    out["is_synthetic_case"] = out["is_synthetic_case"].fillna(False).astype(bool)
    print(f"[balance] before: benign={counts.get(0, 0)}, malignant={counts.get(1, 0)}  ->  "
          f"after: benign={(out['label'] == 0).sum()}, malignant={(out['label'] == 1).sum()} "
          f"(total {len(out)}, oversampled cases={int(out['is_synthetic_case'].sum())})")
    return out


def run(cfg: dict) -> pd.DataFrame:
    seed_everything(cfg["seed"])
    cases = pd.read_csv(work_path(cfg, "cases_completed.csv"))
    out = balance(cases, cfg)
    out.to_csv(work_path(cfg, "cases_balanced.csv"), index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    run(load_config(a.config, a.set))


if __name__ == "__main__":
    main()
