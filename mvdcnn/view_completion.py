"""Stage 2 - SMOTE-based view completion (Sec. 4.1.1, Algorithms 1 & 2, Appendix B).

Missing CC/MLO views of incomplete examinations are reconstructed from two
donor views of the *same pathology label*, ranked by case-type match
(Table 8), breast-density match and anatomical similarity of the views both
cases share. The two top donors are blended with alpha ~ Beta(2, 2)
(v = alpha*v1 + (1-alpha)*v2 + N(0, sigma)), mildly perturbed, and kept only
if they pass quality validation (SSIM, correlation, signal integrity).

* 1 missing view  -> high-quality candidate (processed first)
* 2 missing views -> medium-quality candidate
* 3 missing views -> excluded (only one real view)

Only real (acquired) views are ever used as donors, so synthetic views are
never built from other synthetic views.

Output: cases_completed.csv (all four view paths filled, *_synth flags set)
and synthesis_log.csv (donors, alpha, quality scores for every synthesized view).
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

from .config import load_config, seed_everything, work_path
from .preprocess import VIEW_COLS


# ----------------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------------
def load_unit(path: str, size: int | None = None) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if size is not None and img.shape != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def save_unit(img: np.ndarray, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8))


def perturb(img: np.ndarray, vc: dict, rng: np.random.Generator) -> np.ndarray:
    """Alg. 2 line 10: mild geometric + intensity perturbation."""
    h, w = img.shape
    ang = rng.uniform(-vc["perturb_rotation_deg"], vc["perturb_rotation_deg"])
    tx, ty = rng.uniform(-vc["perturb_shift_frac"], vc["perturb_shift_frac"], size=2) * (w, h)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    M[:, 2] += (tx, ty)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    gain = 1.0 + rng.uniform(-vc["perturb_intensity_frac"], vc["perturb_intensity_frac"])
    return np.clip(out * gain, 0.0, 1.0)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-12 else 0.0


def validate(synth: np.ndarray, v1: np.ndarray, v2: np.ndarray, base: np.ndarray, vc: dict):
    """Alg. 2 line 11: anatomical / quality validation."""
    ssim = max(structural_similarity(synth, v1, data_range=1.0),
               structural_similarity(synth, v2, data_range=1.0))
    corr = pearson(synth, base)
    std = float(synth.std())
    fg = float((synth > 0.05).mean())
    lo, hi = vc["foreground_range"]
    ok = (np.isfinite(synth).all() and ssim >= vc["min_ssim"] and corr >= vc["min_correlation"]
          and std >= vc["min_std"] and lo <= fg <= hi)
    return bool(ok), {"ssim": float(ssim), "corr": corr, "std": std, "foreground": fg}


# ----------------------------------------------------------------------------
# Donor ranking (Alg. 2 lines 1-3, Table 8)
# ----------------------------------------------------------------------------
class DonorIndex:
    """Thumbnails of all real views, for fast anatomical-similarity scoring."""

    def __init__(self, cases: pd.DataFrame, thumb: int):
        self.ids: dict[str, dict[str, int]] = {}
        self.mats: dict[str, np.ndarray] = {}
        for v in VIEW_COLS:
            rows = cases[cases[v].notna() & ~cases[f"{v}_synth"].astype(bool)]
            vecs = []
            for p in rows[v]:
                t = cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (thumb, thumb),
                               interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
                t -= t.mean()
                vecs.append(t / (np.linalg.norm(t) + 1e-8))
            self.ids[v] = {pid: i for i, pid in enumerate(rows["patient_id"])}
            self.mats[v] = np.stack(vecs) if vecs else np.zeros((0, thumb * thumb), np.float32)

    def similarity(self, target: pd.Series, donor_ids: list[str]) -> np.ndarray:
        """Mean thumbnail correlation between the target's real views and the donors' same views."""
        sims = np.zeros(len(donor_ids))
        counts = np.zeros(len(donor_ids))
        for v in VIEW_COLS:
            ti = self.ids[v].get(target["patient_id"])
            if ti is None:
                continue
            all_sims = self.mats[v] @ self.mats[v][ti]
            rows = np.array([self.ids[v].get(d, -1) for d in donor_ids])
            has = rows >= 0
            sims[has] += all_sims[rows[has]]
            counts[has] += 1
        return np.where(counts > 0, sims / np.maximum(counts, 1), 0.0)


def case_type_weight(a: str, b: str, vc: dict) -> float:
    if a == b:
        return vc["w_same_case_type"]
    if "mixed" in (a, b):                       # mixed shares a type with mass/calc
        return vc["w_similar_case_type"]
    return vc["w_diff_case_type"]


def rank_donors(target: pd.Series, view: str, pool: pd.DataFrame, index: DonorIndex, vc: dict) -> pd.DataFrame:
    cand = pool[(pool["patient_id"] != target["patient_id"]) & pool[view].notna() & ~pool[f"{view}_synth"].astype(bool)]
    if len(cand) < 2:
        return cand.iloc[0:0]
    cand = cand.copy()
    cand["score"] = [case_type_weight(target["case_type"], c, vc) for c in cand["case_type"]]
    if pd.notna(target.get("breast_density")):
        cand["score"] += vc["w_density_match"] * (cand["breast_density"] == target["breast_density"])
    cand["score"] += vc["w_anatomical"] * index.similarity(target, cand["patient_id"].tolist())
    return cand.sort_values(["score", "patient_id"], ascending=[False, True])


# ----------------------------------------------------------------------------
# Algorithm 2: anatomically consistent view interpolation
# ----------------------------------------------------------------------------
def synthesize_view(target, view, pool, index, cfg, rng):
    vc, size = cfg["view_completion"], cfg["preprocess"]["image_size"]
    ranked = rank_donors(target, view, pool, index, vc)
    if len(ranked) < 2:                                            # line 4-5
        return None, None
    pairs = [(0, 1), (0, 2), (1, 2)][: vc["max_donor_pairs"]]
    for i, j in pairs:
        if j >= len(ranked):
            break
        d1, d2 = ranked.iloc[i], ranked.iloc[j]                    # line 7
        v1, v2 = load_unit(d1[view], size), load_unit(d2[view], size)
        for _ in range(vc["max_attempts"]):
            if vc["blend_mode"] == "fixed":
                alpha = float(vc["fixed_alpha"])
            else:
                alpha = float(rng.beta(vc["beta_a"], vc["beta_b"]))  # line 8
            base = alpha * v1 + (1.0 - alpha) * v2                   # line 9
            synth = np.clip(base + rng.normal(0.0, vc["noise_sigma"], base.shape), 0, 1)
            synth = perturb(synth.astype(np.float32), vc, rng)      # line 10
            ok, q = validate(synth, v1, v2, base, vc)                # line 11
            if ok:
                info = {"donor1": d1["patient_id"], "donor2": d2["patient_id"], "alpha": alpha, **q}
                return synth, info
    return None, None                                              # line 14


# ----------------------------------------------------------------------------
# Algorithm 1: quality-aware SMOTE-based view completion
# ----------------------------------------------------------------------------
def complete_views(cases: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    vc = cfg["view_completion"]
    rng = np.random.default_rng(cfg["seed"])
    out_dir = work_path(cfg, "png/synthetic")

    complete = cases[cases["n_missing"] == 0]                                   # C
    incomplete = cases[cases["n_missing"] > 0]                                  # I
    eligible = incomplete[incomplete["n_views"] >= 4 - vc["max_missing_views"]]  # line 3
    eligible = eligible.sort_values(["n_missing", "patient_id"])                 # line 2: 1-missing first
    target = vc.get("target_dataset_size") or (len(complete) + len(eligible))
    print(f"[completion] complete={len(complete)}  eligible incomplete={len(eligible)}  "
          f"excluded (>{vc['max_missing_views']} missing)={len(incomplete) - len(eligible)}  target={target}")

    index = DonorIndex(cases, vc["thumb_size"])
    pools = {lab: cases[cases["label"] == lab] for lab in (0, 1)}   # donors: identical pathology

    S, log, failed = [], [], 0
    for _, x in eligible.iterrows():                                            # line 4
        if len(S) >= target - len(complete):                                    # line 5-6
            break
        x = x.copy()
        new_views, ok = {}, True
        for v in VIEW_COLS:                                                     # line 8
            if isinstance(x[v], str):
                continue
            synth, info = synthesize_view(x, v, pools[x["label"]], index, cfg, rng)
            if synth is None:
                ok = False
                break
            new_views[v] = (synth, info)
        if not ok:                                                              # line 9
            failed += 1
            continue
        for v, (synth, info) in new_views.items():
            path = out_dir / f"{x['patient_id']}_{v}.png"
            save_unit(synth, path)
            x[v], x[f"{v}_synth"] = str(path), True
            log.append({"patient_id": x["patient_id"], "view": v, "label": x["label"], **info})
        S.append(x)                                                             # line 10

    completed = pd.concat([complete, pd.DataFrame(S)], ignore_index=True)
    completed["n_synth_views"] = completed[[f"{v}_synth" for v in VIEW_COLS]].sum(axis=1).astype(int)
    completed["n_views"], completed["n_missing"] = 4, 0
    completed["is_synthetic_case"] = False

    n_syn = int(completed["n_synth_views"].sum())
    lab = completed["label"].value_counts().to_dict()
    print(f"[completion] SMOTE-completed={len(S)}  failed validation={failed}  final={len(completed)} "
          f"(benign={lab.get(0, 0)}, malignant={lab.get(1, 0)})")
    print(f"[completion] views: {4 * len(completed) - n_syn} real + {n_syn} synthetic "
          f"({100 * n_syn / max(1, 4 * len(completed)):.0f}% synthetic)")
    return completed, pd.DataFrame(log)


def run(cfg: dict) -> pd.DataFrame:
    seed_everything(cfg["seed"])
    cases = pd.read_csv(work_path(cfg, "cases.csv"))
    completed, log = complete_views(cases, cfg)
    completed.to_csv(work_path(cfg, "cases_completed.csv"), index=False)
    log.to_csv(work_path(cfg, "synthesis_log.csv"), index=False)
    return completed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    run(load_config(a.config, a.set))


if __name__ == "__main__":
    main()
