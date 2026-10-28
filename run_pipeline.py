"""End-to-end SMOTE + MV-DCNN pipeline (thesis Fig. 4.1).

Stages
  preprocess  DICOM -> PNG (CLAHE, 224x224) and patient-level case table
  complete    SMOTE-based view completion (Alg. 1 & 2)
  balance     hybrid class balancing (Sec. 4.3)
  train       split + train + evaluate + figures for one or more tiers

Tiers (Sec. 6.4)
  baseline  complete four-view cases only
  tier1     + SMOTE view completion
  tier2     + hybrid class balancing   (final proposed model)

Examples
  python run_pipeline.py                              # everything, tier2
  python run_pipeline.py --tiers baseline tier1 tier2 # compare all tiers
  python run_pipeline.py --stages train --tiers tier2 # retrain only
  python run_pipeline.py --config configs/smoke_test.yaml
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from mvdcnn import balance, plots, preprocess, view_completion
from mvdcnn.config import load_config, resolve, seed_everything, tier_dir, work_path
from mvdcnn.evaluate import evaluate
from mvdcnn.split import describe, split_cases
from mvdcnn.train import fit

ALL_STAGES = ["preprocess", "complete", "balance", "train"]


def tier_cases(cfg: dict, tier: str) -> pd.DataFrame:
    t = cfg["tiers"][tier]
    if t["view_completion"] and t["balancing"]:
        return pd.read_csv(work_path(cfg, "cases_balanced.csv"))
    if t["view_completion"]:
        return pd.read_csv(work_path(cfg, "cases_completed.csv"))
    cases = pd.read_csv(work_path(cfg, "cases.csv"))
    cases = cases[cases["n_missing"] == 0].copy()
    cases["n_synth_views"] = 0
    if t["balancing"]:
        cases = balance.balance(cases, cfg)
    return cases


def run_tier(cfg: dict, tier: str) -> dict:
    seed_everything(cfg["seed"])
    out = tier_dir(cfg, tier)
    cases = tier_cases(cfg, tier)
    sp = split_cases(cases, cfg)
    sdir = resolve(cfg["paths"]["splits_dir"]) / tier
    sdir.mkdir(parents=True, exist_ok=True)
    for k, df in sp.items():
        df.to_csv(sdir / f"{k}.csv", index=False)
    print(f"\n===== {tier}: {cfg['tiers'][tier]} =====\n[split] {describe(sp)}")

    model, history = fit(cfg, sp["train"], sp["val"], out)
    result = evaluate(model, sp["test"], cfg, out)

    fig = out / "figures"
    fig.mkdir(exist_ok=True)
    plots.splits(sp, fig / "fig5_2_splits.png")
    plots.training_curves(history, fig / "fig5_5_training_curves.png")
    plots.confusion(result["test"], fig / "confusion_matrix.png")
    plots.roc(pd.read_csv(out / "test_predictions.csv"), result["test"]["auc"], fig / "roc_curve.png")
    return result


def dataset_figures(cfg: dict) -> None:
    fig = resolve(cfg["paths"]["results_dir"]) / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    cases_p, comp_p, bal_p = (work_path(cfg, n) for n in ("cases.csv", "cases_completed.csv", "cases_balanced.csv"))
    if cases_p.exists():
        plots.missing_views(pd.read_csv(cases_p), fig / "fig5_3_missing_views.png")
    if comp_p.exists() and bal_p.exists():
        comp = pd.read_csv(comp_p)
        plots.composition(comp, pd.read_csv(bal_p), fig / "fig5_4_composition.png")
        full = comp[comp["n_synth_views"] == 0]
        part = comp[comp["n_synth_views"] > 0]
        if len(full):
            plots.sample_views(full.iloc[0], fig / "fig5_1_sample_views.png")
        if len(part):
            plots.sample_views(part.iloc[0], fig / "sample_completed_case.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--stages", nargs="+", default=ALL_STAGES, choices=ALL_STAGES)
    ap.add_argument("--tiers", nargs="+", default=["tier2"], choices=["baseline", "tier1", "tier2"])
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. train.epochs=5")
    a = ap.parse_args()

    cfg = load_config(a.config, a.set)
    seed_everything(cfg["seed"])
    if "preprocess" in a.stages:
        preprocess.run(cfg)
    if "complete" in a.stages:
        view_completion.run(cfg)
    if "balance" in a.stages:
        balance.run(cfg)
    dataset_figures(cfg)

    if "train" in a.stages:
        results = {t: run_tier(cfg, t) for t in a.tiers}
        rows = [{"tier": t, **{k: r["test"][k] for k in ("accuracy", "precision", "recall", "specificity", "f1", "auc")}}
                for t, r in results.items()]
        table = pd.DataFrame(rows).set_index("tier")
        table.to_csv(resolve(cfg["paths"]["results_dir"]) / "summary.csv")
        print("\n===== Test-set summary =====")
        print((table * 100).round(2).to_string())
        with open(resolve(cfg["paths"]["results_dir"]) / "summary.json", "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
