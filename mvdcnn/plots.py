"""Figures from the thesis / slides: missing-view distribution (Fig 5.3),
dataset composition (Fig 5.4), split sizes (Fig 5.2), training curves
(Fig 5.5), test confusion matrix and ROC curve, sample views (Fig 5.1)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .preprocess import VIEW_COLS


def _bar(ax, labels, values, title, ylabel="Number of Cases"):
    bars = ax.bar(labels, values, color="#1f77b4")
    ax.bar_label(bars, fmt="%d", padding=2)
    ax.set_title(title)
    ax.set_ylabel(ylabel)


def missing_views(cases: pd.DataFrame, out: Path) -> None:
    c = cases["n_missing"].value_counts()
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    _bar(ax, ["1 missing view", "2 missing views", "3 missing views\n(discarded)"],
         [c.get(1, 0), c.get(2, 0), c.get(3, 0)], "Missing View Distribution in Original Dataset")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def composition(completed: pd.DataFrame, final: pd.DataFrame, out: Path) -> None:
    syn = completed["n_synth_views"] > 0
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    _bar(ax, ["Complete cases", "SMOTE-completed", "Completed dataset", "Benign (final)", "Malignant (final)"],
         [(~syn).sum(), syn.sum(), len(completed), (final["label"] == 0).sum(), (final["label"] == 1).sum()],
         "Dataset Composition After SMOTE View Completion and Balancing")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def splits(sp: dict[str, pd.DataFrame], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    names = ["Train", "Validation", "Test"]
    sizes = [len(sp[k]) for k in ("train", "val", "test")]
    _bar(ax, names, sizes, "Train / Validation / Test Split", "Number of Samples")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def training_curves(history: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, key, title in zip(axes, ["loss", "acc", "auc"], ["Loss", "Accuracy", "AUC"]):
        ax.plot(history["epoch"], history[f"train_{key}"], "o-", ms=4, label="Train")
        ax.plot(history["epoch"], history[f"val_{key}"], "s-", ms=4, label="Val")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def confusion(m: dict, out: Path) -> None:
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Benign", "Malignant"])
    ax.set_yticks([0, 1], ["Benign", "Malignant"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix - Test Set")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def roc(preds: pd.DataFrame, auc: float, out: Path) -> None:
    fpr, tpr, _ = roc_curve(preds["label"], preds["prob_malignant"])
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, lw=2, label=f"MV-DCNN (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("ROC Curve - Test Set")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def sample_views(case: pd.Series, out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6))
    names = {"LCC": "Left CC", "LMLO": "Left MLO", "RCC": "Right CC", "RMLO": "Right MLO"}
    for ax, v in zip(axes, VIEW_COLS):
        ax.imshow(cv2.imread(case[v], cv2.IMREAD_GRAYSCALE), cmap="gray")
        tag = " (synthetic)" if bool(case.get(f"{v}_synth", False)) else ""
        ax.set_title(names[v] + tag)
        ax.axis("off")
    fig.suptitle(f"{case['patient_id']} - {'Malignant' if case['label'] == 1 else 'Benign'}")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
