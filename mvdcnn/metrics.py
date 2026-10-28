"""Evaluation metrics (Sec. 4.5, Eqs. 4.1-4.7). Malignant = positive class."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    def div(a, b):
        return float(a / b) if b else 0.0

    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:      # only one class present
        auc = float("nan")
    return {
        "accuracy": div(tp + tn, tp + tn + fp + fn),       # 4.1
        "precision": precision,                            # 4.2
        "recall": recall,                                  # 4.3 (sensitivity)
        "specificity": div(tn, tn + fp),                   # 4.4
        "f1": div(2 * precision * recall, precision + recall),  # 4.5
        "auc": auc,                                        # 4.6
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def format_metrics(m: dict) -> str:
    keys = ["accuracy", "precision", "recall", "specificity", "f1", "auc"]
    names = ["Accuracy", "Precision", "Recall (Sensitivity)", "Specificity", "F1-score", "AUC"]
    lines = [f"  {n:<22}{100 * m[k]:6.2f}%" for k, n in zip(keys, names)]
    lines.append(f"  Confusion matrix: TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}")
    return "\n".join(lines)
