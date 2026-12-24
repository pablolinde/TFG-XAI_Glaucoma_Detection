from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    y_true, y_prob = np.ravel(y_true), np.ravel(y_prob)
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # Align arrays: precision and recall have one extra element (at threshold=1.0)
    # Use only the first len(thresholds) elements to match threshold indices
    precision = precision[:len(thresholds)]
    recall = recall[:len(thresholds)]
    f1_scores = (2 * precision * recall) / (precision + recall + 1e-8)
    best_idx = int(np.nanargmax(f1_scores))
    best_threshold = float(thresholds[best_idx])
    return best_threshold, float(f1_scores[best_idx])


def find_best_f2_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Find threshold that maximizes F2-score (5x weight on recall vs precision)."""
    y_true, y_prob = np.ravel(y_true), np.ravel(y_prob)
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # Align arrays: precision and recall have one extra element (at threshold=1.0)
    # Use only the first len(thresholds) elements to match threshold indices
    precision = precision[:len(thresholds)]
    recall = recall[:len(thresholds)]
    f2_scores = (5 * precision * recall) / (4 * precision + recall + 1e-8)
    best_idx = int(np.nanargmax(f2_scores))
    best_threshold = float(thresholds[best_idx])
    return best_threshold, float(f2_scores[best_idx])


def find_best_se_at_95sp_threshold(y_true: np.ndarray, y_prob: np.ndarray, min_specificity: float = 0.95) -> Tuple[float, float]:
    """Find threshold that maximizes sensitivity at 95% specificity."""
    result = sensitivity_at_95_specificity(y_true, y_prob, min_specificity)
    return float(result["threshold"]), float(result["se_at_95sp"])


def sensitivity_at_95_specificity(y_true: np.ndarray, y_prob: np.ndarray, min_specificity: float = 0.95):
    y_true, y_prob = np.ravel(y_true), np.ravel(y_prob)
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    specificity = 1.0 - fpr
    valid = np.where(specificity >= min_specificity)[0]
    if len(valid) == 0:
        best_idx = int(np.argmax(specificity))
    else:
        best_idx = valid[np.argmax(tpr[valid])]
    return {
        "se_at_95sp": float(tpr[best_idx]),
        "threshold": float(thresholds[best_idx]),
        "specificity": float(specificity[best_idx]),
    }


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_true, y_prob = np.ravel(y_true), np.ravel(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc": float(roc_auc_score(y_true, y_prob)),
        "auc_pr": float(average_precision_score(y_true, y_prob)),
    }
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics.update({
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    })
    return metrics


def compute_multilabel_pr_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray | None = None,
) -> Tuple[list[float], float]:
    if y_true.ndim != 2 or y_prob.ndim != 2:
        raise ValueError("y_true and y_prob must be 2D arrays for multilabel PR-AUC.")

    num_classes = y_true.shape[1]
    per_class: list[float] = []
    for k in range(num_classes):
        if mask is not None:
            valid = mask[:, k] > 0.5
        else:
            valid = np.ones(y_true.shape[0], dtype=bool)

        if not np.any(valid):
            per_class.append(float("nan"))
            continue

        y_true_k = y_true[valid, k]
        y_prob_k = y_prob[valid, k]
        if np.unique(y_true_k).size < 2:
            per_class.append(float("nan"))
            continue

        per_class.append(float(average_precision_score(y_true_k, y_prob_k)))

    macro = float(np.nanmean(per_class)) if np.any(np.isfinite(per_class)) else float("nan")
    return per_class, macro
