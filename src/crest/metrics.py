"""Evaluation metrics used in the CREST manuscript."""

from __future__ import annotations

from collections import Counter
from typing import Dict

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder


def bpms_score(y_true, y_pred) -> float:
    """Balanced Partition Matching Score (BPMS), Methods Eqs. (14)-(18).

    Computes optimal one-to-one Hungarian matching over pairwise Dice
    similarities between predicted clusters and reference labels, then divides
    by ``max(K, T)`` so both unmatched clusters and missed cell types are
    penalized symmetrically.
    """
    le_t = LabelEncoder().fit(np.asarray(y_true).astype(str))
    le_p = LabelEncoder().fit(np.asarray(y_pred).astype(str))
    t = le_t.transform(np.asarray(y_true).astype(str))
    p = le_p.transform(np.asarray(y_pred).astype(str))

    n_true = len(le_t.classes_)
    n_pred = len(le_p.classes_)
    if n_true == 0 or n_pred == 0:
        return 0.0

    contingency = np.zeros((n_pred, n_true), dtype=np.float64)
    for pi, ti in zip(p, t):
        contingency[pi, ti] += 1.0

    pred_sizes = contingency.sum(axis=1, keepdims=True)
    true_sizes = contingency.sum(axis=0, keepdims=True)
    denom = pred_sizes + true_sizes
    dice = np.divide(2.0 * contingency, denom, out=np.zeros_like(contingency), where=denom > 0)

    row_ind, col_ind = linear_sum_assignment(-dice)
    matched_sum = float(dice[row_ind, col_ind].sum())
    return matched_sum / float(max(n_pred, n_true))


def purity_score(y_true, y_pred) -> float:
    """Cluster purity across predicted communities."""
    true_str = np.asarray(y_true).astype(str)
    pred_str = np.asarray(y_pred).astype(str)
    total = 0
    for cluster in set(pred_str):
        mask = pred_str == cluster
        total += max(Counter(true_str[mask]).values())
    return float(total) / float(len(true_str)) if len(true_str) else 0.0


def gmean_score(y_true, y_pred) -> float:
    """Geometric mean of rare-cell sensitivity (recall) and specificity."""
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    tp = int(((yp == 1) & (yt == 1)).sum())
    tn = int(((yp == 0) & (yt == 0)).sum())
    fp = int(((yp == 1) & (yt == 0)).sum())
    fn = int(((yp == 0) & (yt == 1)).sum())
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return float(np.sqrt(sens * spec))


def evaluate_clustering(y_true, y_pred) -> Dict[str, float]:
    """Compute global partition metrics (BPMS, NMI, AMI, ARI, Purity)."""
    yt = np.asarray(y_true).astype(str)
    yp = np.asarray(y_pred).astype(str)
    return {
        "BPMS": float(bpms_score(yt, yp)),
        "NMI": float(normalized_mutual_info_score(yt, yp)),
        "AMI": float(adjusted_mutual_info_score(yt, yp)),
        "ARI": float(adjusted_rand_score(yt, yp)),
        "Purity": float(purity_score(yt, yp)),
        "n_clusters": int(len(set(yp))),
    }


def evaluate_detection(is_rare_true, is_rare_pred) -> Dict[str, float]:
    """Compute binary rare-cell detection metrics (F1, Precision, Recall, MCC, G-mean, Kappa)."""
    yt = np.asarray(is_rare_true).astype(int)
    yp = np.asarray(is_rare_pred).astype(int)
    return {
        "F1": float(f1_score(yt, yp, zero_division=0)),
        "Precision": float(precision_score(yt, yp, zero_division=0)),
        "Recall": float(recall_score(yt, yp, zero_division=0)),
        "MCC": float(matthews_corrcoef(yt, yp)) if len(set(yt)) > 1 and len(set(yp)) > 1 else 0.0,
        "G_mean": float(gmean_score(yt, yp)),
        "Kappa": float(cohen_kappa_score(yt, yp)) if len(set(yt)) > 1 or len(set(yp)) > 1 else 0.0,
    }
