"""评估指标：统一入口，保证基线/进阶/主模型用同一套尺子。"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_report(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "n": int(len(y_true)),
        "pos_rate": float(y_true.mean()),
        "auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "ap": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan"),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def format_report(name: str, r: dict) -> str:
    return (
        f"{name:<22} n={r['n']:>10,}  pos={r['pos_rate']:.3f}  "
        f"AUC={r['auc']:.4f}  AP={r['ap']:.4f}  F1={r['f1']:.4f}  "
        f"P={r['precision']:.4f}  R={r['recall']:.4f}"
    )


def delta_auc(base: float, new: float) -> str:
    d = new - base
    return f"{d:+.4f}"



def within_user_auc_metrics(y, p, users) -> dict:
    """Return pair-weighted and equal-learner within-user AUC summaries.

    Pair-weighted AUC weights learner u by n_positive[u] * n_negative[u].
    Learner-macro AUC gives each eligible learner equal weight. Learners with
    only one outcome class are excluded from both metrics.
    """
    import pandas as pd

    y_raw = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    users = np.asarray(users)
    if y_raw.ndim != 1 or p.ndim != 1 or users.ndim != 1:
        raise ValueError("y, p, and users must be one-dimensional")
    if not (len(y_raw) == len(p) == len(users)):
        raise ValueError("y, p, and users must have equal lengths")
    if len(y_raw) == 0:
        return {
            "pair_weighted": float("nan"),
            "learner_macro": float("nan"),
            "n_learners": 0,
            "n_pairs": 0,
        }
    if not np.isin(y_raw, [0, 1]).all():
        raise ValueError("y must contain only binary labels")
    if not np.isfinite(p).all():
        raise ValueError("p must contain finite predictions")
    if pd.isna(users).any():
        raise ValueError("users must contain non-missing learner IDs")
    y = y_raw.astype(np.int8)

    frame = pd.DataFrame({"y": y, "p": p, "u": users})
    frame["_rank"] = frame.groupby("u", sort=False)["p"].rank(method="average")
    aucs, weights = [], []
    for _, group in frame.groupby("u", sort=False):
        positives = int((group["y"] == 1).sum())
        negatives = int((group["y"] == 0).sum())
        if positives == 0 or negatives == 0:
            continue
        rank_sum = float(group.loc[group["y"] == 1, "_rank"].sum())
        pairs = positives * negatives
        auc = (rank_sum - positives * (positives + 1) / 2.0) / pairs
        aucs.append(float(auc))
        weights.append(pairs)

    if not aucs:
        return {
            "pair_weighted": float("nan"),
            "learner_macro": float("nan"),
            "n_learners": 0,
            "n_pairs": 0,
        }

    aucs_array = np.asarray(aucs, dtype=np.float64)
    weights_array = np.asarray(weights, dtype=np.float64)
    return {
        "pair_weighted": float(np.average(aucs_array, weights=weights_array)),
        "learner_macro": float(aucs_array.mean()),
        "n_learners": int(len(aucs)),
        "n_pairs": int(weights_array.sum()),
    }
