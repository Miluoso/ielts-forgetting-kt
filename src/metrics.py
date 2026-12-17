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




def learner_cluster_bootstrap_metrics(
    y,
    p,
    users,
    *,
    n_resamples: int = 500,
    seed: int = 42,
    confidence_level: float = 0.95,
    ece_bins: int = 10,
) -> dict:
    """Learner-cluster bootstrap CIs for within-user AUC and calibration.

    Whole learners are resampled with replacement. Per-learner sufficient
    statistics make each resample O(number of learners), rather than scanning
    all interaction rows repeatedly. Global AUC and AP are reported as point
    estimates; their exact cluster-bootstrap intervals are intentionally not
    approximated by a learner-macro interval.
    """
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_raw = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    users = np.asarray(users)

    if y_raw.ndim != 1 or p.ndim != 1 or users.ndim != 1:
        raise ValueError("y, p, and users must be one-dimensional")
    if len(y_raw) == 0 or not (len(y_raw) == len(p) == len(users)):
        raise ValueError("y, p, and users must have equal non-zero lengths")
    if not np.isin(y_raw, [0, 1]).all():
        raise ValueError("y must contain only binary labels")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("p must contain finite probabilities in [0, 1]")
    if pd.isna(users).any():
        raise ValueError("users must contain non-missing learner IDs")
    if (
        isinstance(n_resamples, bool)
        or not isinstance(n_resamples, (int, np.integer))
        or n_resamples < 2
    ):
        raise ValueError("n_resamples must be an integer of at least 2")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if (
        isinstance(ece_bins, bool)
        or not isinstance(ece_bins, (int, np.integer))
        or ece_bins < 2
    ):
        raise ValueError("ece_bins must be an integer of at least 2")
    if not np.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be finite and between 0 and 1")
    if len(np.unique(y_raw)) < 2:
        raise ValueError("global AUC requires both outcome classes")

    y = y_raw.astype(np.int8)
    codes_raw, unique_users = pd.factorize(users, sort=False)
    if len(unique_users) < 2:
        raise ValueError("learner-cluster bootstrap requires at least two learners")

    # Canonical cluster order makes seeded draws invariant to row order.
    canonical_order = sorted(
        range(len(unique_users)),
        key=lambda i: (type(unique_users[i]).__name__, repr(unique_users[i])),
    )
    remap = np.empty(len(canonical_order), dtype=np.int64)
    for new_index, old_index in enumerate(canonical_order):
        remap[old_index] = new_index
    codes = remap[codes_raw]
    n_users = len(unique_users)

    row_counts = np.bincount(codes, minlength=n_users).astype(np.float64)
    positive_counts = np.bincount(
        codes, weights=y, minlength=n_users
    ).astype(np.float64)
    negative_counts = row_counts - positive_counts
    pair_counts = positive_counts * negative_counts
    eligible = pair_counts > 0

    # Calculate one AUC per eligible learner. This is the sufficient statistic
    # for both learner-macro and pair-weighted AUC under cluster resampling.
    frame = pd.DataFrame({"user": codes, "y": y, "p": p})
    frame["_rank"] = frame.groupby("user", sort=False)["p"].rank(method="average")
    positive_rank_sum = np.bincount(
        codes,
        weights=frame["_rank"].to_numpy(dtype=np.float64) * y,
        minlength=n_users,
    )
    user_auc = np.full(n_users, np.nan, dtype=np.float64)
    user_auc[eligible] = (
        positive_rank_sum[eligible]
        - positive_counts[eligible] * (positive_counts[eligible] + 1.0) / 2.0
    ) / pair_counts[eligible]

    clipped = np.clip(p, 1e-7, 1.0 - 1e-7)
    brier_rows = np.square(p - y)
    log_loss_rows = -(
        y * np.log(clipped) + (1 - y) * np.log1p(-clipped)
    )
    bin_ids = np.minimum((p * ece_bins).astype(np.int64), ece_bins - 1)

    brier_by_user = np.bincount(
        codes, weights=brier_rows, minlength=n_users
    )
    log_loss_by_user = np.bincount(
        codes, weights=log_loss_rows, minlength=n_users
    )
    flattened_bins = codes * ece_bins + bin_ids
    bin_counts = np.bincount(
        flattened_bins, minlength=n_users * ece_bins
    ).reshape(n_users, ece_bins).astype(np.float64)
    bin_positive = np.bincount(
        flattened_bins, weights=y, minlength=n_users * ece_bins
    ).reshape(n_users, ece_bins)
    bin_probability = np.bincount(
        flattened_bins, weights=p, minlength=n_users * ece_bins
    ).reshape(n_users, ece_bins)

    def summarize(multiplicities: np.ndarray) -> dict:
        row_weight = float(np.dot(multiplicities, row_counts))
        if row_weight <= 0:
            return {}

        learner_weights = multiplicities[eligible]
        eligible_weight = float(learner_weights.sum())
        if eligible_weight > 0:
            macro_auc = float(
                np.dot(learner_weights, user_auc[eligible]) / eligible_weight
            )
            pair_weights = learner_weights * pair_counts[eligible]
            pair_weight_total = float(pair_weights.sum())
            pair_auc = (
                float(np.dot(pair_weights, user_auc[eligible]) / pair_weight_total)
                if pair_weight_total > 0 else None
            )
        else:
            macro_auc = None
            pair_auc = None

        weighted_bins = np.sum(bin_counts * multiplicities[:, None], axis=0)
        positive_bins = np.sum(bin_positive * multiplicities[:, None], axis=0)
        probability_bins = np.sum(bin_probability * multiplicities[:, None], axis=0)
        nonempty = weighted_bins > 0
        ece = float(
            np.sum(
                (weighted_bins[nonempty] / row_weight)
                * np.abs(
                    positive_bins[nonempty] / weighted_bins[nonempty]
                    - probability_bins[nonempty] / weighted_bins[nonempty]
                )
            )
        )
        return {
            "within_user_auc_pair_weighted": pair_auc,
            "within_user_auc_learner_macro": macro_auc,
            "brier": float(np.dot(multiplicities, brier_by_user) / row_weight),
            "log_loss": float(np.dot(multiplicities, log_loss_by_user) / row_weight),
            "ece_equal_width": ece,
        }

    metric_names = (
        "within_user_auc_pair_weighted",
        "within_user_auc_learner_macro",
        "brier",
        "log_loss",
        "ece_equal_width",
    )
    unit_weights = np.ones(n_users, dtype=np.float64)
    point_cluster_metrics = summarize(unit_weights)
    point = {
        "global_auc": float(roc_auc_score(y, p)),
        "global_average_precision": float(average_precision_score(y, p)),
        **point_cluster_metrics,
    }

    rng = np.random.default_rng(int(seed))
    distributions = {name: [] for name in metric_names}
    for _ in range(int(n_resamples)):
        sampled = rng.integers(0, n_users, size=n_users)
        multiplicities = np.bincount(sampled, minlength=n_users).astype(np.float64)
        result = summarize(multiplicities)
        for name in metric_names:
            value = result.get(name)
            if value is not None and np.isfinite(value):
                distributions[name].append(float(value))

    alpha = (1.0 - float(confidence_level)) / 2.0
    intervals = {}
    for name in metric_names:
        values = np.asarray(distributions[name], dtype=np.float64)
        if values.size:
            lower, upper = np.quantile(values, [alpha, 1.0 - alpha])
            intervals[name] = {
                "lower": float(lower),
                "upper": float(upper),
                "valid_resamples": int(values.size),
                "attempted_resamples": int(n_resamples),
            }
        else:
            intervals[name] = {
                "lower": None,
                "upper": None,
                "valid_resamples": 0,
                "attempted_resamples": int(n_resamples),
            }

    return {
        "bootstrap": {
            "unit": "user_id",
            "resamples": int(n_resamples),
            "seed": int(seed),
            "confidence_level": float(confidence_level),
            "ece_bins": int(ece_bins),
            "ece_bin_strategy": "equal_width",
            "ci_method": "percentile_cluster_bootstrap",
            "global_auc_ci": "not_computed",
            "global_average_precision_ci": "not_computed",
        },
        "n_users": int(n_users),
        "n_users_with_both_classes": int(eligible.sum()),
        "n_pairs": int(pair_counts.sum()),
        "point_estimate": point,
        "confidence_intervals": intervals,
    }
