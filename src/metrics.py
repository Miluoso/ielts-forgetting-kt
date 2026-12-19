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
    n_resamples: int = 1000,
    seed: int = 42,
    confidence_level: float = 0.95,
    ece_bins: int = 10,
) -> dict:
    """Estimate learner-cluster uncertainty for within-user AUC and calibration.

    Whole learners are sampled with replacement. Per-learner sufficient
    statistics make each resample O(n_learners * ece_bins), rather than
    rescanning every response for every draw.

    Global AUC is reported as a point estimate only: its cross-learner pair
    structure is not reducible to learner-level scalar sufficient statistics.
    No global-AUC confidence interval is fabricated by this bootstrap.
    """
    import pandas as pd
    from sklearn.metrics import roc_auc_score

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

    y = y_raw.astype(np.int8)
    codes, unique_users = pd.factorize(users, sort=False)
    if len(unique_users) < 2:
        raise ValueError("learner-cluster bootstrap requires at least two learners")

    # Canonicalize cluster order so row order does not change seeded draws.
    canonical_order = sorted(
        range(len(unique_users)),
        key=lambda i: (type(unique_users[i]).__name__, repr(unique_users[i])),
    )
    remap = np.empty(len(canonical_order), dtype=np.int64)
    for new_index, old_index in enumerate(canonical_order):
        remap[old_index] = new_index
    codes = remap[codes]
    n_users = len(unique_users)

    positive_by_user = np.bincount(codes, weights=y, minlength=n_users)
    row_count_by_user = np.bincount(codes, minlength=n_users)
    negative_by_user = row_count_by_user - positive_by_user
    pairs_by_user = positive_by_user * negative_by_user
    eligible = pairs_by_user > 0

    rank_frame = pd.DataFrame({"y": y, "p": p, "user": codes})
    rank_frame["rank"] = rank_frame.groupby("user", sort=False)["p"].rank(
        method="average"
    )
    positive_rank_sum = np.bincount(
        codes,
        weights=rank_frame["rank"].to_numpy(dtype=np.float64) * y,
        minlength=n_users,
    )
    user_auc = np.full(n_users, np.nan, dtype=np.float64)
    user_auc[eligible] = (
        positive_rank_sum[eligible]
        - positive_by_user[eligible] * (positive_by_user[eligible] + 1.0) / 2.0
    ) / pairs_by_user[eligible]

    probability_epsilon = np.finfo(np.float64).eps
    clipped = np.clip(p, probability_epsilon, 1.0 - probability_epsilon)
    brier_by_user = np.bincount(
        codes, weights=np.square(p - y), minlength=n_users
    )
    log_loss_by_user = np.bincount(
        codes,
        weights=-(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)),
        minlength=n_users,
    )

    bin_ids = np.minimum((p * ece_bins).astype(np.int64), ece_bins - 1)
    flat_bins = codes * ece_bins + bin_ids
    bin_count = np.bincount(
        flat_bins, minlength=n_users * ece_bins
    ).reshape(n_users, ece_bins)
    bin_positive = np.bincount(
        flat_bins, weights=y, minlength=n_users * ece_bins
    ).reshape(n_users, ece_bins)
    bin_probability = np.bincount(
        flat_bins, weights=p, minlength=n_users * ece_bins
    ).reshape(n_users, ece_bins)

    metric_names = (
        "within_user_auc_pair_weighted",
        "within_user_auc_learner_macro",
        "brier",
        "log_loss",
        "ece_equal_width",
    )

    def summarize(cluster_counts: np.ndarray) -> dict:
        row_weights = float(np.dot(cluster_counts, row_count_by_user))
        if row_weights <= 0:
            return {name: None for name in metric_names}

        eligible_counts = cluster_counts[eligible].astype(np.float64)
        eligible_total = float(eligible_counts.sum())
        if eligible_total > 0:
            learner_macro = float(
                np.dot(user_auc[eligible], eligible_counts) / eligible_total
            )
        else:
            learner_macro = None

        pair_weights = pairs_by_user[eligible] * eligible_counts
        pair_total = float(pair_weights.sum())
        if pair_total > 0:
            pair_weighted = float(
                np.dot(user_auc[eligible], pair_weights) / pair_total
            )
        else:
            pair_weighted = None

        brier = float(np.dot(cluster_counts, brier_by_user) / row_weights)
        log_loss_value = float(
            np.dot(cluster_counts, log_loss_by_user) / row_weights
        )

        bin_weights = np.asarray(cluster_counts @ bin_count, dtype=np.float64)
        bin_positive_totals = np.asarray(
            cluster_counts @ bin_positive, dtype=np.float64
        )
        bin_probability_totals = np.asarray(
            cluster_counts @ bin_probability, dtype=np.float64
        )
        nonempty = bin_weights > 0
        ece = float(
            np.sum(
                (bin_weights[nonempty] / row_weights)
                * np.abs(
                    bin_positive_totals[nonempty] / bin_weights[nonempty]
                    - bin_probability_totals[nonempty] / bin_weights[nonempty]
                )
            )
        )
        return {
            "within_user_auc_pair_weighted": pair_weighted,
            "within_user_auc_learner_macro": learner_macro,
            "brier": brier,
            "log_loss": log_loss_value,
            "ece_equal_width": ece,
        }

    point = summarize(np.ones(n_users, dtype=np.int64))
    point["global_auc"] = (
        float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    )

    calibration_bins = []
    for bin_index in range(ece_bins):
        count = int(bin_count[:, bin_index].sum())
        calibration_bins.append({
            "bin": bin_index,
            "n": count,
            "mean_probability": (
                float(bin_probability[:, bin_index].sum() / count)
                if count else None
            ),
            "observed_rate": (
                float(bin_positive[:, bin_index].sum() / count)
                if count else None
            ),
        })

    rng = np.random.default_rng(int(seed))
    distributions = {name: [] for name in metric_names}
    for _ in range(int(n_resamples)):
        sampled_users = rng.integers(0, n_users, size=n_users)
        multiplicities = np.bincount(sampled_users, minlength=n_users)
        sample_metrics = summarize(multiplicities)
        for name in metric_names:
            value = sample_metrics[name]
            if value is not None and np.isfinite(value):
                distributions[name].append(float(value))

    tail_probability = (1.0 - float(confidence_level)) / 2.0
    intervals = {}
    for name in metric_names:
        values = np.asarray(distributions[name], dtype=np.float64)
        if len(values):
            lower, upper = np.quantile(
                values, [tail_probability, 1.0 - tail_probability]
            )
            intervals[name] = {
                "lower": float(lower),
                "upper": float(upper),
                "valid_resamples": int(len(values)),
            }
        else:
            intervals[name] = {
                "lower": None,
                "upper": None,
                "valid_resamples": 0,
            }

    return {
        "bootstrap": {
            "unit": "user_id",
            "method": "percentile_cluster_bootstrap",
            "resamples": int(n_resamples),
            "seed": int(seed),
            "confidence_level": float(confidence_level),
            "ece_bins": int(ece_bins),
            "ece_bin_strategy": "equal_width",
            "global_auc_ci": "not_estimated_by_learner_scalar_bootstrap",
        },
        "n_users": int(n_users),
        "n_users_with_both_classes": int(eligible.sum()),
        "n_pairs": int(pairs_by_user.sum()),
        "point_estimate": point,
        "confidence_intervals": intervals,
        "calibration_bins": calibration_bins,
    }



def paired_learner_cluster_bootstrap_differences(
    y_true,
    p_reference,
    p_candidate,
    users,
    *,
    reference_row_ids=None,
    candidate_row_ids=None,
    n_resamples: int = 1000,
    seed: int = 42,
    confidence_level: float = 0.95,
    ece_bins: int = 10,
) -> dict:
    """Paired learner-cluster bootstrap for candidate-minus-reference deltas.

    Inputs must be row-aligned: labels, learner IDs and event order must match
    exactly. Explicit unique, non-missing event row IDs are mandatory and
    must match exactly in the same order before any bootstrap draw. Each draw
    resamples whole learners once and applies the same draw to both vectors.

    Confidence intervals are returned for within-user AUC and calibration
    metrics. Global AUC delta is a point estimate only; this scalar-sufficient-
    statistic implementation does not claim a global-AUC confidence interval.
    """
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    y_raw = np.asarray(y_true)
    p0 = np.asarray(p_reference, dtype=np.float64)
    p1 = np.asarray(p_candidate, dtype=np.float64)
    users = np.asarray(users)

    arrays = (y_raw, p0, p1, users)
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("labels, predictions, and users must be one-dimensional")
    if len(y_raw) == 0 or any(len(array) != len(y_raw) for array in arrays[1:]):
        raise ValueError("paired labels, predictions, and users must have equal non-zero lengths")
    if not np.isin(y_raw, [0, 1]).all():
        raise ValueError("labels must contain only binary values")
    for name, prediction in (("reference", p0), ("candidate", p1)):
        if not np.isfinite(prediction).all() or np.any((prediction < 0) | (prediction > 1)):
            raise ValueError(f"{name} predictions must be finite probabilities in [0, 1]")
    if pd.isna(users).any():
        raise ValueError("users must contain non-missing learner IDs")
    if reference_row_ids is None or candidate_row_ids is None:
        raise ValueError("paired model comparison requires explicit row IDs")
    reference_ids = np.asarray(reference_row_ids)
    candidate_ids = np.asarray(candidate_row_ids)
    if (
        reference_ids.ndim != 1
        or candidate_ids.ndim != 1
        or len(reference_ids) != len(y_raw)
        or len(candidate_ids) != len(y_raw)
    ):
        raise ValueError("paired row IDs must be one-dimensional and match prediction length")
    if pd.isna(reference_ids).any() or pd.isna(candidate_ids).any():
        raise ValueError("paired row IDs must not contain missing values")
    if not pd.Index(reference_ids).is_unique or not pd.Index(candidate_ids).is_unique:
        raise ValueError("paired row IDs must be unique within each model")
    if not np.array_equal(reference_ids, candidate_ids):
        raise ValueError("paired model comparison requires identical row IDs in identical order")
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

    y = y_raw.astype(np.int8)
    codes, unique_users = pd.factorize(users, sort=False)
    if len(unique_users) < 2:
        raise ValueError("paired learner bootstrap requires at least two learners")

    canonical_order = sorted(
        range(len(unique_users)),
        key=lambda i: (type(unique_users[i]).__name__, repr(unique_users[i])),
    )
    remap = np.empty(len(canonical_order), dtype=np.int64)
    for new_index, old_index in enumerate(canonical_order):
        remap[old_index] = new_index
    codes = remap[codes]
    n_users = len(unique_users)

    positive_by_user = np.bincount(codes, weights=y, minlength=n_users)
    row_count_by_user = np.bincount(codes, minlength=n_users)
    negative_by_user = row_count_by_user - positive_by_user
    pairs_by_user = positive_by_user * negative_by_user
    eligible = pairs_by_user > 0
    if not eligible.any():
        raise ValueError("paired learner bootstrap requires at least one learner with both outcome classes")

    def model_sufficient_statistics(probabilities: np.ndarray) -> dict:
        rank_frame = pd.DataFrame({"y": y, "p": probabilities, "user": codes})
        rank_frame["rank"] = rank_frame.groupby("user", sort=False)["p"].rank(
            method="average"
        )
        positive_rank_sum = np.bincount(
            codes,
            weights=rank_frame["rank"].to_numpy(dtype=np.float64) * y,
            minlength=n_users,
        )
        user_auc = np.full(n_users, np.nan, dtype=np.float64)
        user_auc[eligible] = (
            positive_rank_sum[eligible]
            - positive_by_user[eligible] * (positive_by_user[eligible] + 1.0) / 2.0
        ) / pairs_by_user[eligible]

        clipped = np.clip(
            probabilities, np.finfo(np.float64).eps,
            1.0 - np.finfo(np.float64).eps,
        )
        brier_by_user = np.bincount(
            codes, weights=np.square(probabilities - y), minlength=n_users
        )
        log_loss_by_user = np.bincount(
            codes,
            weights=-(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)),
            minlength=n_users,
        )

        bin_ids = np.minimum(
            (probabilities * ece_bins).astype(np.int64), ece_bins - 1
        )
        flat_bins = codes * ece_bins + bin_ids
        bin_count = np.bincount(
            flat_bins, minlength=n_users * ece_bins
        ).reshape(n_users, ece_bins)
        bin_positive = np.bincount(
            flat_bins, weights=y, minlength=n_users * ece_bins
        ).reshape(n_users, ece_bins)
        bin_probability = np.bincount(
            flat_bins, weights=probabilities, minlength=n_users * ece_bins
        ).reshape(n_users, ece_bins)
        return {
            "user_auc": user_auc,
            "brier_by_user": brier_by_user,
            "log_loss_by_user": log_loss_by_user,
            "bin_count": bin_count,
            "bin_positive": bin_positive,
            "bin_probability": bin_probability,
        }

    reference = model_sufficient_statistics(p0)
    candidate = model_sufficient_statistics(p1)

    def ece_for(counts: np.ndarray, stats: dict, row_weight: float) -> float:
        bin_weights = np.asarray(counts @ stats["bin_count"], dtype=np.float64)
        bin_positive = np.asarray(counts @ stats["bin_positive"], dtype=np.float64)
        bin_probability = np.asarray(counts @ stats["bin_probability"], dtype=np.float64)
        nonempty = bin_weights > 0
        return float(np.sum(
            (bin_weights[nonempty] / row_weight)
            * np.abs(
                bin_positive[nonempty] / bin_weights[nonempty]
                - bin_probability[nonempty] / bin_weights[nonempty]
            )
        ))

    def summarize(counts: np.ndarray) -> dict:
        row_weight = float(np.dot(counts, row_count_by_user))
        if row_weight <= 0:
            return {}

        selected = counts[eligible].astype(np.float64)
        selected_total = float(selected.sum())
        if selected_total > 0:
            macro_delta = float(np.dot(
                candidate["user_auc"][eligible] - reference["user_auc"][eligible],
                selected,
            ) / selected_total)
        else:
            macro_delta = None

        pair_weights = pairs_by_user[eligible] * selected
        pair_total = float(pair_weights.sum())
        if pair_total > 0:
            pair_delta = float(np.dot(
                candidate["user_auc"][eligible] - reference["user_auc"][eligible],
                pair_weights,
            ) / pair_total)
        else:
            pair_delta = None

        brier_delta = float(np.dot(
            counts,
            candidate["brier_by_user"] - reference["brier_by_user"],
        ) / row_weight)
        log_loss_delta = float(np.dot(
            counts,
            candidate["log_loss_by_user"] - reference["log_loss_by_user"],
        ) / row_weight)
        ece_delta = (
            ece_for(counts, candidate, row_weight)
            - ece_for(counts, reference, row_weight)
        )
        return {
            "within_user_auc_pair_weighted": pair_delta,
            "within_user_auc_learner_macro": macro_delta,
            "brier": brier_delta,
            "log_loss": log_loss_delta,
            "ece_equal_width": ece_delta,
        }

    point = summarize(np.ones(n_users, dtype=np.int64))
    if len(np.unique(y)) == 2:
        point["global_auc"] = float(roc_auc_score(y, p1) - roc_auc_score(y, p0))
    else:
        point["global_auc"] = None

    metric_names = (
        "within_user_auc_pair_weighted",
        "within_user_auc_learner_macro",
        "brier",
        "log_loss",
        "ece_equal_width",
    )
    rng = np.random.default_rng(int(seed))
    distributions = {name: [] for name in metric_names}
    for _ in range(int(n_resamples)):
        sampled_users = rng.integers(0, n_users, size=n_users)
        counts = np.bincount(sampled_users, minlength=n_users)
        values = summarize(counts)
        for name in metric_names:
            value = values.get(name)
            if value is not None and np.isfinite(value):
                distributions[name].append(float(value))

    tail_probability = (1.0 - float(confidence_level)) / 2.0
    intervals = {}
    for name in metric_names:
        values = np.asarray(distributions[name], dtype=np.float64)
        if len(values):
            lower, upper = np.quantile(
                values, [tail_probability, 1.0 - tail_probability]
            )
            intervals[name] = {
                "lower": float(lower),
                "upper": float(upper),
                "valid_resamples": int(len(values)),
            }
        else:
            intervals[name] = {
                "lower": None,
                "upper": None,
                "valid_resamples": 0,
            }

    return {
        "bootstrap": {
            "unit": "user_id",
            "method": "paired_percentile_cluster_bootstrap",
            "comparison_direction": "candidate_minus_reference",
            "resamples": int(n_resamples),
            "seed": int(seed),
            "confidence_level": float(confidence_level),
            "ece_bins": int(ece_bins),
            "ece_bin_strategy": "equal_width",
            "global_auc_ci": "not_estimated_by_paired_learner_scalar_bootstrap",
        },
        "n_users": int(n_users),
        "n_users_with_both_classes": int(eligible.sum()),
        "n_pairs": int(pairs_by_user.sum()),
        "point_difference": point,
        "confidence_intervals": intervals,
    }
