"""56 Small-sample IELTS review-log evaluation.

This pilot accepts only the anonymized column schema in docs/ielts_review_log_template.csv.
It evaluates repeat-item events with calendar-time, strictly past-only features.
It does not estimate causal scheduling effects or prove generalization beyond the
learners represented in the supplied log.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".pydeps"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import add_causal_temporal_features
from metrics import (
    learner_cluster_bootstrap_metrics,
    paired_learner_cluster_bootstrap_differences,
    within_user_auc_metrics,
)

DEFAULT_OUTPUT = ROOT / "results" / "ielts_pilot_metrics.json"
SEED = 42
BOOTSTRAP_RESAMPLES = 1000
ECE_BINS = 10
PRIOR_STRENGTH = 20.0

REQUIRED_COLUMNS = {
    "learner_id",
    "item_id",
    "event_ts_utc",
    "outcome",
}
ALLOWED_COLUMNS = REQUIRED_COLUMNS | {
    "review_grade",
    "exercise_mode",
    "error_category",
    "source",
}
FEATURE_COLUMNS = [
    "log_user_item_gap_before",
    "log1p_user_item_events_before",
    "user_item_success_rate_before",
    "log1p_item_events_before",
    "item_success_rate_before",
    "log1p_user_events_before",
    "user_success_rate_before",
    "log1p_global_events_before",
    "global_success_rate_before",
    "log1p_user_item_reps_1d_before",
    "user_item_success_rate_1d_before",
    "log1p_user_item_reps_7d_before",
    "user_item_success_rate_7d_before",
    "log1p_user_item_reps_30d_before",
    "user_item_success_rate_30d_before",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_utc_timestamp(value: str) -> float:
    """Parse an ISO-8601 timestamp; timezone information is mandatory."""
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "cutoff must be a valid timezone-aware ISO-8601 timestamp"
        ) from exc
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise argparse.ArgumentTypeError(
            "cutoff must include an explicit timezone, preferably Z"
        )
    return float(stamp.tz_convert("UTC").timestamp())


def load_ielts_log(path: Path) -> tuple[pd.DataFrame, str]:
    """Read the strict anonymized schema and reject unknown potentially sensitive columns."""
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    if raw.empty:
        raise ValueError("IELTS review log is empty")

    missing = sorted(REQUIRED_COLUMNS.difference(raw.columns))
    extra = sorted(set(raw.columns).difference(ALLOWED_COLUMNS))
    if missing:
        raise ValueError(f"IELTS log is missing required columns: {missing}")
    if extra:
        raise ValueError(
            "IELTS log contains columns outside the approved minimal schema; "
            f"remove them before analysis: {extra}"
        )
    if raw[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("required fields must not be missing")

    learner_ids = raw["learner_id"].astype(str).str.strip()
    item_ids = raw["item_id"].astype(str).str.strip()
    if (learner_ids == "").any() or (item_ids == "").any():
        raise ValueError("learner_id and item_id must be non-empty pseudonymous keys")
    if learner_ids.str.len().gt(128).any() or item_ids.str.len().gt(128).any():
        raise ValueError("learner_id and item_id must be at most 128 characters")

    timestamps: list[float] = []
    for row_number, value in enumerate(raw["event_ts_utc"], start=2):
        try:
            stamp = pd.Timestamp(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid event_ts_utc at CSV row {row_number}") from exc
        if pd.isna(stamp) or stamp.tzinfo is None:
            raise ValueError(
                f"event_ts_utc at CSV row {row_number} must include a timezone"
            )
        timestamps.append(float(stamp.tz_convert("UTC").timestamp()))

    labels = pd.to_numeric(raw["outcome"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("outcome must contain only objective binary labels 0 or 1")

    events = pd.DataFrame({
        "user_id": learner_ids,
        "item_id": item_ids,
        "event_ts": np.asarray(timestamps, dtype=np.float64),
        "outcome": labels.astype(np.int8).to_numpy(),
    })
    duplicate_key = events.duplicated(
        subset=["user_id", "item_id", "event_ts"], keep=False
    )
    if duplicate_key.any():
        raise ValueError(
            "duplicate learner_id/item_id/event_ts rows found; resolve simultaneous "
            "duplicate reviews before fitting"
        )

    events = events.sort_values(
        ["event_ts", "user_id", "item_id"], kind="mergesort"
    ).reset_index(drop=True)
    return events, sha256_file(path)


def build_ielts_features(events: pd.DataFrame) -> pd.DataFrame:
    """Use the shared strictly-past feature builder; retain only transformed numeric features."""
    featured = add_causal_temporal_features(
        events,
        timestamp_col="event_ts",
        user_col="user_id",
        item_col="item_id",
        outcome_col="outcome",
        prior_strength=PRIOR_STRENGTH,
    )
    gap = featured["user_item_gap_days_before"].to_numpy(dtype=np.float64)
    log_gap = np.full(len(gap), -1.0, dtype=np.float64)
    observed_gap = gap >= 0
    log_gap[observed_gap] = np.log1p(gap[observed_gap])
    featured["log_user_item_gap_before"] = log_gap.astype(np.float32)

    count_columns = (
        "user_item_events_before",
        "item_events_before",
        "user_events_before",
        "global_events_before",
        "user_item_reps_1d_before",
        "user_item_reps_7d_before",
        "user_item_reps_30d_before",
    )
    for column in count_columns:
        featured[f"log1p_{column}"] = np.log1p(
            featured[column].to_numpy(dtype=np.float64)
        ).astype(np.float32)

    return featured


def _probabilities(model, frame: pd.DataFrame) -> np.ndarray:
    values = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("non-finite IELTS model feature values")
    return model.predict_proba(values.astype(np.float32))[:, 1]


def _ece(y: np.ndarray, p: np.ndarray, bins: int = ECE_BINS) -> tuple[float, list[dict]]:
    bucket = np.minimum((p * bins).astype(np.int64), bins - 1)
    total = max(len(y), 1)
    value = 0.0
    detail = []
    for index in range(bins):
        mask = bucket == index
        count = int(mask.sum())
        if count:
            mean_p = float(p[mask].mean())
            observed = float(y[mask].mean())
            value += (count / total) * abs(observed - mean_p)
        else:
            mean_p = None
            observed = None
        detail.append({
            "bin": index,
            "n": count,
            "mean_probability": mean_p,
            "observed_rate": observed,
        })
    return float(value), detail


def evaluate_predictions(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    *,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
) -> dict:
    if len(frame) != len(probabilities):
        raise ValueError("prediction count does not match evaluation rows")
    if frame.empty:
        return {"status": "not_evaluated", "reason": "empty evaluation window"}

    y = frame["outcome"].to_numpy(dtype=np.int8)
    users = frame["user_id"].to_numpy()
    within = within_user_auc_metrics(y, probabilities, users)
    ece_value, calibration_bins = _ece(y, probabilities)
    result = {
        "status": "evaluated",
        "n_events": int(len(frame)),
        "n_learners": int(pd.Series(users).nunique()),
        "positive_rate": float(y.mean()),
        "auc": (
            float(roc_auc_score(y, probabilities))
            if len(np.unique(y)) == 2 else None
        ),
        "average_precision": (
            float(average_precision_score(y, probabilities))
            if len(np.unique(y)) == 2 else None
        ),
        "within_user_auc_pair_weighted": (
            float(within["pair_weighted"])
            if np.isfinite(within["pair_weighted"]) else None
        ),
        "within_user_auc_learner_macro": (
            float(within["learner_macro"])
            if np.isfinite(within["learner_macro"]) else None
        ),
        "within_user_n_learners": int(within["n_learners"]),
        "within_user_n_pairs": int(within["n_pairs"]),
        "brier": float(brier_score_loss(y, probabilities)),
        "log_loss": float(log_loss(
            y, np.clip(probabilities, 1e-7, 1 - 1e-7), labels=[0, 1]
        )),
        "ece_equal_width": ece_value,
        "calibration_bins": calibration_bins,
    }

    if pd.Series(users).nunique() >= 2:
        result["learner_cluster_inference"] = learner_cluster_bootstrap_metrics(
            y,
            probabilities,
            users,
            n_resamples=bootstrap_resamples,
            seed=seed,
            confidence_level=0.95,
            ece_bins=ECE_BINS,
        )
    else:
        result["learner_cluster_inference"] = {
            "status": "not_estimated",
            "reason": (
                "only one learner is represented; event-level resampling would "
                "misrepresent repeated observations as independent learners"
            ),
        }
    return result


def run_ielts_pilot(
    events: pd.DataFrame,
    *,
    validation_cutoff: float,
    test_cutoff: float,
    test_end_cutoff: float | None = None,
    source_sha256: str | None = None,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[dict, dict[str, np.ndarray]]:
    for name, cutoff in (
        ("validation_cutoff", validation_cutoff),
        ("test_cutoff", test_cutoff),
    ):
        if not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError(f"{name} must be a finite positive UTC timestamp")
    if test_end_cutoff is not None and (
        not np.isfinite(test_end_cutoff) or test_end_cutoff <= 0
    ):
        raise ValueError("test_end_cutoff must be a finite positive UTC timestamp")
    if validation_cutoff >= test_cutoff:
        raise ValueError("validation cutoff must be earlier than test cutoff")
    if test_end_cutoff is not None and test_end_cutoff <= test_cutoff:
        raise ValueError("test end cutoff must be later than test cutoff")

    featured = build_ielts_features(events)
    # Only repeat-item reviews are eligible prediction targets. First exposures
    # remain in the full history and can inform later review events.
    eligible = featured.loc[
        featured["user_item_events_before"].to_numpy(dtype=np.int64) > 0
    ].copy()
    eligible = eligible.sort_values("event_ts", kind="mergesort")

    train = eligible.loc[eligible["event_ts"] < validation_cutoff].copy()
    validation = eligible.loc[
        (eligible["event_ts"] >= validation_cutoff)
        & (eligible["event_ts"] < test_cutoff)
    ].copy()
    test_mask = eligible["event_ts"] >= test_cutoff
    if test_end_cutoff is not None:
        test_mask &= eligible["event_ts"] < test_end_cutoff
    test = eligible.loc[test_mask].copy()

    if len(train) < 20:
        raise ValueError(
            f"only {len(train)} eligible training reviews; at least 20 are required"
        )
    if train["outcome"].nunique() != 2:
        raise ValueError("training window must contain both objective outcome classes")
    if validation.empty:
        raise ValueError("validation window has no eligible repeat-item reviews")
    if test.empty:
        raise ValueError("final-test window has no eligible repeat-item reviews")

    x_train = train[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(x_train).all():
        raise ValueError("non-finite training features")
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0, random_state=SEED),
    )
    model.fit(x_train.astype(np.float32), train["outcome"].to_numpy(dtype=np.int8))

    validation_prevalence = float(train["outcome"].mean())
    validation_predictions = {
        "L0_train_prevalence": np.full(
            len(validation), np.clip(validation_prevalence, 1e-7, 1 - 1e-7)
        ),
        "L1_logistic_past_only": _probabilities(model, validation),
    }
    validation_results = {
        name: evaluate_predictions(
            validation, prediction,
            bootstrap_resamples=bootstrap_resamples,
            seed=SEED + index,
        )
        for index, (name, prediction) in enumerate(validation_predictions.items())
    }

    train_validation = pd.concat([train, validation], axis=0).sort_values(
        "event_ts", kind="mergesort"
    )
    test_prevalence = float(train_validation["outcome"].mean())
    final_model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0, random_state=SEED),
    )
    x_refit = train_validation[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(x_refit).all():
        raise ValueError("non-finite refit features")
    final_model.fit(
        x_refit.astype(np.float32),
        train_validation["outcome"].to_numpy(dtype=np.int8),
    )
    final_test_predictions = {
        "L0_train_plus_validation_prevalence": np.full(
            len(test), np.clip(test_prevalence, 1e-7, 1 - 1e-7)
        ),
        "L1_logistic_past_only": _probabilities(final_model, test),
    }
    final_test_results = {
        name: evaluate_predictions(
            test, prediction,
            bootstrap_resamples=bootstrap_resamples,
            seed=SEED + 100 + index,
        )
        for index, (name, prediction) in enumerate(final_test_predictions.items())
    }

    try:
        paired = paired_learner_cluster_bootstrap_differences(
            test["outcome"].to_numpy(dtype=np.int8),
            final_test_predictions["L0_train_plus_validation_prevalence"],
            final_test_predictions["L1_logistic_past_only"],
            test["user_id"].to_numpy(),
            reference_row_ids=test.index.to_numpy(copy=True),
            candidate_row_ids=test.index.to_numpy(copy=True),
            n_resamples=bootstrap_resamples,
            seed=SEED + 501,
            confidence_level=0.95,
            ece_bins=ECE_BINS,
        )
    except ValueError as exc:
        paired = {"status": "not_estimated", "reason": str(exc)}

    cutoffs = {
        "validation_cutoff_utc": pd.to_datetime(
            validation_cutoff, unit="s", utc=True
        ).isoformat(),
        "test_cutoff_utc": pd.to_datetime(
            test_cutoff, unit="s", utc=True
        ).isoformat(),
        "test_end_cutoff_exclusive_utc": (
            pd.to_datetime(test_end_cutoff, unit="s", utc=True).isoformat()
            if test_end_cutoff is not None else None
        ),
    }
    artifact = {
        "schema_version": 1,
        "status": "exploratory_ielts_pilot",
        "protocol": "calendar-time prequential; strictly past-only features; repeat-item targets only",
        "target_definition": "objective correct/incorrect answer outcome, not FSRS self-rating",
        "cutoffs": cutoffs,
        "sample": {
            "raw_event_rows": int(len(events)),
            "eligible_repeat_item_rows": int(len(eligible)),
            "learner_count": int(events["user_id"].nunique()),
            "train": {
                "events": int(len(train)),
                "learners": int(train["user_id"].nunique()),
                "positive_rate": float(train["outcome"].mean()),
            },
            "validation": {
                "events": int(len(validation)),
                "learners": int(validation["user_id"].nunique()),
                "positive_rate": float(validation["outcome"].mean()),
            },
            "final_test": {
                "events": int(len(test)),
                "learners": int(test["user_id"].nunique()),
                "positive_rate": float(test["outcome"].mean()),
            },
        },
        "data_sha256": source_sha256,
        "reproducibility": {
            "seed": SEED,
            "bootstrap_resamples": int(bootstrap_resamples),
            "ece_bins": ECE_BINS,
            "prior_strength": PRIOR_STRENGTH,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "code_sha256": sha256_file(Path(__file__)),
        },
        "models": {
            "L0": "training-window prevalence baseline; refit to train+validation for final test",
            "L1": {
                "type": "StandardScaler + LogisticRegression",
                "C": 1.0,
                "max_iter": 1000,
                "features": FEATURE_COLUMNS,
            },
        },
        "validation": validation_results,
        "final_test": final_test_results,
        "paired_final_test_L1_minus_L0": paired,
        "inference": {
            "unit": "learner_id",
            "method": "percentile learner-cluster bootstrap",
            "resamples": int(bootstrap_resamples),
            "confidence_level": 0.95,
            "ece_bins": ECE_BINS,
            "global_auc_ci": "exact_tie_aware_weighted_auc_percentile_cluster_bootstrap",
            "single_learner_rule": (
                "If fewer than two learners are present, learner-cluster intervals "
                "are not estimated; do not substitute row bootstrap."
            ),
        },
        "interpretation_limits": [
            "This is a small-sample exploratory predictive pilot, not confirmatory evidence.",
            "Duolingo and IELTS review logs are different domains and must be reported separately.",
            "Predictive performance does not establish that a personalized schedule improves delayed retention.",
            "A single learner can provide an individual temporal case study, not cross-learner generalization.",
            "The test window is evaluated once; do not tune cutoffs or hyperparameters against final-test outcomes.",
        ],
    }
    auxiliary = {
        "validation_predictions": validation_predictions,
        "final_test_predictions": final_test_predictions,
        "train_rows": train.index.to_numpy(copy=True),
        "validation_rows": validation.index.to_numpy(copy=True),
        "final_test_rows": test.index.to_numpy(copy=True),
    }
    return artifact, auxiliary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--validation-cutoff", required=True, type=parse_utc_timestamp)
    parser.add_argument("--test-cutoff", required=True, type=parse_utc_timestamp)
    parser.add_argument("--test-end-cutoff", type=parse_utc_timestamp, default=None)
    parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.bootstrap_resamples < 100:
        parser.error("--bootstrap-resamples must be at least 100 for a reported pilot interval")

    try:
        events, source_hash = load_ielts_log(args.csv_path)
        artifact, _ = run_ielts_pilot(
            events,
            validation_cutoff=args.validation_cutoff,
            test_cutoff=args.test_cutoff,
            test_end_cutoff=args.test_end_cutoff,
            source_sha256=source_hash,
            bootstrap_resamples=args.bootstrap_resamples,
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    test = artifact["final_test"]["L1_logistic_past_only"]
    print(
        f"[saved] {args.output} | N_test={test['n_events']} "
        f"learners={test['n_learners']} AUC={test['auc']} "
        f"Brier={test['brier']:.4f} ECE={test['ece_equal_width']:.4f}"
    )
    inference = test["learner_cluster_inference"]
    if inference.get("status") == "not_estimated":
        print(f"[note] learner-cluster CI not estimated: {inference['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
