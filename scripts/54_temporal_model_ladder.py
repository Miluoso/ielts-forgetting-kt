"""54 Calendar-time prequential model ladder.

This is intentionally separate from scripts/39_model_ladder.py: the latter
measures generalization to held-out learners, while this script measures
future-event prediction under a chronological, online-history protocol.

Cutoffs are mandatory CLI inputs and must be frozen before inspecting model
results. No automatic quantile/cutoff selection is performed.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import prepare_calendar_time_evaluation
from metrics import (
    learner_cluster_bootstrap_metrics,
    paired_learner_cluster_bootstrap_differences,
    within_user_auc_metrics,
)
from research_protocol import (
    file_manifest,
    git_revision,
    stable_id_manifest,
    verify_download_manifest,
    verify_preprocessed_source,
)

EVENTS = ROOT / "data" / "interim" / "events_duolingo.parquet"
RAW = ROOT / "data" / "raw" / "learning_traces.13m.csv"
DOWNLOAD_MANIFEST = ROOT / "data" / "raw" / "duolingo_download_manifest.json"
SUMMARY = ROOT / "data" / "processed" / "summary_duolingo.json"
OUT = ROOT / "results" / "temporal_model_ladder.json"

SEED = 42
BOOTSTRAP_RESAMPLES = 1000
COLD_START_BOOTSTRAP_RESAMPLES = 500
PRIOR_STRENGTH = 20.0


def parse_utc_timestamp(value: str) -> float:
    """Accept Unix seconds or an ISO-8601 timestamp with an explicit timezone."""
    try:
        numeric = float(value)
    except ValueError:
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError) as exc:
            raise argparse.ArgumentTypeError("cutoff must be Unix seconds or ISO-8601") from exc
        if pd.isna(timestamp) or timestamp.tzinfo is None:
            raise argparse.ArgumentTypeError(
                "ISO cutoff must be valid and include an explicit timezone, preferably Z"
            )
        numeric = timestamp.tz_convert("UTC").timestamp()
    if not np.isfinite(numeric) or numeric <= 0:
        raise argparse.ArgumentTypeError("cutoff must be a positive UTC Unix timestamp")
    return float(numeric)


def add_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create fixed, label-free transforms of already causal history features."""
    out = frame.copy()
    gap = out["user_item_gap_days_before"].to_numpy(dtype=np.float64)
    out["log_user_item_gap_before"] = np.where(
        gap >= 0, np.log1p(gap), -1.0
    ).astype(np.float32)
    for column in (
        "user_item_events_before",
        "item_events_before",
        "user_events_before",
        "global_events_before",
        "user_item_reps_1d_before",
        "user_item_reps_7d_before",
        "user_item_reps_30d_before",
    ):
        out[f"log1p_{column}"] = np.log1p(
            out[column].to_numpy(dtype=np.float64)
        ).astype(np.float32)
    return out


FEATURE_SETS = {
    "L1_logistic_interval_item_history": [
        "log_user_item_gap_before",
        "log1p_user_item_events_before",
        "user_item_success_rate_before",
    ],
    "L2_item_and_learner_history": [
        "log_user_item_gap_before",
        "log1p_user_item_events_before",
        "user_item_success_rate_before",
        "log1p_item_events_before",
        "item_success_rate_before",
        "log1p_user_events_before",
        "user_success_rate_before",
        "log1p_global_events_before",
        "global_success_rate_before",
    ],
    "L3_temporal_windows": [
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
    ],
}


def matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    values = frame[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite model features found in {columns}")
    return values.astype(np.float32)


def new_model(name: str):
    if name.startswith("L1_"):
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, C=1.0, random_state=SEED),
        )
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.08,
        max_depth=6,
        random_state=SEED,
    )


def evaluate_predictions(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    *,
    n_resamples: int | None = None,
    seed: int = SEED,
) -> dict:
    if n_resamples is None:
        n_resamples = BOOTSTRAP_RESAMPLES
    if len(frame) != len(probabilities):
        raise ValueError("prediction length does not match evaluation rows")
    if len(frame) == 0:
        return {"status": "not_evaluated", "reason": "empty evaluation cohort"}

    y = frame["outcome"].to_numpy(dtype=np.int8)
    users = frame["user_id"].to_numpy()
    within = within_user_auc_metrics(y, probabilities, users)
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
        "brier": float(brier_score_loss(y, probabilities)),
        "log_loss": float(log_loss(y, np.clip(probabilities, 1e-7, 1 - 1e-7), labels=[0, 1])),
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
    }
    if result["n_learners"] >= 2:
        result["learner_cluster_inference"] = learner_cluster_bootstrap_metrics(
            y,
            probabilities,
            users,
            n_resamples=n_resamples,
            seed=seed,
            confidence_level=0.95,
            ece_bins=10,
        )
    else:
        result["learner_cluster_inference"] = {
            "status": "not_estimated",
            "reason": "fewer than two learners in this cohort",
        }
    return result


def predict_constant(frame: pd.DataFrame, probability: float) -> np.ndarray:
    return np.full(len(frame), np.clip(probability, 1e-7, 1 - 1e-7), dtype=np.float64)


def evaluate_cohorts(frame: pd.DataFrame, probabilities: np.ndarray) -> dict:
    return {
        "all": evaluate_predictions(frame, probabilities),
        "known_learners": evaluate_predictions(
            frame.loc[frame["cohort_known"].to_numpy()],
            probabilities[frame["cohort_known"].to_numpy()],
        ),
        "unseen_learners": evaluate_predictions(
            frame.loc[~frame["cohort_known"].to_numpy()],
            probabilities[~frame["cohort_known"].to_numpy()],
        ),
    }





FROZEN_V1_SAMPLE_GATES = {
    "min_train_events": 1000,
    "min_validation_events": 1000,
    "min_test_events": 1000,
    "min_learners_per_window": 100,
}


def validate_sample_thresholds(
    *,
    min_train_events: int = 1000,
    min_validation_events: int = 1000,
    min_test_events: int = 1000,
    min_learners_per_window: int = 100,
) -> None:
    """Do not allow CLI overrides to weaken the frozen calendar-time v1 gates."""
    supplied = {
        "min_train_events": min_train_events,
        "min_validation_events": min_validation_events,
        "min_test_events": min_test_events,
        "min_learners_per_window": min_learners_per_window,
    }
    for name, minimum in FROZEN_V1_SAMPLE_GATES.items():
        value = supplied[name]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
        if value < minimum:
            raise ValueError(
                f"{name} cannot be below the frozen v1 threshold {minimum}; "
                "raise the threshold or create a new versioned protocol before fitting"
            )



COLD_START_BIN_ORDER = ("1-10", "11-25", "26-50", "51-100", "101+")


def cold_start_bin_labels(user_events_before) -> np.ndarray:
    """Map strictly prior learner-event counts to 1-based interaction bins.

    user_events_before excludes the current row, so current interaction number
    is count + 1. Bins are inclusive: 1-10, 11-25, 26-50, 51-100, 101+.
    """
    values = np.asarray(user_events_before, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("user_events_before must be a finite one-dimensional array")
    if (values < 0).any() or not np.equal(values, np.floor(values)).all():
        raise ValueError("user_events_before must contain non-negative integers")
    interaction_number = values.astype(np.int64) + 1
    conditions = (
        interaction_number <= 10,
        (interaction_number >= 11) & (interaction_number <= 25),
        (interaction_number >= 26) & (interaction_number <= 50),
        (interaction_number >= 51) & (interaction_number <= 100),
    )
    return np.select(
        conditions,
        COLD_START_BIN_ORDER[:4],
        default=COLD_START_BIN_ORDER[4],
    )


def evaluate_cold_start_history_bins(
    frame: pd.DataFrame,
    predictions: dict[str, np.ndarray],
) -> dict:
    """Evaluate prequential prediction quality by prior interaction count.

    Each event is assigned using only the learner's strictly prior observed
    events. The model-vs-L0 contrast is paired on identical rows; it is not a
    fixed-schedule-vs-model-ranking causal experiment.
    """
    required = {"user_id", "user_events_before", "outcome", "cohort_known"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        return {
            "status": "not_available",
            "reason": f"evaluation frame is missing columns: {missing}",
        }
    for name, values in predictions.items():
        if len(values) != len(frame):
            raise ValueError(f"{name} prediction length does not match cold-start frame")
    baseline_name = "L0_train_plus_validation_prevalence"
    if baseline_name not in predictions:
        raise ValueError(f"missing cold-start reference prediction: {baseline_name}")

    labels = cold_start_bin_labels(frame["user_events_before"].to_numpy())
    per_bin = {}
    for bin_index, bin_name in enumerate(COLD_START_BIN_ORDER):
        mask = labels == bin_name
        subset = frame.loc[mask]
        entry = {
            "status": "evaluated" if len(subset) else "not_evaluated",
            "interaction_range_inclusive": bin_name,
            "n_events": int(len(subset)),
            "n_learners": int(subset["user_id"].nunique()),
            "n_known_learners": int(
                subset.loc[subset["cohort_known"], "user_id"].nunique()
            ),
            "n_unseen_learners": int(
                subset.loc[~subset["cohort_known"], "user_id"].nunique()
            ),
            "positive_rate": float(subset["outcome"].mean()) if len(subset) else None,
            "models": {},
            "model_minus_train_prevalence": {},
        }
        if not len(subset):
            entry["reason"] = "no eligible final-test events in this interaction bin"
            per_bin[bin_name] = entry
            continue

        for model_index, (model_name, probabilities) in enumerate(predictions.items()):
            entry["models"][model_name] = evaluate_predictions(
                subset,
                np.asarray(probabilities)[mask],
                n_resamples=COLD_START_BOOTSTRAP_RESAMPLES,
                seed=SEED + 1000 * (bin_index + 1) + model_index,
            )

        y = subset["outcome"].to_numpy(dtype=np.int8)
        users = subset["user_id"].to_numpy()
        row_ids = subset.index.to_numpy(copy=True)
        reference = np.asarray(predictions[baseline_name])[mask]
        for model_name, probabilities in predictions.items():
            if model_name == baseline_name:
                continue
            try:
                entry["model_minus_train_prevalence"][model_name] = (
                    paired_learner_cluster_bootstrap_differences(
                        y,
                        reference,
                        np.asarray(probabilities)[mask],
                        users,
                        reference_row_ids=row_ids,
                        candidate_row_ids=row_ids.copy(),
                        n_resamples=COLD_START_BOOTSTRAP_RESAMPLES,
                        seed=SEED + 5000 + 100 * bin_index,
                        confidence_level=0.95,
                        ece_bins=10,
                    )
                )
            except ValueError as exc:
                entry["model_minus_train_prevalence"][model_name] = {
                    "status": "not_estimated",
                    "reason": str(exc),
                }
        per_bin[bin_name] = entry

    return {
        "status": "evaluated",
        "definition": (
            "current event number = user_events_before + 1; prior count uses "
            "strictly earlier observed events only"
        ),
        "reference": baseline_name,
        "bootstrap": {
            "unit": "user_id",
            "method": "paired_percentile_cluster_bootstrap",
            "resamples": COLD_START_BOOTSTRAP_RESAMPLES,
            "confidence_level": 0.95,
            "ece_bins": 10,
        },
        "causal_limit": (
            "This is an observational prequential prediction diagnostic. It does "
            "not estimate the causal effect of fixed-interval scheduling versus "
            "model-ranked scheduling."
        ),
        "bins": per_bin,
    }


def run_ladder(partitions: dict) -> tuple[dict, dict]:
    """Validate on the middle window, refit through validation, test once."""
    train = add_model_features(partitions["train"])
    validation = add_model_features(partitions["validation"])
    test = add_model_features(partitions["test"])
    validation_known_ids = set(partitions["validation_known_users"]["user_id"])
    test_known_ids = set(partitions["test_known_users"]["user_id"])
    validation["cohort_known"] = validation["user_id"].isin(validation_known_ids)
    test["cohort_known"] = test["user_id"].isin(test_known_ids)

    if train["outcome"].nunique() != 2:
        raise ValueError("training window must contain both outcome classes")
    if validation.empty or test.empty:
        raise ValueError("validation and final test windows must both be non-empty")

    validation_results: dict = {}
    test_results: dict = {}
    validation_predictions: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}

    # L0 uses only labels available at the corresponding model-fit cutoff.
    train_rate = float(train["outcome"].mean())
    validation_predictions["L0_train_prevalence"] = predict_constant(
        validation, train_rate
    )
    validation_results["L0_train_prevalence"] = evaluate_cohorts(
        validation, validation_predictions["L0_train_prevalence"]
    )

    train_validation = pd.concat([train, validation], axis=0)
    refit_rate = float(train_validation["outcome"].mean())
    test_predictions["L0_train_plus_validation_prevalence"] = predict_constant(
        test, refit_rate
    )
    test_results["L0_train_plus_validation_prevalence"] = evaluate_cohorts(
        test, test_predictions["L0_train_plus_validation_prevalence"]
    )

    for model_name, columns in FEATURE_SETS.items():
        x_train = matrix(train, columns)
        y_train = train["outcome"].to_numpy(dtype=np.int8)
        x_validation = matrix(validation, columns)
        model = new_model(model_name)
        model.fit(x_train, y_train)
        p_validation = model.predict_proba(x_validation)[:, 1]
        validation_predictions[model_name] = p_validation
        validation_results[model_name] = {
            **evaluate_cohorts(validation, p_validation),
            "features": columns,
        }

        # Validation outcomes are now in the past at the final test cutoff.
        # Refit the prespecified model on all labels observed before test.
        refit = new_model(model_name)
        refit.fit(
            matrix(train_validation, columns),
            train_validation["outcome"].to_numpy(dtype=np.int8),
        )
        p_test = refit.predict_proba(matrix(test, columns))[:, 1]
        test_predictions[model_name] = p_test
        test_results[model_name] = {
            **evaluate_cohorts(test, p_test),
            "features": columns,
        }

    # Paired comparisons are calculated only on identical final-test events.
    comparisons = {}
    contrasts = (
        ("L2_vs_L1", "L1_logistic_interval_item_history", "L2_item_and_learner_history"),
        ("L3_vs_L2", "L2_item_and_learner_history", "L3_temporal_windows"),
        ("L3_vs_L1", "L1_logistic_interval_item_history", "L3_temporal_windows"),
    )
    row_ids = test.index.to_numpy()
    y_test = test["outcome"].to_numpy(dtype=np.int8)
    test_users = test["user_id"].to_numpy()
    for label, reference_name, candidate_name in contrasts:
        comparisons[label] = paired_learner_cluster_bootstrap_differences(
            y_test,
            test_predictions[reference_name],
            test_predictions[candidate_name],
            test_users,
            reference_row_ids=row_ids,
            candidate_row_ids=row_ids.copy(),
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=SEED + 101,
            confidence_level=0.95,
            ece_bins=10,
        )

    cold_start_history = evaluate_cold_start_history_bins(test, test_predictions)

    return (
        {
            "validation": validation_results,
            "final_test": test_results,
            "cold_start_history": cold_start_history,
        },
        {
            "validation_predictions": validation_predictions,
            "final_test_predictions": test_predictions,
            "paired_model_comparisons": comparisons,
            "cold_start_history": cold_start_history,
            "train_positive_rate": train_rate,
            "train_plus_validation_positive_rate": refit_rate,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation-cutoff", required=True, type=parse_utc_timestamp,
        help="UTC Unix seconds or timezone-aware ISO-8601 timestamp",
    )
    parser.add_argument(
        "--test-cutoff", required=True, type=parse_utc_timestamp,
        help="UTC Unix seconds or timezone-aware ISO-8601 timestamp",
    )
    parser.add_argument(
        "--test-end-cutoff", type=parse_utc_timestamp, default=None,
        help="optional exclusive UTC end of this final-test window (for rolling evaluation)",
    )
    parser.add_argument("--min-train-events", type=int, default=1000)
    parser.add_argument("--min-validation-events", type=int, default=1000)
    parser.add_argument("--min-test-events", type=int, default=1000)
    parser.add_argument("--min-learners-per-window", type=int, default=100)
    args = parser.parse_args()

    if args.validation_cutoff >= args.test_cutoff:
        parser.error("--validation-cutoff must be earlier than --test-cutoff")
    if args.test_end_cutoff is not None and args.test_end_cutoff <= args.test_cutoff:
        parser.error("--test-end-cutoff must be later than --test-cutoff")
    try:
        validate_sample_thresholds(
            min_train_events=args.min_train_events,
            min_validation_events=args.min_validation_events,
            min_test_events=args.min_test_events,
            min_learners_per_window=args.min_learners_per_window,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if not EVENTS.is_file():
        raise SystemExit(
            "Missing data/interim/events_duolingo.parquet. Run scripts/00_download.py "
            "and scripts/01_preprocess.py first; do not use the learner-disjoint "
            "train/test parquet files for calendar-time evaluation."
        )

    verified_source = verify_download_manifest(RAW, DOWNLOAD_MANIFEST, ROOT)
    source_provenance = verify_preprocessed_source(SUMMARY, verified_source)
    raw = pd.read_parquet(
        EVENTS,
        columns=["user_id", "item_id", "event_ts", "elapsed_days", "outcome"],
    )
    if raw.empty:
        raise SystemExit("The interim event table is empty")

    partitions = prepare_calendar_time_evaluation(
        raw,
        args.validation_cutoff,
        args.test_cutoff,
        test_end_cutoff_unix_seconds=args.test_end_cutoff,
        prior_strength=PRIOR_STRENGTH,
        require_prior_user_item_event=True,
    )
    manifest = partitions["manifest"]
    for name, minimum in (
        ("train", args.min_train_events),
        ("validation", args.min_validation_events),
        ("test", args.min_test_events),
    ):
        summary = manifest["partitions"][name]
        if summary["event_rows"] < minimum:
            raise SystemExit(
                f"{name} has {summary['event_rows']} modelable events; "
                f"minimum is {minimum}. Choose cutoffs before interpreting scores."
            )
        if summary["learner_count"] < args.min_learners_per_window:
            raise SystemExit(
                f"{name} has {summary['learner_count']} learners; "
                f"minimum is {args.min_learners_per_window}."
            )
        if summary["positive_events"] == 0 or summary["negative_events"] == 0:
            raise SystemExit(f"{name} must contain both outcome classes")

    print("[1/3] Fitting L0-L3 temporal model ladder...")
    results, diagnostics = run_ladder(partitions)
    print("[2/3] Validation, final-test, and cold-start diagnostics complete.")
    print("[3/3] Writing temporal protocol artifact...")

    artifact = {
        "schema_version": 1,
        "protocol": manifest["protocol"],
        "evaluation_design": (
            "calendar-time prequential; train before validation cutoff; "
            "validation in [validation cutoff, test cutoff); final test at/after test cutoff"
            + (" and before the exclusive test-end cutoff" if args.test_end_cutoff is not None else "")
        ),
        "cutoffs_are_user_prespecified": True,
        "model_hyperparameters_prespecified": True,
        "target_definition": (
            "Duolingo learner-lexeme session; perfect session outcome=1; "
            "evaluation targets require a strictly earlier same-learner/item timestamp "
            "and non-negative elapsed_days"
        ),
        "validation_and_test_update_history": (
            "Earlier observed outcomes in validation and final-test periods may update "
            "features for later events only; same-timestamp events are excluded as a group."
        ),
        "cohort_definition": {
            "validation_known": "learner has at least one event before validation cutoff",
            "validation_unseen": "learner has no event before validation cutoff",
            "test_known": "learner has at least one event before final test cutoff, including validation",
            "test_unseen": "learner has no event before final test cutoff",
        },
        "data_manifest": {
            "interim_events": file_manifest(EVENTS, ROOT),
            "raw": file_manifest(RAW, ROOT),
            "download_manifest": file_manifest(DOWNLOAD_MANIFEST, ROOT),
            "processed_summary": file_manifest(SUMMARY, ROOT),
        },
        "source_provenance": source_provenance,
        "partition_manifest": manifest,
        "sample_thresholds": {
            "minimum_train_events": int(args.min_train_events),
            "minimum_validation_events": int(args.min_validation_events),
            "minimum_test_events": int(args.min_test_events),
            "minimum_learners_per_window": int(args.min_learners_per_window),
            "observed_train_events": manifest["partitions"]["train"]["event_rows"],
            "observed_validation_events": manifest["partitions"]["validation"]["event_rows"],
            "observed_test_events": manifest["partitions"]["test"]["event_rows"],
        },
        "validation": results["validation"],
        "final_test": results["final_test"],
        "cold_start_history": results["cold_start_history"],
        "paired_model_comparisons": diagnostics["paired_model_comparisons"],
        "reproducibility": {
            "git_revision": git_revision(ROOT),
            "run_command": [sys.executable, *sys.argv],
            "seed": SEED,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "cold_start_bootstrap_resamples": COLD_START_BOOTSTRAP_RESAMPLES,
            "cold_start_bins": list(COLD_START_BIN_ORDER),
            "prior_strength": PRIOR_STRENGTH,
            "feature_sets": FEATURE_SETS,
            "models": {
                "L1": {"type": "StandardScaler + LogisticRegression", "max_iter": 1000, "C": 1.0},
                "L2_L3": {
                    "type": "HistGradientBoostingClassifier",
                    "max_iter": 300,
                    "learning_rate": 0.08,
                    "max_depth": 6,
                    "random_state": SEED,
                },
            },
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
            },
            "code_manifest": {
                "training_script": file_manifest(Path(__file__), ROOT),
                "features_module": file_manifest(ROOT / "src" / "features.py", ROOT),
                "metrics_module": file_manifest(ROOT / "src" / "metrics.py", ROOT),
                "protocol_module": file_manifest(ROOT / "src" / "research_protocol.py", ROOT),
            },
        },
        "interpretation_limitations": [
            "This is prequential online evaluation, not a frozen batch test with all future labels hidden.",
            "The Duolingo target is session-level perfect correctness, not IELTS delayed retention.",
            "A calendar-time split does not establish causal effects of a learning intervention.",
            "Cutoffs and sample thresholds must be documented before inspecting model scores.",
            "The final test is evaluated once; do not tune models or cutoffs against it.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {OUT.relative_to(ROOT)}")
    for model_name, metrics in results["final_test"].items():
        overall = metrics["all"]
        print(
            f"{model_name}: n={overall.get('n_events', 0):,} "
            f"AUC={overall.get('auc')} "
            f"within-user macro={overall.get('within_user_auc_learner_macro')}"
        )
    for bin_name, detail in results["cold_start_history"]["bins"].items():
        print(
            f"cold-start {bin_name}: n={detail['n_events']:,} "
            f"learners={detail['n_learners']:,} "
            f"positive_rate={detail['positive_rate']}"
        )


if __name__ == "__main__":
    main()
