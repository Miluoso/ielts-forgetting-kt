"""55 Multi-window calendar-time rolling stability evaluation.

Final-test windows are contiguous and non-overlapping. Each later window's
validation period is the preceding window's final-test period, so observed
labels may legitimately enter the history available at the next origin.
All cutoffs are supplied explicitly before scores are inspected.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_54 = ROOT / "scripts" / "54_temporal_model_ladder.py"
SPEC = importlib.util.spec_from_file_location("temporal_model_ladder", SCRIPT_54)
temporal = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(temporal)

from features import prepare_calendar_time_evaluation

OUT = ROOT / "results" / "temporal_rolling_stability.json"


def parse_window_spec(value: str) -> dict:
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 3 or any(not part for part in parts):
        raise argparse.ArgumentTypeError(
            "window must be VALIDATION_CUTOFF,TEST_CUTOFF,TEST_END_CUTOFF"
        )
    try:
        validation, test, end = [
            temporal.parse_utc_timestamp(part) for part in parts
        ]
    except argparse.ArgumentTypeError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return {"validation": validation, "test": test, "end": end}


def validate_windows(windows: list[dict]) -> None:
    if len(windows) < 2:
        raise ValueError("at least two rolling windows are required")
    for index, window in enumerate(windows):
        if not window["validation"] < window["test"] < window["end"]:
            raise ValueError("each window must satisfy validation < test < end")
        if index:
            previous = windows[index - 1]
            if not np.isclose(window["validation"], previous["test"], rtol=0, atol=1e-6):
                raise ValueError(
                    "rolling windows must be contiguous: next validation cutoff "
                    "must equal previous test cutoff"
                )
            if not np.isclose(window["test"], previous["end"], rtol=0, atol=1e-6):
                raise ValueError(
                    "rolling final-test windows must be contiguous and non-overlapping"
                )


def summarize_window_stability(window_results: list[dict]) -> dict:
    if not window_results:
        raise ValueError("window results must not be empty")
    model_names = list(window_results[0]["final_test"])
    summary = {}
    for model_name in model_names:
        auc_values = []
        brier_values = []
        for window in window_results:
            metrics = window["final_test"][model_name]["all"]
            auc = metrics.get("auc")
            brier = metrics.get("brier")
            if auc is not None and np.isfinite(float(auc)):
                auc_values.append(float(auc))
            if brier is not None and np.isfinite(float(brier)):
                brier_values.append(float(brier))
        if auc_values:
            values = np.asarray(auc_values, dtype=np.float64)
            summary[model_name] = {
                "n_windows_with_auc": int(len(values)),
                "auc_mean": float(values.mean()),
                "auc_sd_population": float(values.std(ddof=0)),
                "auc_min": float(values.min()),
                "auc_max": float(values.max()),
                "auc_range": float(values.max() - values.min()),
                "brier_mean": float(np.mean(brier_values)) if brier_values else None,
            }
        else:
            summary[model_name] = {
                "n_windows_with_auc": 0,
                "status": "auc_not_estimable_in_any_window",
            }
    return summary


def check_window_sample_sizes(manifest: dict, args: argparse.Namespace) -> None:
    for name, minimum in (
        ("train", args.min_train_events),
        ("validation", args.min_validation_events),
        ("test", args.min_test_events),
    ):
        summary = manifest["partitions"][name]
        if summary["event_rows"] < minimum:
            raise SystemExit(
                f"{name} has {summary['event_rows']} modelable events; "
                f"minimum is {minimum}. Freeze wider windows before interpreting scores."
            )
        if summary["learner_count"] < args.min_learners_per_window:
            raise SystemExit(
                f"{name} has {summary['learner_count']} learners; "
                f"minimum is {args.min_learners_per_window}."
            )
        if summary["positive_events"] == 0 or summary["negative_events"] == 0:
            raise SystemExit(f"{name} must contain both outcome classes")


def aggregate_final_tests(window_runs: list[dict]) -> tuple[dict, dict]:
    frames = []
    prediction_parts: dict[str, list[np.ndarray]] = {}
    for run in window_runs:
        test = run["test"].copy()
        frames.append(test)
        for name, probabilities in run["predictions"].items():
            prediction_parts.setdefault(name, []).append(np.asarray(probabilities, dtype=np.float64))

    pooled = pd.concat(frames, axis=0)
    pooled_predictions = {
        name: np.concatenate(parts) for name, parts in prediction_parts.items()
    }
    pooled_metrics = {
        name: temporal.evaluate_cohorts(pooled, probabilities)
        for name, probabilities in pooled_predictions.items()
    }

    contrasts = (
        ("L2_vs_L1", "L1_logistic_interval_item_history", "L2_item_and_learner_history"),
        ("L3_vs_L2", "L2_item_and_learner_history", "L3_temporal_windows"),
        ("L3_vs_L1", "L1_logistic_interval_item_history", "L3_temporal_windows"),
    )
    comparisons = {}
    row_ids = np.arange(len(pooled), dtype=np.int64)
    y = pooled["outcome"].to_numpy(dtype=np.int8)
    users = pooled["user_id"].to_numpy()
    for label, reference_name, candidate_name in contrasts:
        comparisons[label] = temporal.paired_learner_cluster_bootstrap_differences(
            y,
            pooled_predictions[reference_name],
            pooled_predictions[candidate_name],
            users,
            reference_row_ids=row_ids,
            candidate_row_ids=row_ids.copy(),
            n_resamples=temporal.BOOTSTRAP_RESAMPLES,
            seed=temporal.SEED + 211,
            confidence_level=0.95,
            ece_bins=10,
        )
    return (
        {
            "n_events": int(len(pooled)),
            "n_learners": int(pooled["user_id"].nunique()),
            "metrics": pooled_metrics,
        },
        comparisons,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--window", action="append", type=parse_window_spec, required=True,
        metavar="VALIDATION,TEST,END",
        help="repeat in chronological order; use explicit UTC timestamps, e.g. "
             "2024-01-01T00:00:00Z,2024-04-01T00:00:00Z,2024-07-01T00:00:00Z",
    )
    parser.add_argument("--min-train-events", type=int, default=1000)
    parser.add_argument("--min-validation-events", type=int, default=1000)
    parser.add_argument("--min-test-events", type=int, default=1000)
    parser.add_argument("--min-learners-per-window", type=int, default=100)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    args = parser.parse_args()

    try:
        validate_windows(args.window)
    except ValueError as exc:
        parser.error(str(exc))
    for name in (
        "min_train_events", "min_validation_events", "min_test_events",
        "min_learners_per_window",
    ):
        if getattr(args, name) < 2:
            parser.error(f"--{name.replace('_', '-')} must be at least 2")
    if args.bootstrap_resamples < 20:
        parser.error("--bootstrap-resamples must be at least 20")

    if not temporal.EVENTS.is_file():
        raise SystemExit(
            "Missing data/interim/events_duolingo.parquet. Run scripts/00_download.py "
            "and scripts/01_preprocess.py after reviewing and accepting the dataset Terms."
        )
    verified_source = temporal.verify_download_manifest(
        temporal.RAW, temporal.DOWNLOAD_MANIFEST, ROOT
    )
    source_provenance = temporal.verify_preprocessed_source(
        temporal.SUMMARY, verified_source
    )
    raw = pd.read_parquet(
        temporal.EVENTS,
        columns=["user_id", "item_id", "event_ts", "elapsed_days", "outcome"],
    )
    if raw.empty:
        raise SystemExit("The interim event table is empty")

    temporal.BOOTSTRAP_RESAMPLES = int(args.bootstrap_resamples)
    window_runs = []
    window_artifacts = []
    for index, window in enumerate(args.window, start=1):
        print(f"[{index}/{len(args.window)}] Preparing rolling window...")
        partitions = prepare_calendar_time_evaluation(
            raw,
            window["validation"],
            window["test"],
            test_end_cutoff_unix_seconds=window["end"],
            prior_strength=temporal.PRIOR_STRENGTH,
            require_prior_user_item_event=True,
        )
        manifest = partitions["manifest"]
        check_window_sample_sizes(manifest, args)
        if manifest["partitions"]["train"]["positive_events"] == 0 or (
            manifest["partitions"]["train"]["negative_events"] == 0
        ):
            raise SystemExit(f"window {index} training period must contain both outcome classes")
        print(f"[{index}/{len(args.window)}] Fitting L0-L3...")
        results, diagnostics = temporal.run_ladder(partitions)
        test_frame = partitions["test"][["user_id", "outcome"]].copy()
        known_users = set(partitions["test_known_users"]["user_id"])
        test_frame["cohort_known"] = test_frame["user_id"].isin(known_users).to_numpy()
        # Retain only compact test identifiers and prediction arrays across
        # windows; the full multi-million-row feature frames are released.
        window_runs.append({
            "test": test_frame,
            "predictions": diagnostics["final_test_predictions"],
        })
        window_artifacts.append({
            "window_index": index,
            "validation_cutoff_utc": manifest["validation_cutoff_utc"],
            "test_cutoff_utc": manifest["test_cutoff_utc"],
            "test_end_cutoff_utc": manifest["test_end_cutoff_utc"],
            "partition_manifest": manifest,
            "validation": results["validation"],
            "final_test": results["final_test"],
            "paired_model_comparisons": diagnostics["paired_model_comparisons"],
        })
        del partitions, manifest, results, diagnostics

    pooled, pooled_comparisons = aggregate_final_tests(window_runs)
    artifact = {
        "schema_version": 1,
        "protocol": "calendar_time_prequential_rolling_v1",
        "cutoffs_are_user_prespecified": True,
        "final_test_windows_are_contiguous_and_non_overlapping": True,
        "validation_semantics": (
            "Each later window's validation period is the preceding window's final-test period; "
            "those outcomes are therefore past observations at the later origin."
        ),
        "data_manifest": {
            "interim_events": temporal.file_manifest(temporal.EVENTS, ROOT),
            "raw": temporal.file_manifest(temporal.RAW, ROOT),
            "download_manifest": temporal.file_manifest(temporal.DOWNLOAD_MANIFEST, ROOT),
            "processed_summary": temporal.file_manifest(temporal.SUMMARY, ROOT),
        },
        "source_provenance": source_provenance,
        "sample_thresholds": {
            "minimum_train_events": int(args.min_train_events),
            "minimum_validation_events": int(args.min_validation_events),
            "minimum_test_events": int(args.min_test_events),
            "minimum_learners_per_window": int(args.min_learners_per_window),
        },
        "windows": window_artifacts,
        "cross_window_stability": summarize_window_stability(window_artifacts),
        "pooled_final_test": pooled,
        "pooled_paired_model_comparisons": pooled_comparisons,
        "reproducibility": {
            "git_revision": temporal.git_revision(ROOT),
            "run_command": [sys.executable, *sys.argv],
            "seed": temporal.SEED,
            "bootstrap_resamples": temporal.BOOTSTRAP_RESAMPLES,
            "prior_strength": temporal.PRIOR_STRENGTH,
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "code_manifest": {
                "rolling_script": temporal.file_manifest(Path(__file__), ROOT),
                "single_window_script": temporal.file_manifest(SCRIPT_54, ROOT),
                "features_module": temporal.file_manifest(ROOT / "src" / "features.py", ROOT),
                "metrics_module": temporal.file_manifest(ROOT / "src" / "metrics.py", ROOT),
                "protocol_module": temporal.file_manifest(ROOT / "src" / "research_protocol.py", ROOT),
            },
        },
        "interpretation_limitations": [
            "The windows are calendar-time prequential evaluations; labels from earlier periods may update later histories.",
            "The pooled final-test metric combines non-overlapping event windows and is not an independent frozen batch test.",
            "The Duolingo target is session-level perfect correctness, not IELTS delayed retention.",
            "A calendar-time rolling evaluation does not establish causal effects of a learning intervention.",
            "Do not tune model settings or cutoff dates after inspecting any final-test scores.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {OUT.relative_to(ROOT)}")
    for model_name, metrics in artifact["cross_window_stability"].items():
        print(
            f"{model_name}: windows={metrics.get('n_windows_with_auc', 0)} "
            f"AUC range={metrics.get('auc_range')}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
