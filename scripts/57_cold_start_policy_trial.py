"""57 Randomized item-level comparison for cold-start scheduling policies.

This is an exploratory within-user / learner-item pilot evaluator, not a
substitute for a learner-randomized product A/B test. Each learner-item is
assigned once, within a predeclared randomization block, to either the fixed
schedule or a frozen model-ranking policy. The primary outcome is objective
delayed recall measured 6.5–7.5 days after the item's last review.

The script never reads item text or direct identifiers. It writes aggregate
results only; input logs should remain local and must not be committed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "cold_start_policy_trial.json"
SEED = 42
PERMUTATIONS = 20_000
BOOTSTRAP_RESAMPLES = 2_000
MIN_DELAY_HOURS = 156.0
MAX_DELAY_HOURS = 180.0

ROSTER_COLUMNS = {
    "learner_id",
    "item_id",
    "randomization_block",
    "first_exposure_index",
    "assigned_at_utc",
}
ASSIGNMENT_COLUMNS = ROSTER_COLUMNS | {
    "policy_arm",
    "assignment_seed",
    "roster_sha256",
    "fixed_policy_version",
    "model_policy_version",
}
OUTCOME_COLUMNS = {
    "last_review_at_utc",
    "delayed_test_at_utc",
    "delayed_recall",
    "review_count",
    "study_seconds",
}
POLICY_ARMS = ("fixed_schedule", "model_ranked")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path, required: set[str], allowed: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = sorted(required.difference(raw.columns))
    extra = sorted(set(raw.columns).difference(allowed))
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    if extra:
        raise ValueError(f"CSV contains unapproved columns: {extra}")
    if raw.empty:
        raise ValueError("CSV contains no rows")
    return raw


def _utc_seconds(values: pd.Series, column: str) -> np.ndarray:
    timestamps = []
    for row_number, value in enumerate(values, start=2):
        try:
            numeric = float(str(value).strip())
        except (TypeError, ValueError):
            numeric = None
        if numeric is not None and np.isfinite(numeric) and numeric > 0:
            timestamps.append(numeric)
            continue
        try:
            stamp = pd.Timestamp(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid {column} at CSV row {row_number}") from exc
        if pd.isna(stamp) or stamp.tzinfo is None:
            raise ValueError(f"{column} at CSV row {row_number} must include a timezone")
        timestamps.append(float(stamp.tz_convert("UTC").timestamp()))
    return np.asarray(timestamps, dtype=np.float64)


def load_roster(path: Path) -> tuple[pd.DataFrame, str]:
    raw = _read_csv(path, ROSTER_COLUMNS, ROSTER_COLUMNS)
    learners = raw["learner_id"].astype(str).str.strip()
    items = raw["item_id"].astype(str).str.strip()
    blocks = raw["randomization_block"].astype(str).str.strip()
    if (learners == "").any() or (items == "").any() or (blocks == "").any():
        raise ValueError("learner_id, item_id and randomization_block must be non-empty")
    if learners.str.len().gt(128).any() or items.str.len().gt(128).any():
        raise ValueError("learner_id and item_id must be at most 128 characters")

    first_index = pd.to_numeric(raw["first_exposure_index"], errors="coerce")
    if first_index.isna().any() or not np.equal(first_index, np.floor(first_index)).all():
        raise ValueError("first_exposure_index must contain integers")
    if ((first_index < 1) | (first_index > 100)).any():
        raise ValueError("trial roster must be restricted to a learner's first 100 interactions")

    events = pd.DataFrame({
        "learner_id": learners,
        "item_id": items,
        "randomization_block": blocks,
        "first_exposure_index": first_index.astype(np.int64),
        "assigned_at_utc": _utc_seconds(raw["assigned_at_utc"], "assigned_at_utc"),
    })
    if events.duplicated(["learner_id", "item_id"]).any():
        raise ValueError("each learner-item must appear only once in the randomization roster")
    if events.duplicated(["learner_id", "first_exposure_index"]).any():
        raise ValueError("first_exposure_index must be unique within each learner")
    return events, sha256_file(path)


def assign_roster(
    roster: pd.DataFrame,
    *,
    seed: int,
    roster_sha256: str,
    fixed_policy_version: str,
    model_policy_version: str,
) -> pd.DataFrame:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if not fixed_policy_version.strip() or not model_policy_version.strip():
        raise ValueError("both policy versions must be non-empty and frozen before assignment")
    model_digest = model_policy_version.strip().lower()
    if len(model_digest) != 64 or any(ch not in "0123456789abcdef" for ch in model_digest):
        raise ValueError("model_policy_version must be the 64-character SHA-256 of the frozen model/code artifact")

    rng = np.random.default_rng(seed)
    assigned = roster.sort_values(
        ["learner_id", "randomization_block", "item_id"],
        kind="mergesort",
    ).reset_index(drop=True).copy()
    assigned["policy_arm"] = ""
    for (_, _), group in assigned.groupby(
        ["learner_id", "randomization_block"], sort=True
    ):
        positions = group.index.to_numpy()
        if len(positions) < 2:
            raise ValueError(
                "each learner/randomization_block needs at least two items "
                "so both policy arms can be represented"
            )
        shuffled = rng.permutation(positions)
        n_model = len(shuffled) // 2
        if len(shuffled) % 2 and rng.integers(0, 2):
            n_model += 1
        assigned.loc[shuffled[:n_model], "policy_arm"] = "model_ranked"
        assigned.loc[shuffled[n_model:], "policy_arm"] = "fixed_schedule"

    assigned["assignment_seed"] = int(seed)
    assigned["roster_sha256"] = roster_sha256
    assigned["fixed_policy_version"] = fixed_policy_version.strip()
    assigned["model_policy_version"] = model_digest
    return assigned


def validate_assignment(raw: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(ASSIGNMENT_COLUMNS.difference(raw.columns))
    extra = sorted(set(raw.columns).difference(ASSIGNMENT_COLUMNS | OUTCOME_COLUMNS))
    if missing:
        raise ValueError(f"assignment log is missing required columns: {missing}")
    if extra:
        raise ValueError(f"assignment log contains unapproved columns: {extra}")

    events = raw.copy()
    for column in ("learner_id", "item_id", "randomization_block"):
        events[column] = events[column].astype(str).str.strip()
        if (events[column] == "").any():
            raise ValueError(f"{column} must be non-empty")
    if events.duplicated(["learner_id", "item_id"]).any():
        raise ValueError("each learner-item must appear only once")
    first_index_check = pd.to_numeric(events["first_exposure_index"], errors="coerce")
    if (
        first_index_check.isna().any()
        or not np.equal(first_index_check, np.floor(first_index_check)).all()
        or ((first_index_check < 1) | (first_index_check > 100)).any()
    ):
        raise ValueError("first_exposure_index must be an integer in the first 100 interactions")
    if events.assign(_first_index=first_index_check).duplicated(
        ["learner_id", "_first_index"]
    ).any():
        raise ValueError("first_exposure_index must be unique within each learner")
    if set(events["policy_arm"].astype(str)) - set(POLICY_ARMS):
        raise ValueError(f"policy_arm must be one of {POLICY_ARMS}")
    if events["assignment_seed"].nunique() != 1:
        raise ValueError("assignment_seed must be constant across this trial")
    if events["roster_sha256"].nunique() != 1:
        raise ValueError("roster_sha256 must be constant across this trial")
    roster_hash = str(events["roster_sha256"].iloc[0])
    if len(roster_hash) != 64 or any(ch not in "0123456789abcdef" for ch in roster_hash.lower()):
        raise ValueError("roster_sha256 must be a 64-character hexadecimal SHA-256")
    if events["fixed_policy_version"].nunique() != 1 or events["model_policy_version"].nunique() != 1:
        raise ValueError("policy versions must be constant across this trial")

    first_index = pd.to_numeric(events["first_exposure_index"], errors="coerce")
    if first_index.isna().any() or not np.equal(first_index, np.floor(first_index)).all():
        raise ValueError("first_exposure_index must contain integers")
    if ((first_index < 1) | (first_index > 100)).any():
        raise ValueError("only decisions within the first 100 interactions are eligible")
    events["first_exposure_index"] = first_index.astype(np.int64)
    events["assigned_at_utc"] = _utc_seconds(events["assigned_at_utc"], "assigned_at_utc")

    for (_, _), group in events.groupby(["learner_id", "randomization_block"], sort=False):
        counts = group["policy_arm"].value_counts()
        if not all(arm in counts.index for arm in POLICY_ARMS):
            raise ValueError("every randomization block must contain both policy arms")
        if abs(int(counts["fixed_schedule"]) - int(counts["model_ranked"])) > 1:
            raise ValueError("policy allocation must be balanced within each block")

    seed_values = pd.to_numeric(events["assignment_seed"], errors="coerce")
    if seed_values.isna().any() or not np.equal(seed_values, np.floor(seed_values)).all():
        raise ValueError("assignment_seed must contain an integer")
    seed = int(seed_values.iloc[0])
    roster = events[list(ROSTER_COLUMNS)].copy()
    expected = assign_roster(
        roster,
        seed=seed,
        roster_sha256=str(events["roster_sha256"].iloc[0]),
        fixed_policy_version=str(events["fixed_policy_version"].iloc[0]),
        model_policy_version=str(events["model_policy_version"].iloc[0]),
    )
    actual_arms = events.set_index(["learner_id", "item_id"])["policy_arm"].sort_index()
    expected_arms = expected.set_index(["learner_id", "item_id"])["policy_arm"].sort_index()
    if not actual_arms.equals(expected_arms):
        raise ValueError("policy_arm does not match the recorded seeded randomization; do not edit assignments")
    return events


def _randomization_p_value(
    outcomes: np.ndarray,
    arms: np.ndarray,
    block_codes: np.ndarray,
    *,
    permutations: int,
    seed: int,
) -> float:
    """Two-sided blocked randomization test preserving treatment count per block."""
    rng = np.random.default_rng(seed)

    def difference(candidate_arms: np.ndarray) -> float:
        model = candidate_arms == "model_ranked"
        fixed = candidate_arms == "fixed_schedule"
        return float(outcomes[model].mean() - outcomes[fixed].mean())

    observed = difference(arms)
    blocks = [np.flatnonzero(block_codes == code) for code in np.unique(block_codes)]
    extreme = 0
    for _ in range(permutations):
        permuted = arms.copy()
        for positions in blocks:
            labels = arms[positions].copy()
            permuted[positions] = labels[rng.permutation(len(labels))]
        if abs(difference(permuted)) >= abs(observed) - 1e-12:
            extreme += 1
    return float((extreme + 1) / (permutations + 1))


def _learner_cluster_interval(
    per_learner_differences: np.ndarray,
    *,
    resamples: int,
    seed: int,
) -> dict:
    if len(per_learner_differences) < 2:
        return {
            "status": "not_estimated",
            "reason": "fewer than two learners; do not generalize a single-learner item pilot",
        }
    rng = np.random.default_rng(seed)
    n = len(per_learner_differences)
    draws = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sampled = rng.integers(0, n, size=n)
        draws[index] = float(per_learner_differences[sampled].mean())
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return {
        "status": "estimated",
        "unit": "learner_id",
        "method": "percentile_cluster_bootstrap",
        "resamples": int(resamples),
        "seed": int(seed),
        "confidence_level": 0.95,
        "lower": float(lower),
        "upper": float(upper),
        "valid_resamples": int(resamples),
    }


def evaluate_trial(
    events: pd.DataFrame,
    *,
    permutations: int = PERMUTATIONS,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = SEED,
    source_sha256: str | None = None,
) -> dict:
    required_outcomes = OUTCOME_COLUMNS.difference({"last_review_at_utc", "delayed_test_at_utc"}) | {
        "last_review_at_utc", "delayed_test_at_utc"
    }
    missing = sorted(required_outcomes.difference(events.columns))
    if missing:
        raise ValueError(f"completed trial log is missing outcome columns: {missing}")
    frame = validate_assignment(events)
    frame["last_review_at_utc"] = _utc_seconds(frame["last_review_at_utc"], "last_review_at_utc")
    frame["delayed_test_at_utc"] = _utc_seconds(frame["delayed_test_at_utc"], "delayed_test_at_utc")
    delay_hours = (frame["delayed_test_at_utc"] - frame["last_review_at_utc"]) / 3600.0
    if (frame["last_review_at_utc"] < frame["assigned_at_utc"]).any():
        raise ValueError("last_review_at_utc cannot precede assignment")
    if ((delay_hours < MIN_DELAY_HOURS) | (delay_hours > MAX_DELAY_HOURS)).any():
        raise ValueError("delayed test must occur 6.5–7.5 days after the final review")

    labels = pd.to_numeric(frame["delayed_recall"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("delayed_recall must contain objective binary labels 0 or 1")
    review_count = pd.to_numeric(frame["review_count"], errors="coerce")
    study_seconds = pd.to_numeric(frame["study_seconds"], errors="coerce")
    if review_count.isna().any() or not np.equal(review_count, np.floor(review_count)).all() or (review_count < 1).any():
        raise ValueError("review_count must contain positive integers")
    if study_seconds.isna().any() or not np.isfinite(study_seconds).all() or (study_seconds < 0).any():
        raise ValueError("study_seconds must contain finite non-negative values")

    frame["delayed_recall"] = labels.astype(np.int8)
    frame["review_count"] = review_count.astype(np.int64)
    frame["study_seconds"] = study_seconds.astype(np.float64)

    arms = frame["policy_arm"].to_numpy(dtype=str)
    outcomes = frame["delayed_recall"].to_numpy(dtype=np.int8)
    model_mask = arms == "model_ranked"
    fixed_mask = arms == "fixed_schedule"
    if not model_mask.any() or not fixed_mask.any():
        raise ValueError("both policy arms need completed delayed-recall observations")

    frame["_block_key"] = frame["learner_id"].astype(str) + "\x1f" + frame["randomization_block"].astype(str)
    block_codes = pd.factorize(frame["_block_key"], sort=True)[0]
    p_value = _randomization_p_value(
        outcomes, arms, block_codes, permutations=permutations, seed=seed
    )

    per_learner = []
    for learner, group in frame.groupby("learner_id", sort=True):
        m = group.loc[group["policy_arm"] == "model_ranked", "delayed_recall"]
        f = group.loc[group["policy_arm"] == "fixed_schedule", "delayed_recall"]
        if m.empty or f.empty:
            raise ValueError(f"learner {learner!r} must have both policy arms")
        per_learner.append(float(m.mean() - f.mean()))
    per_learner = np.asarray(per_learner, dtype=np.float64)

    model_recall = float(outcomes[model_mask].mean())
    fixed_recall = float(outcomes[fixed_mask].mean())
    return {
        "schema_version": 1,
        "status": "evaluated",
        "design": "blocked_randomized_learner_item_pilot",
        "n_items": int(len(frame)),
        "n_learners": int(frame["learner_id"].nunique()),
        "first_100_interactions_only": True,
        "delayed_recall_window_hours": [MIN_DELAY_HOURS, MAX_DELAY_HOURS],
        "policy_versions": {
            "fixed_schedule": str(frame["fixed_policy_version"].iloc[0]),
            "model_ranked": str(frame["model_policy_version"].iloc[0]),
        },
        "source_sha256": source_sha256,
        "randomization": {
            "unit": "learner_id + item_id",
            "strata": "learner_id + randomization_block",
            "allocation": "balanced 1:1 within each block (odd blocks differ by at most one)",
            "permutation_test": {
                "method": "two_sided_blocked_randomization_test",
                "permutations": int(permutations),
                "seed": int(seed),
                "p_value": p_value,
            },
        },
        "primary_outcome": {
            "name": "7-day delayed objective recall",
            "model_ranked_rate": model_recall,
            "fixed_schedule_rate": fixed_recall,
            "risk_difference_model_minus_fixed": model_recall - fixed_recall,
            "learner_macro_risk_difference": float(per_learner.mean()),
            "learner_cluster_95_ci": _learner_cluster_interval(
                per_learner,
                resamples=bootstrap_resamples,
                seed=seed + 101,
            ),
        },
        "burden_secondary_outcomes": {
            "mean_review_count_model_ranked": float(frame.loc[model_mask, "review_count"].mean()),
            "mean_review_count_fixed_schedule": float(frame.loc[fixed_mask, "review_count"].mean()),
            "mean_study_seconds_model_ranked": float(frame.loc[model_mask, "study_seconds"].mean()),
            "mean_study_seconds_fixed_schedule": float(frame.loc[fixed_mask, "study_seconds"].mean()),
        },
        "interpretation_limits": [
            "This compares randomized item-level policy assignment, not a full production-level learner-randomized A/B.",
            "For one learner, the result is within-person item-level evidence only; the learner-cluster CI is not estimated.",
            "The blocked randomization test is valid only if assignment was generated by this script before outcomes were observed and not manually edited.",
            "Both arms must receive the same predeclared total available study-time budget; actual review counts and time are reported as secondary burden measures.",
            "The model-ranking policy version must be frozen and independently validated before the first assignment.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    assign_parser = subparsers.add_parser("assign", help="randomize a first-100-interaction item roster")
    assign_parser.add_argument("roster", type=Path)
    assign_parser.add_argument("--seed", type=int, required=True)
    assign_parser.add_argument("--fixed-policy-version", required=True)
    assign_parser.add_argument("--model-policy-version", required=True)
    assign_parser.add_argument("--output", type=Path, required=True)

    eval_parser = subparsers.add_parser("evaluate", help="evaluate completed delayed-recall outcomes")
    eval_parser.add_argument("completed_log", type=Path)
    eval_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    eval_parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    eval_parser.add_argument("--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    eval_parser.add_argument("--seed", type=int, default=SEED)

    args = parser.parse_args()
    if args.command == "assign":
        roster, digest = load_roster(args.roster)
        assigned = assign_roster(
            roster,
            seed=args.seed,
            roster_sha256=digest,
            fixed_policy_version=args.fixed_policy_version,
            model_policy_version=args.model_policy_version,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        assigned.to_csv(args.output, index=False)
        print(f"[assigned] {len(assigned):,} learner-items; roster SHA-256={digest}")
        return 0

    if args.permutations < 1000 or args.bootstrap_resamples < 100:
        parser.error("use at least 1,000 permutations and 100 bootstrap resamples")
    raw = _read_csv(
        args.completed_log,
        ASSIGNMENT_COLUMNS | OUTCOME_COLUMNS,
        ASSIGNMENT_COLUMNS | OUTCOME_COLUMNS,
    )
    events = validate_assignment(raw)
    # Keep the source file untouched; output has only aggregate metrics and file hash.
    report = evaluate_trial(
        raw,
        permutations=args.permutations,
        bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed,
        source_sha256=sha256_file(args.completed_log),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {args.output} — N={report['n_items']}, learners={report['n_learners']}")
    print(
        "model-ranked vs fixed delayed-recall difference: "
        f"{report['primary_outcome']['risk_difference_model_minus_fixed']:+.4f}; "
        f"blocked randomization p={report['randomization']['permutation_test']['p_value']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
