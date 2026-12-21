from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "cold_start_policy_trial", ROOT / "scripts" / "57_cold_start_policy_trial.py"
)
trial = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(trial)


def roster_frame(n_learners=1, n_blocks=2, items_per_block=4):
    rows = []
    for learner in range(n_learners):
        for block in range(n_blocks):
            for item in range(items_per_block):
                rows.append({
                    "learner_id": f"learner-{learner}",
                    "item_id": f"item-{block}-{item}",
                    "randomization_block": f"block-{block}",
                    "first_exposure_index": block * items_per_block + item + 1,
                    "assigned_at_utc": "2026-01-01T00:00:00Z",
                })
    return pd.DataFrame(rows)


def completed_frame(n_learners=1):
    roster = roster_frame(n_learners=n_learners)
    roster_path = None
    with tempfile.TemporaryDirectory() as directory:
        roster_path = Path(directory) / "roster.csv"
        roster.to_csv(roster_path, index=False)
        loaded, digest = trial.load_roster(roster_path)
    assignment = trial.assign_roster(
        loaded,
        seed=17,
        roster_sha256=digest,
        fixed_policy_version="fixed-1-3-7-14-v1",
        model_policy_version="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    )
    assignment["last_review_at_utc"] = "2026-01-02T00:00:00Z"
    assignment["delayed_test_at_utc"] = "2026-01-09T00:00:00Z"
    assignment["review_count"] = 3
    assignment["study_seconds"] = 120.0
    assignment["delayed_recall"] = [
        (idx + (1 if arm == "model_ranked" else 0)) % 2
        for idx, arm in enumerate(assignment["policy_arm"])
    ]
    return assignment


class ColdStartPolicyTrialTests(unittest.TestCase):
    def test_seeded_assignment_is_deterministic_and_balanced_by_block(self):
        roster = roster_frame()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "roster.csv"
            roster.to_csv(path, index=False)
            loaded, digest = trial.load_roster(path)
        first = trial.assign_roster(
            loaded, seed=9, roster_sha256=digest,
            fixed_policy_version="fixed-v1", model_policy_version="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        )
        second = trial.assign_roster(
            loaded.sample(frac=1, random_state=2).reset_index(drop=True),
            seed=9, roster_sha256=digest,
            fixed_policy_version="fixed-v1", model_policy_version="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        )
        a = first.set_index(["learner_id", "item_id"])["policy_arm"].sort_index()
        b = second.set_index(["learner_id", "item_id"])["policy_arm"].sort_index()
        pd.testing.assert_series_equal(a, b)
        counts = first.groupby(["learner_id", "randomization_block"])["policy_arm"].value_counts()
        for block in first["randomization_block"].unique():
            group = first.loc[first["randomization_block"] == block, "policy_arm"].value_counts()
            self.assertEqual(int(group["fixed_schedule"]), 2)
            self.assertEqual(int(group["model_ranked"]), 2)

    def test_assignment_tampering_is_rejected(self):
        events = completed_frame()
        changed = events.copy()
        model_index = changed.index[changed["policy_arm"] == "model_ranked"][0]
        fixed_index = changed.index[changed["policy_arm"] == "fixed_schedule"][0]
        changed.loc[model_index, "policy_arm"] = "fixed_schedule"
        changed.loc[fixed_index, "policy_arm"] = "model_ranked"
        with self.assertRaisesRegex(ValueError, "does not match the recorded seeded randomization"):
            trial.validate_assignment(changed)

    def test_evaluation_reports_delayed_recall_and_randomization_test(self):
        events = completed_frame()
        result = trial.evaluate_trial(
            events, permutations=300, bootstrap_resamples=120, seed=5,
            source_sha256="a" * 64,
        )
        self.assertEqual(result["status"], "evaluated")
        self.assertEqual(result["n_items"], len(events))
        self.assertEqual(result["n_learners"], 1)
        self.assertEqual(result["first_100_interactions_only"], True)
        self.assertIn("risk_difference_model_minus_fixed", result["primary_outcome"])
        self.assertGreaterEqual(result["randomization"]["permutation_test"]["p_value"], 0.0)
        self.assertLessEqual(result["randomization"]["permutation_test"]["p_value"], 1.0)
        self.assertEqual(result["primary_outcome"]["learner_cluster_95_ci"]["status"], "not_estimated")
        self.assertNotIn("learner-0", str(result))
        self.assertNotIn("item-0-", str(result))

    def test_multi_learner_pilot_gets_learner_cluster_interval(self):
        result = trial.evaluate_trial(
            completed_frame(n_learners=4),
            permutations=300,
            bootstrap_resamples=120,
            seed=11,
        )
        interval = result["primary_outcome"]["learner_cluster_95_ci"]
        self.assertEqual(interval["status"], "estimated")
        self.assertLessEqual(interval["lower"], interval["upper"])
        self.assertEqual(interval["valid_resamples"], 120)

    def test_rejects_first_exposure_after_interaction_100(self):
        roster = roster_frame()
        roster.loc[0, "first_exposure_index"] = 101
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "roster.csv"
            roster.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "first 100 interactions"):
                trial.load_roster(path)

    def test_rejects_delay_outside_preregistered_window(self):
        events = completed_frame()
        events["delayed_test_at_utc"] = "2026-01-10T00:00:00Z"
        with self.assertRaisesRegex(ValueError, "6.5–7.5 days"):
            trial.evaluate_trial(events, permutations=100, bootstrap_resamples=100)

    def test_rejects_unapproved_pii_columns(self):
        events = completed_frame()
        events["email"] = "not-allowed@example.invalid"
        with self.assertRaisesRegex(ValueError, "unapproved columns"):
            trial.validate_assignment(events)

    def test_numeric_unix_seconds_written_by_assignment_round_trip(self):
        roster = roster_frame()
        with tempfile.TemporaryDirectory() as directory:
            roster_path = Path(directory) / "roster.csv"
            assignment_path = Path(directory) / "assignment.csv"
            roster.to_csv(roster_path, index=False)
            loaded, digest = trial.load_roster(roster_path)
            assigned = trial.assign_roster(
                loaded, seed=42, roster_sha256=digest,
                fixed_policy_version="fixed-v1", model_policy_version="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            )
            assigned.to_csv(assignment_path, index=False)
            reloaded = pd.read_csv(assignment_path, dtype=str, keep_default_na=False)
            validated = trial.validate_assignment(reloaded)
        self.assertEqual(len(validated), len(roster))
        self.assertGreater(validated["assigned_at_utc"].min(), 1_000_000_000)


if __name__ == "__main__":
    unittest.main()
