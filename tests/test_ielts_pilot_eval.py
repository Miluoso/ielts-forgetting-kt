from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SPEC = importlib.util.spec_from_file_location(
    "ielts_pilot_eval", ROOT / "scripts" / "56_ielts_pilot_eval.py"
)
pilot = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(pilot)


def make_events(n_learners: int = 6, events_per_learner: int = 30) -> pd.DataFrame:
    rows = []
    start = pd.Timestamp("2026-01-01T00:00:00Z").timestamp()
    for event_index in range(n_learners * events_per_learner):
        learner_index = event_index % n_learners
        local_index = event_index // n_learners
        rows.append({
            "user_id": f"learner-{learner_index}",
            "item_id": f"item-{local_index % 3}",
            "event_ts": start + event_index * 3600.0,
            "outcome": (local_index + learner_index) % 2,
        })
    return pd.DataFrame(rows).sort_values("event_ts", kind="mergesort").reset_index(drop=True)


class IELTSLogValidationTests(unittest.TestCase):
    def test_loads_minimal_anonymized_schema_and_hashes_source(self):
        rows = [
            {
                "learner_id": "u-01",
                "item_id": "i-01",
                "event_ts_utc": "2026-01-01T00:00:00Z",
                "outcome": "1",
                "review_grade": "3",
                "exercise_mode": "dictation",
                "error_category": "G",
                "source": "local",
            },
            {
                "learner_id": "u-01",
                "item_id": "i-01",
                "event_ts_utc": "2026-01-02T00:00:00+00:00",
                "outcome": "0",
                "review_grade": "1",
                "exercise_mode": "dictation",
                "error_category": "G",
                "source": "local",
            },
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "review.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            events, digest = pilot.load_ielts_log(path)
        self.assertEqual(len(events), 2)
        self.assertEqual(set(events.columns), {"user_id", "item_id", "event_ts", "outcome"})
        self.assertEqual(events["outcome"].tolist(), [1, 0])
        self.assertEqual(len(digest), 64)

    def test_rejects_timezone_naive_timestamp(self):
        rows = [{
            "learner_id": "u-01",
            "item_id": "i-01",
            "event_ts_utc": "2026-01-01 08:00:00",
            "outcome": "1",
        }]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "review.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "must include a timezone"):
                pilot.load_ielts_log(path)

    def test_rejects_unapproved_text_or_pii_columns(self):
        rows = [{
            "learner_id": "u-01",
            "item_id": "i-01",
            "event_ts_utc": "2026-01-01T08:00:00Z",
            "outcome": "1",
            "email": "person@example.invalid",
        }]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "review.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "outside the approved minimal schema"):
                pilot.load_ielts_log(path)

    def test_rejects_non_binary_outcomes(self):
        rows = [{
            "learner_id": "u-01",
            "item_id": "i-01",
            "event_ts_utc": "2026-01-01T08:00:00Z",
            "outcome": "hard",
        }]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "review.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "objective binary labels"):
                pilot.load_ielts_log(path)

    def test_causal_features_for_earlier_rows_ignore_future_labels(self):
        original = make_events(3, 8)
        changed = original.copy()
        changed.loc[changed.index[-1], "outcome"] = 1 - int(changed.iloc[-1]["outcome"])
        first = pilot.build_ielts_features(original)
        second = pilot.build_ielts_features(changed)
        compare_columns = [
            "global_events_before",
            "global_success_rate_before",
            "user_item_events_before",
            "user_item_success_rate_before",
            "user_item_gap_days_before",
            "user_item_reps_1d_before",
            "user_item_success_rate_1d_before",
        ]
        pd.testing.assert_frame_equal(
            first.iloc[:-1][compare_columns],
            second.iloc[:-1][compare_columns],
        )

    def test_small_sample_prequential_pilot_reports_metrics_and_bootstrap(self):
        events = make_events()
        start = float(events["event_ts"].min())
        artifact, auxiliary = pilot.run_ielts_pilot(
            events,
            validation_cutoff=start + 108 * 3600.0,
            test_cutoff=start + 144 * 3600.0,
            bootstrap_resamples=80,
        )
        self.assertEqual(artifact["status"], "exploratory_ielts_pilot")
        self.assertGreater(artifact["sample"]["raw_event_rows"], 0)
        self.assertGreater(artifact["sample"]["final_test"]["events"], 0)
        result = artifact["final_test"]["L1_logistic_past_only"]
        self.assertIsNotNone(result["auc"])
        self.assertGreaterEqual(result["brier"], 0.0)
        self.assertLessEqual(result["brier"], 1.0)
        self.assertGreaterEqual(result["ece_equal_width"], 0.0)
        inference = result["learner_cluster_inference"]
        self.assertEqual(inference["bootstrap"]["resamples"], 80)
        self.assertIn("brier", inference["confidence_intervals"])
        self.assertIn("ece_equal_width", inference["confidence_intervals"])
        self.assertIn("global_auc", inference["confidence_intervals"])
        self.assertEqual(
            inference["bootstrap"]["global_auc_ci"],
            "exact_tie_aware_weighted_auc_percentile_cluster_bootstrap",
        )
        self.assertEqual(len(auxiliary["final_test_predictions"]["L1_logistic_past_only"]),
                         artifact["sample"]["final_test"]["events"])
        self.assertIn("paired_final_test_L1_minus_L0", artifact)

    def test_single_learner_pilot_does_not_fake_cluster_confidence_intervals(self):
        events = make_events(n_learners=1, events_per_learner=60)
        start = float(events["event_ts"].min())
        artifact, _ = pilot.run_ielts_pilot(
            events,
            validation_cutoff=start + 36 * 3600.0,
            test_cutoff=start + 48 * 3600.0,
            bootstrap_resamples=80,
        )
        metrics = artifact["final_test"]["L1_logistic_past_only"]
        self.assertEqual(metrics["n_learners"], 1)
        self.assertEqual(metrics["learner_cluster_inference"]["status"], "not_estimated")
        self.assertIn("only one learner", metrics["learner_cluster_inference"]["reason"])


if __name__ == "__main__":
    unittest.main()
