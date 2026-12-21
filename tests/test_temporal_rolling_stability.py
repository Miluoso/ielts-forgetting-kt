from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "55_temporal_rolling_stability.py"
SPEC = importlib.util.spec_from_file_location("temporal_rolling", SCRIPT)
rolling = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(rolling)


class TemporalRollingStabilityTests(unittest.TestCase):
    def test_window_spec_requires_three_explicit_utc_cutoffs(self):
        parsed = rolling.parse_window_spec(
            "2024-01-01T00:00:00Z,2024-04-01T00:00:00Z,2024-07-01T00:00:00Z"
        )
        self.assertLess(parsed["validation"], parsed["test"])
        self.assertLess(parsed["test"], parsed["end"])
        with self.assertRaises(Exception):
            rolling.parse_window_spec("2024-01-01,2024-04-01")

    def test_windows_must_be_contiguous_and_non_overlapping(self):
        windows = [
            {"validation": 100.0, "test": 200.0, "end": 300.0},
            {"validation": 200.0, "test": 300.0, "end": 400.0},
            {"validation": 300.0, "test": 400.0, "end": 500.0},
        ]
        rolling.validate_windows(windows)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            rolling.validate_windows([
                windows[0],
                {"validation": 250.0, "test": 300.0, "end": 400.0},
            ])
        with self.assertRaisesRegex(ValueError, "non-overlapping"):
            rolling.validate_windows([
                windows[0],
                {"validation": 200.0, "test": 290.0, "end": 400.0},
            ])

    def test_pooled_final_test_aggregation_uses_identical_events(self):
        def run(offset):
            import pandas as pd
            test = pd.DataFrame({
                "user_id": ["a", "a", "b", "b"],
                "outcome": [0, 1, 0, 1],
                "cohort_known": [True, True, False, False],
            }, index=[offset, offset + 1, offset + 2, offset + 3])
            predictions = {
                "L0_train_plus_validation_prevalence": [0.4, 0.6, 0.35, 0.65],
                "L1_logistic_interval_item_history": [0.3, 0.7, 0.4, 0.6],
                "L2_item_and_learner_history": [0.25, 0.75, 0.35, 0.65],
                "L3_temporal_windows": [0.2, 0.8, 0.3, 0.7],
            }
            return {"test": test, "predictions": predictions}

        previous = rolling.temporal.BOOTSTRAP_RESAMPLES
        rolling.temporal.BOOTSTRAP_RESAMPLES = 20
        try:
            pooled, comparisons = rolling.aggregate_final_tests([run(0), run(10)])
        finally:
            rolling.temporal.BOOTSTRAP_RESAMPLES = previous
        self.assertEqual(pooled["n_events"], 8)
        self.assertEqual(pooled["n_learners"], 2)
        self.assertEqual(
            pooled["metrics"]["L1_logistic_interval_item_history"]["all"]["n_events"],
            8,
        )
        self.assertEqual(set(comparisons), {"L2_vs_L1", "L3_vs_L2", "L3_vs_L1"})

    def test_cross_window_auc_and_brier_stability_summary(self):
        results = [
            {"final_test": {"L1": {"all": {"auc": 0.70, "brier": 0.21}}}},
            {"final_test": {"L1": {"all": {"auc": 0.80, "brier": 0.19}}}},
            {"final_test": {"L1": {"all": {"auc": 0.75, "brier": 0.20}}}},
        ]
        summary = rolling.summarize_window_stability(results)["L1"]
        self.assertEqual(summary["n_windows_with_auc"], 3)
        self.assertAlmostEqual(summary["auc_mean"], 0.75)
        self.assertAlmostEqual(summary["auc_min"], 0.70)
        self.assertAlmostEqual(summary["auc_max"], 0.80)
        self.assertAlmostEqual(summary["auc_range"], 0.10)
        self.assertAlmostEqual(summary["brier_mean"], 0.20)


if __name__ == "__main__":
    unittest.main()
