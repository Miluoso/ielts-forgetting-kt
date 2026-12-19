from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SPEC = importlib.util.spec_from_file_location(
    "temporal_model_ladder", ROOT / "scripts" / "54_temporal_model_ladder.py"
)
temporal = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(temporal)

from features import prepare_calendar_time_evaluation


class TemporalModelLadderTests(unittest.TestCase):
    def setUp(self):
        rows = []
        user_specs = (
            [("train", i, [100, 110, 120, 130, 140, 150, 160, 170]) for i in range(6)]
            + [("validation_new", i + 6, [130, 140, 150, 160, 170]) for i in range(2)]
            + [("test_new", i + 8, [150, 160, 170]) for i in range(2)]
        )
        for cohort, user_number, timestamps in user_specs:
            user = f"learner-{user_number}"
            for event_number, timestamp in enumerate(timestamps):
                rows.append(
                    {
                        "user_id": user,
                        "item_id": "same-item",
                        "event_ts": timestamp,
                        "elapsed_days": -1.0 if event_number == 0 else 0.1,
                        "outcome": (event_number + user_number) % 2,
                    }
                )
        self.events = pd.DataFrame(rows)

    def test_cutoff_parser_requires_timezone_for_iso_values(self):
        self.assertEqual(
            temporal.parse_utc_timestamp("2020-01-01T00:00:00Z"),
            1577836800.0,
        )
        with self.assertRaises(Exception):
            temporal.parse_utc_timestamp("2020-01-01T00:00:00")

    def test_feature_transforms_are_finite_and_keep_missing_history_sentinel(self):
        prepared = prepare_calendar_time_evaluation(
            self.events, 130, 150, require_prior_user_item_event=True
        )
        train = temporal.add_model_features(prepared["train"])
        self.assertTrue(
            np.isfinite(temporal.matrix(
                train, temporal.FEATURE_SETS["L3_temporal_windows"]
            )).all()
        )
        first_review = train.iloc[0]
        self.assertGreaterEqual(first_review["log_user_item_gap_before"], -1.0)

    def test_end_to_end_l0_l3_fit_validation_refit_and_cohort_reporting(self):
        prepared = prepare_calendar_time_evaluation(
            self.events, 130, 150, require_prior_user_item_event=True
        )
        old_resamples = temporal.BOOTSTRAP_RESAMPLES
        temporal.BOOTSTRAP_RESAMPLES = 20
        try:
            results, diagnostics = temporal.run_ladder(prepared)
        finally:
            temporal.BOOTSTRAP_RESAMPLES = old_resamples

        self.assertIn("L0_train_prevalence", results["validation"])
        self.assertIn(
            "L0_train_plus_validation_prevalence", results["final_test"]
        )
        for model_name in temporal.FEATURE_SETS:
            self.assertEqual(results["validation"][model_name]["all"]["status"], "evaluated")
            self.assertEqual(results["final_test"][model_name]["all"]["status"], "evaluated")
            self.assertIn("known_learners", results["final_test"][model_name])
            self.assertIn("unseen_learners", results["final_test"][model_name])
        self.assertIn("L2_vs_L1", diagnostics["paired_model_comparisons"])
        self.assertIn("L3_vs_L2", diagnostics["paired_model_comparisons"])
        self.assertIn("L3_vs_L1", diagnostics["paired_model_comparisons"])


if __name__ == "__main__":
    unittest.main()
