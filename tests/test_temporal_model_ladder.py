from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SCRIPT = ROOT / "scripts" / "54_temporal_model_ladder.py"
SPEC = importlib.util.spec_from_file_location("temporal_ladder", SCRIPT)
temporal = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(temporal)


def make_frame(users, start, time_start):
    rows = []
    for ui, user in enumerate(users):
        for ei, label in enumerate((0, 1, 0, 1)):
            rows.append({
                "user_id": user, "item_id": f"i{(ui + ei) % 3}",
                "event_ts": float(time_start + ui * 100 + ei), "outcome": label,
                "user_item_gap_days_before": ei + 1,
                "user_item_events_before": ei + 1,
                "user_item_success_rate_before": 0.25 + ei * 0.1,
                "item_events_before": ui + ei + 1,
                "item_success_rate_before": 0.35 + ei * 0.05,
                "user_events_before": ei + 1,
                "user_success_rate_before": 0.4 + ei * 0.05,
                "global_events_before": ui * 4 + ei + 1,
                "global_success_rate_before": 0.45,
                "user_item_reps_1d_before": ei,
                "user_item_success_rate_1d_before": 0.5,
                "user_item_reps_7d_before": ei + 1,
                "user_item_success_rate_7d_before": 0.5,
                "user_item_reps_30d_before": ei + 2,
                "user_item_success_rate_30d_before": 0.5,
            })
    return temporal.add_model_features(pd.DataFrame(
        rows, index=np.arange(start, start + len(rows))
    ))


class TemporalModelLadderTests(unittest.TestCase):
    def test_frozen_sample_gates_reject_lowered_cli_thresholds(self):
        temporal.validate_sample_thresholds()
        temporal.validate_sample_thresholds(
            min_train_events=1500,
            min_validation_events=1500,
            min_test_events=1500,
            min_learners_per_window=150,
        )
        with self.assertRaisesRegex(ValueError, "below the frozen v1 threshold 1000"):
            temporal.validate_sample_thresholds(min_test_events=999)
        with self.assertRaisesRegex(ValueError, "below the frozen v1 threshold 100"):
            temporal.validate_sample_thresholds(min_learners_per_window=99)
        with self.assertRaisesRegex(ValueError, "must be an integer"):
            temporal.validate_sample_thresholds(min_train_events=True)


    def test_cold_start_bins_use_one_based_current_interaction_number(self):
        observed_before = np.asarray([0, 9, 10, 24, 25, 49, 50, 99, 100, 199, 200])
        labels = temporal.cold_start_bin_labels(observed_before)
        self.assertEqual(
            labels.tolist(),
            [
                "1-10", "1-10", "11-25", "11-25", "26-50", "26-50",
                "51-100", "51-100", "101+", "101+", "101+",
            ],
        )

    def test_cold_start_bins_reject_invalid_prior_event_counts(self):
        with self.assertRaisesRegex(ValueError, "non-negative integers"):
            temporal.cold_start_bin_labels(np.asarray([0, -1]))
        with self.assertRaisesRegex(ValueError, "non-negative integers"):
            temporal.cold_start_bin_labels(np.asarray([0, 1.5]))
        with self.assertRaisesRegex(ValueError, "finite one-dimensional"):
            temporal.cold_start_bin_labels(np.asarray([0, np.nan]))


    def partitions(self):
        train = make_frame(["u0", "u1"], 0, 100)
        validation = make_frame(["u0", "u1", "u2", "u3"], 100, 200)
        test = make_frame(["u0", "u1", "u2", "u3", "u4", "u5"], 300, 300)
        return {
            "train": train, "validation": validation, "test": test,
            "validation_known_users": validation[validation.user_id.isin(["u0", "u1"])],
            "validation_unseen_users": validation[validation.user_id.isin(["u2", "u3"])],
            "test_known_users": test[test.user_id.isin(["u0", "u1", "u2", "u3"])],
            "test_unseen_users": test[test.user_id.isin(["u4", "u5"])],
        }

    def test_ladder_reports_known_and_unseen_cohorts_and_paired_contrasts(self):
        with patch.object(temporal, "BOOTSTRAP_RESAMPLES", 40), patch.object(
            temporal, "COLD_START_BOOTSTRAP_RESAMPLES", 40
        ):
            results, diagnostics = temporal.run_ladder(self.partitions())
        self.assertEqual(
            results["final_test"]["L1_logistic_interval_item_history"]["all"]["n_events"],
            24,
        )
        self.assertEqual(
            results["final_test"]["L1_logistic_interval_item_history"]["known_learners"]["n_events"],
            16,
        )
        self.assertEqual(
            results["final_test"]["L1_logistic_interval_item_history"]["unseen_learners"]["n_events"],
            8,
        )
        self.assertEqual(set(diagnostics["paired_model_comparisons"]), {
            "L2_vs_L1", "L3_vs_L2", "L3_vs_L1"
        })
        self.assertEqual(
            diagnostics["paired_model_comparisons"]["L3_vs_L1"]["bootstrap"]["unit"],
            "user_id",
        )
        cold_start = results["cold_start_history"]
        self.assertEqual(cold_start["status"], "evaluated")
        self.assertEqual(set(cold_start["bins"]), set(temporal.COLD_START_BIN_ORDER))
        self.assertEqual(cold_start["bins"]["1-10"]["n_events"], 24)
        self.assertEqual(cold_start["bins"]["11-25"]["n_events"], 0)
        self.assertIn(
            "L1_logistic_interval_item_history",
            cold_start["bins"]["1-10"]["model_minus_train_prevalence"],
        )
        self.assertIn("causal", cold_start["causal_limit"])
        cold_start_metrics = cold_start["bins"]["1-10"]["models"][
            "L1_logistic_interval_item_history"
        ]["learner_cluster_inference"]
        self.assertIn(
            "within_user_auc_pair_weighted",
            cold_start_metrics["confidence_intervals"],
        )
        self.assertIn("brier", cold_start_metrics["confidence_intervals"])
        self.assertIn("ece_equal_width", cold_start_metrics["confidence_intervals"])
        self.assertEqual(cold_start_metrics["bootstrap"]["resamples"], 40)

    def test_final_test_labels_do_not_change_fitted_predictions(self):
        original = self.partitions()
        changed = self.partitions()
        changed["test"]["outcome"] = 1 - changed["test"]["outcome"].to_numpy()
        with patch.object(temporal, "BOOTSTRAP_RESAMPLES", 20), patch.object(
            temporal, "COLD_START_BOOTSTRAP_RESAMPLES", 20
        ):
            _, first = temporal.run_ladder(original)
            _, second = temporal.run_ladder(changed)
        for name, probabilities in first["final_test_predictions"].items():
            np.testing.assert_allclose(
                probabilities, second["final_test_predictions"][name],
                rtol=0, atol=1e-12,
            )

    def test_iso_cutoff_requires_explicit_timezone(self):
        with self.assertRaises(Exception):
            temporal.parse_utc_timestamp("2026-12-19T12:00:00")
        self.assertAlmostEqual(
            temporal.parse_utc_timestamp("2026-12-19T12:00:00Z"),
            pd.Timestamp("2026-12-19T12:00:00Z").timestamp(),
        )


if __name__ == "__main__":
    unittest.main()
