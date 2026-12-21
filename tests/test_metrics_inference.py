from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metrics import (
    learner_cluster_bootstrap_metrics,
    paired_learner_cluster_bootstrap_differences,
    within_user_auc_metrics,
    _prepare_weighted_auc_groups,
    _weighted_global_auc_from_cluster_counts,
)


class LearnerClusterBootstrapTests(unittest.TestCase):
    def setUp(self):
        self.y = np.asarray([
            0, 0, 1, 1,       # learner a: AUC 1
            0, 1, 0, 1,       # learner b: AUC 0
            0, 0, 1, 1,       # learner c: AUC 1
            0, 0, 0,          # learner d: single class; excluded within-user
        ], dtype=np.int8)
        self.p = np.asarray([
            0.1, 0.2, 0.8, 0.9,
            0.8, 0.2, 0.7, 0.3,
            0.05, 0.4, 0.6, 0.95,
            0.1, 0.2, 0.3,
        ], dtype=np.float64)
        self.users = np.asarray([
            "a", "a", "a", "a",
            "b", "b", "b", "b",
            "c", "c", "c", "c",
            "d", "d", "d",
        ])

    def test_reports_learner_cluster_intervals_and_calibration(self):
        result = learner_cluster_bootstrap_metrics(
            self.y, self.p, self.users, n_resamples=200, seed=13
        )
        self.assertEqual(result["bootstrap"]["unit"], "user_id")
        self.assertEqual(result["n_users"], 4)
        self.assertEqual(result["n_users_with_both_classes"], 3)
        self.assertEqual(result["n_pairs"], 12)

        expected_point = {
            "global_auc",
            "within_user_auc_pair_weighted",
            "within_user_auc_learner_macro",
            "brier",
            "log_loss",
            "ece_equal_width",
        }
        expected_intervals = expected_point
        self.assertEqual(set(result["point_estimate"]), expected_point)
        self.assertEqual(set(result["confidence_intervals"]), expected_intervals)
        self.assertAlmostEqual(
            result["point_estimate"]["global_auc"],
            roc_auc_score(self.y, self.p),
            places=12,
        )
        self.assertEqual(len(result["calibration_bins"]), 10)
        self.assertEqual(
            sum(row["n"] for row in result["calibration_bins"]), len(self.y)
        )
        self.assertEqual(
            result["bootstrap"]["global_auc_ci"],
            "exact_tie_aware_weighted_auc_percentile_cluster_bootstrap",
        )
        self.assertAlmostEqual(
            result["point_estimate"]["within_user_auc_learner_macro"], 2 / 3
        )
        for metric, interval in result["confidence_intervals"].items():
            self.assertGreater(interval["valid_resamples"], 0, metric)
            self.assertLessEqual(interval["lower"], interval["upper"], metric)
            self.assertGreaterEqual(interval["lower"], 0.0, metric)
            if metric not in {"log_loss"}:
                self.assertLessEqual(interval["upper"], 1.0, metric)

    def test_weighted_global_auc_cluster_draw_matches_sklearn_sample_weights(self):
        y = np.asarray([0, 1, 0, 1, 1, 0], dtype=np.int8)
        p = np.asarray([0.2, 0.8, 0.2, 0.6, 0.6, 0.1], dtype=np.float64)
        users = np.asarray(["a", "a", "b", "b", "c", "c"])
        codes = np.asarray([0, 0, 1, 1, 2, 2], dtype=np.int64)
        counts = np.asarray([2, 0, 1], dtype=np.int64)
        sorted_y, sorted_codes, groups, n_groups = _prepare_weighted_auc_groups(
            y, p, codes
        )
        actual = _weighted_global_auc_from_cluster_counts(
            sorted_y, sorted_codes, groups, n_groups, counts
        )
        expected = roc_auc_score(y, p, sample_weight=counts[codes])
        self.assertAlmostEqual(actual, expected, places=12)

    def test_seeded_intervals_are_invariant_to_row_order(self):
        first = learner_cluster_bootstrap_metrics(
            self.y, self.p, self.users, n_resamples=120, seed=77
        )
        permutation = np.asarray([14, 2, 6, 0, 10, 4, 9, 1, 12, 8, 5, 3, 13, 7, 11])
        second = learner_cluster_bootstrap_metrics(
            self.y[permutation],
            self.p[permutation],
            self.users[permutation],
            n_resamples=120,
            seed=77,
        )
        self.assertEqual(first["bootstrap"], second["bootstrap"])
        self.assertEqual(first["n_users"], second["n_users"])
        for metric in first["point_estimate"]:
            self.assertAlmostEqual(
                first["point_estimate"][metric],
                second["point_estimate"][metric],
                places=12,
            )
        for metric in first["confidence_intervals"]:
            a = first["confidence_intervals"][metric]
            b = second["confidence_intervals"][metric]
            self.assertEqual(a["valid_resamples"], b["valid_resamples"])
            self.assertAlmostEqual(a["lower"], b["lower"], places=12)
            self.assertAlmostEqual(a["upper"], b["upper"], places=12)

    def test_single_class_users_are_excluded_from_within_user_metrics(self):
        result = learner_cluster_bootstrap_metrics(
            self.y, self.p, self.users, n_resamples=80, seed=5
        )
        self.assertEqual(result["n_users_with_both_classes"], 3)
        self.assertAlmostEqual(
            result["point_estimate"]["within_user_auc_learner_macro"], 2 / 3
        )

    def test_log_loss_interval_is_not_artificially_capped_at_one(self):
        y = np.asarray([0, 1] * 12, dtype=np.int8)
        p = np.asarray([0.999, 0.001] * 12, dtype=np.float64)
        users = np.repeat(["a", "b", "c"], 8)
        result = learner_cluster_bootstrap_metrics(
            y, p, users, n_resamples=200, seed=4
        )
        interval = result["confidence_intervals"]["log_loss"]
        self.assertGreater(result["point_estimate"]["log_loss"], 1.0)
        self.assertGreater(interval["upper"], 1.0)

    def test_brier_and_log_loss_match_float64_reference_at_extremes(self):
        y = np.asarray([0, 1, 0, 1, 1, 0, 1, 0], dtype=np.int8)
        p = np.asarray(
            [0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            dtype=np.float64,
        )
        users = np.asarray(["a"] * 4 + ["b"] * 4)
        result = learner_cluster_bootstrap_metrics(
            y, p, users, n_resamples=120, seed=21
        )
        point = result["point_estimate"]
        self.assertAlmostEqual(point["brier"], brier_score_loss(y, p), places=12)
        self.assertAlmostEqual(
            point["log_loss"], log_loss(y, p, labels=[0, 1]), places=12
        )

    def test_paired_cluster_bootstrap_estimates_candidate_minus_reference(self):
        y = np.tile(np.asarray([0, 0, 1, 1], dtype=np.int8), 4)
        reference = np.tile(np.asarray([0.9, 0.8, 0.2, 0.1]), 4)
        candidate = np.tile(np.asarray([0.1, 0.2, 0.8, 0.9]), 4)
        users = np.repeat(["a", "b", "c", "d"], 4)
        row_ids = np.arange(len(y))
        result = paired_learner_cluster_bootstrap_differences(
            y, reference, candidate, users,
            reference_row_ids=row_ids,
            candidate_row_ids=row_ids.copy(),
            n_resamples=160,
            seed=31,
        )
        self.assertEqual(
            result["bootstrap"]["comparison_direction"],
            "candidate_minus_reference",
        )
        self.assertAlmostEqual(result["point_difference"]["global_auc"], 1.0)
        self.assertAlmostEqual(
            result["point_difference"]["within_user_auc_learner_macro"], 1.0
        )
        self.assertLess(result["point_difference"]["brier"], 0.0)
        self.assertLess(result["point_difference"]["log_loss"], 0.0)
        self.assertLess(result["point_difference"]["ece_equal_width"], 0.0)

        reference_within = within_user_auc_metrics(y, reference, users)
        candidate_within = within_user_auc_metrics(y, candidate, users)
        self.assertAlmostEqual(
            result["point_difference"]["within_user_auc_pair_weighted"],
            candidate_within["pair_weighted"] - reference_within["pair_weighted"],
            places=12,
        )
        self.assertAlmostEqual(
            result["point_difference"]["within_user_auc_learner_macro"],
            candidate_within["learner_macro"] - reference_within["learner_macro"],
            places=12,
        )
        self.assertAlmostEqual(
            result["point_difference"]["brier"],
            brier_score_loss(y, candidate) - brier_score_loss(y, reference),
            places=12,
        )
        self.assertAlmostEqual(
            result["point_difference"]["log_loss"],
            log_loss(y, candidate, labels=[0, 1]) - log_loss(y, reference, labels=[0, 1]),
            places=12,
        )

        def ece(labels, probabilities, bins=10):
            bucket = np.minimum((probabilities * bins).astype(int), bins - 1)
            value = 0.0
            for bucket_id in range(bins):
                mask = bucket == bucket_id
                if mask.any():
                    value += mask.mean() * abs(
                        labels[mask].mean() - probabilities[mask].mean()
                    )
            return float(value)

        self.assertAlmostEqual(
            result["point_difference"]["ece_equal_width"],
            ece(y, candidate) - ece(y, reference),
            places=12,
        )
        for interval in result["confidence_intervals"].values():
            self.assertGreaterEqual(interval["valid_resamples"], 128)
            self.assertLessEqual(interval["lower"], interval["upper"])
        self.assertEqual(
            result["bootstrap"]["global_auc_ci"],
            "exact_tie_aware_weighted_auc_difference_percentile_cluster_bootstrap",
        )
        self.assertIn("global_auc", result["confidence_intervals"])
        self.assertGreaterEqual(
            result["confidence_intervals"]["global_auc"]["valid_resamples"], 128
        )

    def test_paired_bootstrap_is_row_order_invariant(self):
        y = np.tile(np.asarray([0, 0, 1, 1], dtype=np.int8), 4)
        reference = np.tile(np.asarray([0.9, 0.8, 0.2, 0.1]), 4)
        candidate = np.tile(np.asarray([0.7, 0.6, 0.3, 0.2]), 4)
        users = np.repeat(["a", "b", "c", "d"], 4)
        row_ids = np.arange(len(y))
        permutation = np.asarray([15, 3, 8, 0, 12, 4, 9, 1, 13, 6, 2, 10, 5, 14, 7, 11])
        first = paired_learner_cluster_bootstrap_differences(
            y, reference, candidate, users,
            reference_row_ids=row_ids,
            candidate_row_ids=row_ids.copy(),
            n_resamples=160,
            seed=53,
        )
        second = paired_learner_cluster_bootstrap_differences(
            y[permutation],
            reference[permutation],
            candidate[permutation],
            users[permutation],
            reference_row_ids=row_ids[permutation],
            candidate_row_ids=row_ids[permutation].copy(),
            n_resamples=160,
            seed=53,
        )
        for metric in first["point_difference"]:
            self.assertAlmostEqual(
                first["point_difference"][metric],
                second["point_difference"][metric],
                places=12,
            )
        for metric, interval in first["confidence_intervals"].items():
            other = second["confidence_intervals"][metric]
            self.assertEqual(interval["valid_resamples"], other["valid_resamples"])
            self.assertAlmostEqual(interval["lower"], other["lower"], places=12)
            self.assertAlmostEqual(interval["upper"], other["upper"], places=12)

    def test_identical_predictions_have_zero_paired_difference_and_interval(self):
        y = np.tile(np.asarray([0, 1, 0, 1], dtype=np.int8), 4)
        predictions = np.tile(np.asarray([0.1, 0.9, 0.2, 0.8]), 4)
        users = np.repeat(["a", "b", "c", "d"], 4)
        row_ids = np.arange(len(y))
        result = paired_learner_cluster_bootstrap_differences(
            y,
            predictions,
            predictions.copy(),
            users,
            reference_row_ids=row_ids,
            candidate_row_ids=row_ids.copy(),
            n_resamples=160,
            seed=61,
        )
        for value in result["point_difference"].values():
            self.assertAlmostEqual(value, 0.0, places=12)
        for interval in result["confidence_intervals"].values():
            self.assertEqual(interval["valid_resamples"], 160)
            self.assertAlmostEqual(interval["lower"], 0.0, places=12)
            self.assertAlmostEqual(interval["upper"], 0.0, places=12)

    def test_paired_cluster_bootstrap_rejects_unaligned_rows(self):
        y = np.tile(np.asarray([0, 1, 0, 1], dtype=np.int8), 2)
        reference = np.linspace(0.1, 0.9, len(y))
        candidate = 1.0 - reference
        users = np.repeat(["a", "b"], 4)
        with self.assertRaisesRegex(ValueError, "identical row IDs"):
            paired_learner_cluster_bootstrap_differences(
                y, reference, candidate, users,
                reference_row_ids=np.arange(len(y)),
                candidate_row_ids=np.arange(len(y))[::-1],
                n_resamples=20,
            )
        with self.assertRaisesRegex(ValueError, "equal non-zero lengths"):
            paired_learner_cluster_bootstrap_differences(
                y, reference[:-1], candidate, users,
                reference_row_ids=np.arange(len(y)),
                candidate_row_ids=np.arange(len(y)),
                n_resamples=20,
            )
        with self.assertRaisesRegex(ValueError, "explicit row IDs"):
            paired_learner_cluster_bootstrap_differences(
                y, reference, candidate, users, n_resamples=20
            )
        duplicate_ids = np.asarray([0, 0, 1, 2, 3, 4, 5, 6])
        with self.assertRaisesRegex(ValueError, "must be unique"):
            paired_learner_cluster_bootstrap_differences(
                y,
                reference,
                candidate,
                users,
                reference_row_ids=duplicate_ids,
                candidate_row_ids=duplicate_ids.copy(),
                n_resamples=20,
            )
        missing_ids = np.asarray([0, 1, 2, 3, 4, 5, 6, None], dtype=object)
        with self.assertRaisesRegex(ValueError, "missing values"):
            paired_learner_cluster_bootstrap_differences(
                y,
                reference,
                candidate,
                users,
                reference_row_ids=missing_ids,
                candidate_row_ids=missing_ids.copy(),
                n_resamples=20,
            )

        single_class_y = np.zeros(8, dtype=np.int8)
        single_class_users = np.repeat(["a", "b"], 4)
        with self.assertRaisesRegex(ValueError, "at least one learner with both outcome classes"):
            paired_learner_cluster_bootstrap_differences(
                single_class_y,
                np.linspace(0.1, 0.8, 8),
                np.linspace(0.2, 0.9, 8),
                single_class_users,
                reference_row_ids=np.arange(8),
                candidate_row_ids=np.arange(8),
                n_resamples=20,
            )

    def test_paired_cluster_bootstrap_rejects_duplicate_row_ids(self):
        y = np.tile(np.asarray([0, 1, 0, 1], dtype=np.int8), 2)
        reference = np.linspace(0.1, 0.9, len(y))
        candidate = 1.0 - reference
        users = np.repeat(["a", "b"], 4)
        duplicate_ids = np.asarray([0, 0, 2, 3, 4, 5, 6, 7])
        with self.assertRaisesRegex(ValueError, "unique within each model"):
            paired_learner_cluster_bootstrap_differences(
                y, reference, candidate, users,
                reference_row_ids=duplicate_ids,
                candidate_row_ids=duplicate_ids.copy(),
                n_resamples=20,
            )

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "probabilities"):
            learner_cluster_bootstrap_metrics(
                self.y, np.full(len(self.y), 1.2), self.users, n_resamples=10
            )
        with self.assertRaisesRegex(ValueError, "missing"):
            users = self.users.astype(object)
            users[0] = None
            learner_cluster_bootstrap_metrics(
                self.y, self.p, users, n_resamples=10
            )
        with self.assertRaisesRegex(ValueError, "at least two learners"):
            learner_cluster_bootstrap_metrics(
                self.y[:4], self.p[:4], self.users[:4], n_resamples=10
            )


if __name__ == "__main__":
    unittest.main()
