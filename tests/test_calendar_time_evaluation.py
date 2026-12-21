from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import prepare_calendar_time_evaluation


class CalendarTimeEvaluationPreparationTests(unittest.TestCase):
    def setUp(self):
        self.events = pd.DataFrame(
            {
                "event_id": [
                    "train-a", "train-b",
                    "val-known-a", "val-new-a", "val-new-b", "val-known-b",
                    "test-known-a", "test-known-new", "test-new",
                    "eve-first-contact", "eve-test-review",
                ],
                "user_id": [
                    "alice", "bob",
                    "alice", "carol", "carol", "bob",
                    "alice", "carol", "dave",
                    "eve", "eve",
                ],
                "item_id": ["x", "y", "x", "x", "z", "y", "x", "z", "x", "w", "w"],
                "event_ts": [100, 150, 200, 220, 250, 300, 350, 360, 370, 150, 400],
                "outcome": [1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0],
            },
            index=[10, 20, 11, 31, 32, 21, 12, 33, 41, 51, 52],
        )

    def test_three_way_boundaries_and_cohorts_are_distinct(self):
        result = prepare_calendar_time_evaluation(
            self.events, validation_cutoff_unix_seconds=200,
            test_cutoff_unix_seconds=350,
        )
        self.assertEqual(
            result["train"]["event_id"].tolist(), ["train-a", "train-b", "eve-first-contact"]
        )
        self.assertEqual(
            result["validation"]["event_id"].tolist(),
            ["val-known-a", "val-new-a", "val-new-b", "val-known-b"],
        )
        self.assertEqual(
            result["test"]["event_id"].tolist(),
            ["test-known-a", "test-known-new", "test-new", "eve-test-review"],
        )
        self.assertEqual(set(result["validation_known_users"]["user_id"]), {"alice", "bob"})
        self.assertEqual(set(result["validation_unseen_users"]["user_id"]), {"carol"})
        # Carol first appears in validation and is therefore known by the test cutoff.
        self.assertEqual(
            set(result["test_known_users"]["user_id"]), {"alice", "carol", "eve"}
        )
        self.assertEqual(set(result["test_unseen_users"]["user_id"]), {"dave"})
        # Under the default full-history population, Eve's first contact is
        # retained in train and makes Eve known by the final-test cutoff.
        self.assertIn("eve-test-review", result["test_known_users"]["event_id"].tolist())

        manifest = result["manifest"]
        self.assertEqual(manifest["protocol"], "calendar_time_prequential_v1")
        self.assertEqual(manifest["validation_cutoff_unix_seconds"], 200.0)
        self.assertEqual(manifest["test_cutoff_unix_seconds"], 350.0)
        self.assertEqual(manifest["partitions"]["train"]["event_rows"], 3)
        self.assertEqual(manifest["partitions"]["validation"]["event_rows"], 4)
        self.assertEqual(manifest["partitions"]["test"]["event_rows"], 4)
        self.assertEqual(
            manifest["partitions"]["validation"]["event_rows"],
            manifest["partitions"]["validation_known_users"]["event_rows"]
            + manifest["partitions"]["validation_unseen_users"]["event_rows"],
        )
        self.assertEqual(
            manifest["partitions"]["test"]["event_rows"],
            manifest["partitions"]["test_known_users"]["event_rows"]
            + manifest["partitions"]["test_unseen_users"]["event_rows"],
        )
        self.assertEqual(len(manifest["partitions"]["train"]["row_sha256"]), 64)
        self.assertEqual(len(manifest["partitions"]["test"]["learner_set_sha256"]), 64)

    def test_hashes_are_row_order_invariant_but_detect_label_changes(self):
        original = prepare_calendar_time_evaluation(self.events, 200, 350)
        shuffled = self.events.sample(frac=1.0, random_state=19)
        reordered = prepare_calendar_time_evaluation(shuffled, 200, 350)
        self.assertEqual(
            original["manifest"]["partitions"]["input"]["row_sha256"],
            reordered["manifest"]["partitions"]["input"]["row_sha256"],
        )
        for partition in ("train", "validation", "test"):
            self.assertEqual(
                original["manifest"]["partitions"][partition]["row_sha256"],
                reordered["manifest"]["partitions"][partition]["row_sha256"],
            )

        changed = self.events.copy(deep=True)
        changed.loc[10, "outcome"] = 0
        mutated = prepare_calendar_time_evaluation(changed, 200, 350)
        self.assertNotEqual(
            original["manifest"]["partitions"]["input"]["row_sha256"],
            mutated["manifest"]["partitions"]["input"]["row_sha256"],
        )

    def test_input_is_not_mutated_and_indexes_are_preserved(self):
        before = self.events.copy(deep=True)
        result = prepare_calendar_time_evaluation(self.events, 200, 350)
        pd.testing.assert_frame_equal(self.events, before)
        self.assertEqual(result["train"].index.tolist(), [10, 20, 51])
        self.assertEqual(result["validation"].index.tolist(), [11, 31, 32, 21])
        self.assertEqual(result["test"].index.tolist(), [12, 33, 41, 52])


    def test_evaluation_mask_filters_targets_after_full_history_features(self):
        events = pd.DataFrame(
            {
                "user_id": ["alice", "alice", "alice", "bob", "alice", "bob", "carol"],
                "item_id": ["x", "x", "x", "x", "x", "x", "x"],
                "event_ts": [100, 150, 200, 220, 300, 350, 370],
                "outcome": [1, 0, 1, 0, 0, 1, 0],
                "modelable": [False, True, True, True, True, True, True],
            },
            index=[1, 2, 3, 4, 5, 6, 7],
        )
        result = prepare_calendar_time_evaluation(
            events, 200, 300, evaluation_mask=events["modelable"]
        )
        self.assertEqual(result["manifest"]["partitions"]["history_input"]["event_rows"], 7)
        self.assertEqual(result["manifest"]["partitions"]["input"]["event_rows"], 6)
        self.assertEqual(result["manifest"]["evaluation_population_rows"], 6)
        self.assertEqual(result["manifest"]["history_input_rows"], 7)
        self.assertEqual(result["train"].index.tolist(), [2])
        self.assertEqual(result["validation"].index.tolist(), [3, 4])
        self.assertEqual(result["test"].index.tolist(), [5, 6, 7])
        self.assertEqual(result["train"].loc[2, "item_events_before"], 1)
        self.assertEqual(result["validation"].loc[3, "item_events_before"], 2)

    def test_test_end_cutoff_bounds_final_test_but_keeps_full_causal_history(self):
        result = prepare_calendar_time_evaluation(
            self.events, 200, 350, test_end_cutoff_unix_seconds=365,
        )
        self.assertEqual(result["test"]["event_id"].tolist(), [
            "test-known-a", "test-known-new",
        ])
        self.assertEqual(result["manifest"]["partitions"]["history_input"]["event_rows"], 11)
        self.assertEqual(result["manifest"]["partitions"]["test"]["event_rows"], 2)
        self.assertEqual(result["manifest"]["test_end_cutoff_unix_seconds"], 365.0)
        self.assertEqual(
            result["manifest"]["evaluation_population_filter"],
            "all_history_events+before_test_end_cutoff",
        )

    def test_test_end_cutoff_must_follow_test_cutoff(self):
        for end in (350, 349, 0, float("nan"), float("inf"), True):
            with self.subTest(end=end):
                with self.assertRaises(ValueError):
                    prepare_calendar_time_evaluation(
                        self.events, 200, 350,
                        test_end_cutoff_unix_seconds=end,
                    )

    def test_evaluation_mask_requires_booleans_and_matching_index(self):
        events = self.events.copy()
        with self.assertRaisesRegex(ValueError, "boolean"):
            prepare_calendar_time_evaluation(
                events, 200, 350, evaluation_mask=np.ones(len(events), dtype=int)
            )
        with self.assertRaisesRegex(ValueError, "index must match"):
            prepare_calendar_time_evaluation(
                events, 200, 350,
                evaluation_mask=pd.Series(
                    [True] * len(events), index=range(100, 100 + len(events))
                ),
            )


    def test_review_target_filter_uses_strict_prior_same_timestamp_history(self):
        events = pd.DataFrame(
            {
                "user_id": ["alice"] * 6,
                "item_id": ["x"] * 6,
                "event_ts": [50, 75, 100, 100, 110, 120],
                "elapsed_days": [-1, 0.2, 0.2, 0.2, 0.1, 0.1],
                "outcome": [1, 0, 1, 0, 1, 0],
            },
            index=[1, 2, 3, 4, 5, 6],
        )
        result = prepare_calendar_time_evaluation(
            events, 100, 110, require_prior_user_item_event=True
        )
        # First contact at t=50 is not a prediction target; all later review
        # events are eligible, including both tied t=100 rows.
        self.assertEqual(result["manifest"]["partitions"]["input"]["event_rows"], 5)
        self.assertEqual(result["train"].index.tolist(), [2])
        self.assertEqual(result["validation"].index.tolist(), [3, 4])
        self.assertEqual(result["test"].index.tolist(), [5, 6])
        # The two t=100 events both see exactly the same pre-timestamp history.
        self.assertEqual(
            result["validation"]["user_item_events_before"].tolist(), [2, 2]
        )
        self.assertEqual(
            result["manifest"]["evaluation_population_filter"],
            "strict_prior_same_user_item_timestamp_and_nonnegative_elapsed_days",
        )

    def test_invalid_or_non_increasing_cutoffs_are_rejected(self):
        for validation_cutoff, test_cutoff in (
            (350, 200), (200, 200), (float("nan"), 350), (200, float("inf")),
            (True, 350), (0, 350),
        ):
            with self.subTest(validation=validation_cutoff, test=test_cutoff):
                with self.assertRaises(ValueError):
                    prepare_calendar_time_evaluation(
                        self.events, validation_cutoff, test_cutoff
                    )


if __name__ == "__main__":
    unittest.main()
