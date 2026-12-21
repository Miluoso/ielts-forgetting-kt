from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import add_causal_temporal_features


class CausalTemporalFeatureTests(unittest.TestCase):
    def setUp(self):
        self.events = pd.DataFrame(
            {
                "event_id": ["a1", "a2", "b1", "a3", "a4", "b2"],
                "user_id": ["alice", "alice", "bob", "alice", "alice", "bob"],
                "item_id": ["x", "x", "x", "x", "y", "x"],
                "event_ts": [100.0, 100.0, 100.0, 200.0, 200.0, 200.0],
                "outcome": [1, 0, 0, 1, 1, 0],
            },
            index=[10, 11, 20, 12, 13, 21],
        )

    def test_same_timestamp_ties_are_excluded_from_every_history_level(self):
        result = add_causal_temporal_features(self.events)
        tied = result[result["event_ts"] == 100.0]
        for column in (
            "global_events_before", "item_events_before",
            "user_events_before", "user_item_events_before",
        ):
            self.assertEqual(tied[column].tolist(), [0, 0, 0], column)
        for column in (
            "global_success_rate_before", "item_success_rate_before",
            "user_success_rate_before", "user_item_success_rate_before",
        ):
            np.testing.assert_allclose(tied[column].to_numpy(), [0.5, 0.5, 0.5])
        self.assertEqual(tied["user_item_gap_days_before"].tolist(), [-1.0] * 3)
        self.assertEqual(tied.index.tolist(), [10, 11, 20])

    def test_later_timestamp_uses_only_strictly_earlier_events(self):
        result = add_causal_temporal_features(self.events)
        later = result[result["event_ts"] == 200.0]
        self.assertEqual(later["global_events_before"].tolist(), [3, 3, 3])
        np.testing.assert_allclose(
            later["global_success_rate_before"].to_numpy(), [1 / 3] * 3
        )
        self.assertEqual(later.loc[12, "item_events_before"], 3)
        self.assertEqual(later.loc[21, "item_events_before"], 3)
        self.assertEqual(later.loc[13, "item_events_before"], 0)
        self.assertAlmostEqual(later.loc[13, "item_success_rate_before"], 1 / 3)
        self.assertEqual(later["user_events_before"].tolist(), [2, 2, 1])
        self.assertEqual(later.loc[12, "user_item_events_before"], 2)
        self.assertAlmostEqual(later.loc[12, "user_item_gap_days_before"], 100 / 86400)

    def test_changing_current_or_future_labels_cannot_change_past_features(self):
        original = add_causal_temporal_features(self.events)
        changed = self.events.copy(deep=True)
        mask = changed["event_ts"] >= 200.0
        changed.loc[mask, "outcome"] = 1 - changed.loc[mask, "outcome"]
        recomputed = add_causal_temporal_features(changed)
        columns = [c for c in original.columns if c.endswith("_before")]
        earlier_index = original.index[original["event_ts"] <= 200.0]
        pd.testing.assert_frame_equal(
            original.loc[earlier_index, columns],
            recomputed.loc[earlier_index, columns],
            check_dtype=False, check_exact=False, atol=1e-7,
        )

    def test_results_are_invariant_to_input_row_order_and_preserve_index(self):
        original = add_causal_temporal_features(self.events)
        shuffled = self.events.sample(frac=1.0, random_state=7)
        reordered = add_causal_temporal_features(shuffled)
        self.assertEqual(reordered.index.tolist(), shuffled.index.tolist())
        columns = [c for c in original.columns if c.endswith("_before")]
        left = original.set_index("event_id")[columns].sort_index()
        right = reordered.set_index("event_id")[columns].sort_index()
        pd.testing.assert_frame_equal(
            left, right, check_dtype=False, check_exact=False, atol=1e-7,
        )

    def test_windows_include_lower_boundary_and_exclude_timestamp_ties(self):
        events = pd.DataFrame(
            {
                "user_id": ["u"] * 5,
                "item_id": ["x"] * 5,
                "event_ts": [100.0, 86500.0, 86500.0, 172900.0, 172900.0],
                "outcome": [1, 0, 1, 0, 1],
            },
            index=[1, 2, 3, 4, 5],
        )
        result = add_causal_temporal_features(events)
        at_one_day = result.loc[[2, 3]]
        self.assertEqual(at_one_day["user_item_reps_1d_before"].tolist(), [1, 1])
        self.assertEqual(
            at_one_day["user_item_success_rate_1d_before"].tolist(), [1.0, 1.0]
        )
        at_two_days = result.loc[[4, 5]]
        self.assertEqual(at_two_days["user_item_reps_1d_before"].tolist(), [2, 2])
        self.assertEqual(
            at_two_days["user_item_success_rate_1d_before"].tolist(), [0.5, 0.5]
        )
        self.assertEqual(at_two_days["user_item_reps_7d_before"].tolist(), [3, 3])
        self.assertAlmostEqual(
            at_two_days["user_item_success_rate_7d_before"].iloc[0], 2 / 3
        )

    def test_new_user_and_item_fall_back_to_past_global_prior(self):
        events = pd.DataFrame(
            {
                "user_id": ["old-user", "new-user"],
                "item_id": ["known-item", "unseen-item"],
                "event_ts": [100.0, 200.0],
                "outcome": [1, 0],
            }
        )
        row = add_causal_temporal_features(events).iloc[1]
        self.assertEqual(row["global_events_before"], 1)
        self.assertEqual(row["item_events_before"], 0)
        self.assertEqual(row["user_events_before"], 0)
        self.assertEqual(row["user_item_events_before"], 0)
        self.assertAlmostEqual(row["global_success_rate_before"], 1.0)
        self.assertAlmostEqual(row["item_success_rate_before"], 1.0)
        self.assertAlmostEqual(row["user_success_rate_before"], 1.0)
        self.assertAlmostEqual(row["user_item_success_rate_before"], 1.0)

    def test_invalid_inputs_and_output_collisions_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing required"):
            add_causal_temporal_features(self.events.drop(columns=["event_ts"]))
        with self.assertRaisesRegex(ValueError, "missing values"):
            add_causal_temporal_features(
                self.events.assign(user_id=["alice", None, "bob", "alice", "alice", "bob"])
            )
        with self.assertRaisesRegex(ValueError, "finite positive"):
            add_causal_temporal_features(
                self.events.assign(event_ts=[100, 100, 100, np.nan, 200, 200])
            )
        with self.assertRaisesRegex(ValueError, "binary labels"):
            add_causal_temporal_features(
                self.events.assign(outcome=[1, 0, 0, 2, 1, 0])
            )
        with self.assertRaisesRegex(ValueError, "non-negative"):
            add_causal_temporal_features(self.events, prior_strength=-1)
        with self.assertRaisesRegex(ValueError, "unique"):
            add_causal_temporal_features(self.events, windows_days=(1, 1))
        with self.assertRaisesRegex(ValueError, "already exist"):
            add_causal_temporal_features(
                self.events.assign(global_events_before=0)
            )


if __name__ == "__main__":
    unittest.main()
