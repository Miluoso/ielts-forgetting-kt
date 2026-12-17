from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import split_by_calendar_time


class CalendarTimeSplitTests(unittest.TestCase):
    def setUp(self):
        self.events = pd.DataFrame(
            {
                "user_id": ["alice", "alice", "alice", "bob", "bob", "carol"],
                "item_id": ["a", "b", "a", "a", "b", "c"],
                "event_ts": [100.0, 150.0, 250.0, 110.0, 220.0, 210.0],
                "outcome": [1, 0, 1, 0, 1, 1],
            },
            index=[11, 12, 13, 21, 22, 31],
        )

    def test_cutoff_separates_calendar_time_and_user_cohorts(self):
        result = split_by_calendar_time(self.events, 200.0)
        train = result["train"]
        known = result["future_known_users"]
        unseen = result["future_unseen_users"]
        manifest = result["manifest"]

        self.assertEqual(train.index.tolist(), [11, 12, 21])
        self.assertEqual(known.index.tolist(), [13, 22])
        self.assertEqual(unseen.index.tolist(), [31])
        self.assertEqual(set(known["user_id"]), {"alice", "bob"})
        self.assertEqual(set(unseen["user_id"]), {"carol"})
        self.assertTrue((train["event_ts"] < 200.0).all())
        self.assertTrue((known["event_ts"] >= 200.0).all())
        self.assertTrue((unseen["event_ts"] >= 200.0).all())
        self.assertTrue(set(unseen["user_id"]).isdisjoint(set(train["user_id"])))
        self.assertFalse(set(known["user_id"]).isdisjoint(set(train["user_id"])))
        self.assertEqual(manifest["train_rows"], 3)
        self.assertEqual(manifest["future_rows"], 3)
        self.assertEqual(manifest["future_known_rows"] + manifest["future_unseen_rows"], 3)
        self.assertEqual(manifest["train_max_event_ts"], 150.0)
        self.assertEqual(manifest["future_min_event_ts"], 210.0)
        self.assertTrue(manifest["cutoff_utc"].endswith("+00:00"))

    def test_split_preserves_original_rows_and_does_not_mutate_input(self):
        before = self.events.copy(deep=True)
        result = split_by_calendar_time(self.events, 200.0)
        self.assertTrue(self.events.equals(before))
        assigned_rows = (
            result["train"].index.tolist()
            + result["future_known_users"].index.tolist()
            + result["future_unseen_users"].index.tolist()
        )
        self.assertEqual(sorted(assigned_rows), sorted(self.events.index.tolist()))

    def test_invalid_cutoffs_and_missing_absolute_timestamps_are_rejected(self):
        for cutoff in (float("nan"), float("inf"), 0.0, -1.0, True, "not-a-date"):
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                split_by_calendar_time(self.events, cutoff)
        with self.assertRaisesRegex(ValueError, "event_ts"):
            split_by_calendar_time(self.events.drop(columns=["event_ts"]), 200.0)

    def test_missing_users_and_non_finite_times_are_rejected(self):
        missing_user = self.events.copy()
        missing_user.loc[11, "user_id"] = None
        with self.assertRaisesRegex(ValueError, "user_id"):
            split_by_calendar_time(missing_user, 200.0)

        invalid_time = self.events.copy()
        invalid_time.loc[11, "event_ts"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite positive"):
            split_by_calendar_time(invalid_time, 200.0)

    def test_empty_time_partition_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no training events"):
            split_by_calendar_time(self.events, 50.0)
        with self.assertRaisesRegex(ValueError, "no future events"):
            split_by_calendar_time(self.events, 300.0)


if __name__ == "__main__":
    unittest.main()
