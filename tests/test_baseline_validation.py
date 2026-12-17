from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("baseline_module", ROOT / "scripts" / "03_baseline.py")
baseline = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(baseline)


def make_frame(users, labels):
    frame = pd.DataFrame({
        "user_id": users,
        "item_id": [10 + i for i in range(len(users))],
        "outcome": labels,
    })
    for name in baseline.GBDT_FEATURES:
        if name not in frame:
            frame[name] = 0.25
    return frame


class BaselineValidationTests(unittest.TestCase):
    def test_disjoint_user_splits_are_accepted(self):
        train = make_frame(["u1", "u2"], [0, 1])
        test = make_frame(["u3", "u4"], [1, 0])
        baseline.validate_splits(train, test)

    def test_overlapping_users_are_rejected(self):
        train = make_frame(["u1", "u2"], [0, 1])
        test = make_frame(["u2", "u3"], [1, 0])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            baseline.validate_splits(train, test)

    def test_missing_model_features_are_rejected(self):
        train = make_frame(["u1", "u2"], [0, 1]).drop(columns=["log_gap"])
        test = make_frame(["u3", "u4"], [0, 1])
        with self.assertRaisesRegex(ValueError, "missing columns"):
            baseline.validate_splits(train, test)

    def test_single_class_split_is_rejected(self):
        train = make_frame(["u1", "u2"], [0, 1])
        test = make_frame(["u3", "u4"], [1, 1])
        with self.assertRaisesRegex(ValueError, "both binary labels"):
            baseline.validate_splits(train, test)


if __name__ == "__main__":
    unittest.main()
