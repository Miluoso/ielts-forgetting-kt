from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import add_item_target_encoding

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



    def test_item_target_encoding_uses_training_partition_only(self):
        train = pd.DataFrame({
            "user_id": ["train-a", "train-b", "train-a"],
            "item_id": [10, 10, 20],
            "outcome": [1, 0, 1],
        })
        test = pd.DataFrame({
            "user_id": ["unseen-user", "unseen-user", "another-user"],
            "item_id": [10, 10, 99],
            "outcome": [0, 1, 0],
        })
        _, encoded = add_item_target_encoding(train.copy(), test.copy())
        expected_global = 2 / 3
        expected_item_10 = (0.5 * 2 + expected_global * 20) / 22
        self.assertAlmostEqual(encoded.loc[0, "item_rate"], expected_item_10)
        self.assertAlmostEqual(encoded.loc[1, "item_rate"], expected_item_10)
        self.assertAlmostEqual(encoded.loc[2, "item_rate"], expected_global)
        self.assertNotIn("user_rate", encoded.columns)

    def test_item_target_encoding_is_invariant_to_test_labels(self):
        train = pd.DataFrame({"item_id": [1, 1, 2], "outcome": [1, 0, 1]})
        test_a = pd.DataFrame({"item_id": [1, 2], "outcome": [0, 0]})
        test_b = pd.DataFrame({"item_id": [1, 2], "outcome": [1, 1]})
        _, encoded_a = add_item_target_encoding(train.copy(), test_a)
        _, encoded_b = add_item_target_encoding(train.copy(), test_b)
        self.assertEqual(
            encoded_a["item_rate"].tolist(),
            encoded_b["item_rate"].tolist(),
        )


if __name__ == "__main__":
    unittest.main()
