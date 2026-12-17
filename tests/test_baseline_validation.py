from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import add_item_target_encoding, encode_with_unknown, sequence_window_slices
from metrics import within_user_auc_metrics
from loaders import duolingo_session_labels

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


    def test_unseen_items_get_a_dedicated_unknown_id(self):
        ids = encode_with_unknown(pd.Series(["known-a", "new-item", "known-b"]),
                                  {"known-a": 0, "known-b": 1})
        self.assertEqual(ids.tolist(), [0, 2, 1])
        self.assertNotEqual(ids[1], 0)

    def test_overlapping_sequence_windows_predict_each_event_once(self):
        for length, max_len, stride in (
            (310, 150, 75),
            (151, 150, 149),
            (156, 150, 149),
            (500, 150, 50),
        ):
            windows = sequence_window_slices(
                length, max_len=max_len, stride=stride, min_len=10
            )
            targets = []
            for start, end, target_start in windows:
                targets.extend(range(start + target_start, end))
            self.assertEqual(targets, list(range(1, length)), (length, windows))
            self.assertEqual(len(targets), len(set(targets)), (length, windows))

    def test_sequence_window_parameters_are_validated(self):
        with self.assertRaisesRegex(ValueError, "stride"):
            sequence_window_slices(100, max_len=50, stride=60, min_len=10)

    def test_max_stride_keeps_one_context_token_and_all_targets(self):
        windows = sequence_window_slices(111, max_len=50, stride=50, min_len=10)
        targets = []
        for start, end, target_start in windows:
            targets.extend(range(start + target_start, end))
        self.assertEqual(targets, list(range(1, 111)))
        self.assertEqual(len(targets), len(set(targets)))

    def test_akt_training_selects_on_validation_and_tests_only_after_restore(self):
        script = (ROOT / "scripts" / "20_akt_duolingo.py").read_text(encoding="utf-8")
        loop_start = script.index("for ep in range(1, args.epochs + 1):")
        loop_end = script.index("if best_state is None:", loop_start)
        loop = script[loop_start:loop_end]
        test_call = script.index("model, te_seqs, n_skills", loop_end)
        restore = script.index("model.load_state_dict(best_state)")
        self.assertIn("predict(\n            model, va_seqs", loop)
        self.assertIn('if val_metrics["auc"] > best["auc"]:', loop)
        self.assertNotIn("te_seqs", loop)
        self.assertLess(restore, test_call)
        self.assertEqual(script.count("model, te_seqs, n_skills"), 1)

    def test_akt_uses_separate_unknown_and_padding_skill_ids(self):
        model = (ROOT / "src" / "akt_model.py").read_text(encoding="utf-8")
        self.assertIn("n_skills + 2, d, padding_idx=n_skills + 1", model)
        self.assertIn("skill = torch.full((B, L), n_skills + 1", model)


    def test_duolingo_target_is_perfect_session_not_single_recall(self):
        outcome, partial, rating = duolingo_session_labels(
            [0.0, 0.5, 0.9, 0.9995, 1.0]
        )
        self.assertEqual(outcome.tolist(), [0, 0, 0, 1, 1])
        self.assertEqual(partial.tolist(), [0, 1, 1, 0, 0])
        self.assertEqual(rating.tolist(), [1, 2, 2, 3, 3])

    def test_duolingo_session_labels_reject_invalid_values(self):
        for values in ([float("nan")], [float("inf")], [-0.01], [1.01], [[0.5]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                duolingo_session_labels(values)

    def test_within_user_auc_reports_pair_weighted_and_learner_macro(self):
        y = [1, 1, 1, 0, 0, 0, 1, 0, 1, 1]
        p = [0.1, 0.2, 0.3, 0.8, 0.9, 1.0, 0.9, 0.1, 0.8, 0.7]
        users = ["heavy"] * 6 + ["light"] * 2 + ["single"] * 2
        result = within_user_auc_metrics(y, p, users)
        self.assertAlmostEqual(result["pair_weighted"], 0.1, places=12)
        self.assertAlmostEqual(result["learner_macro"], 0.5, places=12)
        self.assertEqual(result["n_learners"], 2)
        self.assertEqual(result["n_pairs"], 10)

    def test_within_user_auc_excludes_single_class_learners(self):
        result = within_user_auc_metrics(
            [1, 0, 1, 1], [0.9, 0.1, 0.2, 0.3], ["eligible", "eligible", "single", "single"]
        )
        self.assertEqual(result["n_learners"], 1)
        self.assertEqual(result["n_pairs"], 1)
        self.assertAlmostEqual(result["pair_weighted"], 1.0)
        self.assertAlmostEqual(result["learner_macro"], 1.0)

    def test_akt_result_metadata_names_both_within_user_weightings(self):
        script = (ROOT / "scripts" / "20_akt_duolingo.py").read_text(encoding="utf-8")
        self.assertIn('"within_user_auc_pair_weighted"', script)
        self.assertIn('"within_user_auc_macro"', script)
        self.assertIn('"within_user_auc_definition"', script)


if __name__ == "__main__":
    unittest.main()
