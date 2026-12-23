from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "trial_eval", ROOT / "scripts" / "73_trial_eval.py"
)
te = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(te)

DAY = 86_400_000


def ev(item, ts, event_type="grade", grade=1, feeds=1, payload="{}"):
    return {"item_id": item, "ts": ts, "event_type": event_type, "grade": grade,
            "feeds_fsrs": feeds, "payload": payload}


class TrialEvalTests(unittest.TestCase):
    def test_fnv1a_matches_browser_vectors(self):
        # 向量由 node 用 app.js 的 trialHash 计算
        cases = {
            "default|0|policy-trial-v1-2026": 1690709154,
            "default|1|policy-trial-v1-2026": 4255407763,
            "user-abc|123|policy-trial-v1-2026": 2031266985,
        }
        for text, expected in cases.items():
            self.assertEqual(te.fnv1a32(text), expected, text)
        self.assertEqual(te.arm_of("default", 0), "fixed")
        self.assertEqual(te.arm_of("default", 1), "fsrs")

    def test_trial_start_uses_last_on_event(self):
        rows = [ev(0, 100 * DAY, "trial", payload='{"state":"on"}', feeds=0),
                ev(0, 105 * DAY, "trial", payload='{"state":"off"}', feeds=0),
                ev(0, 110 * DAY, "trial", payload='{"state":"on"}', feeds=0)]
        self.assertEqual(te.trial_start(rows), 110 * DAY)
        self.assertIsNone(te.trial_start([ev(1, 1, "grade")]))

    def test_eligible_items_only_first_review_after_start(self):
        rows = [ev(1, 10, "grade"), ev(2, 200, "grade"), ev(3, 300, "grade"),
                ev(3, 400, "grade")]
        self.assertEqual(te.eligible_items(rows, 150), {2, 3})

    def test_probes_filtered_by_eligibility(self):
        rows = [ev(1, 10, "grade"), ev(2, 200, "grade"),
                ev(1, 500, "probe", grade=1, feeds=0, payload='{"g":1}'),
                ev(2, 600, "probe", grade=0, feeds=0, payload='{"g":0}')]
        probes = te.collect_probes(rows, {2})
        self.assertEqual(len(probes), 1)
        self.assertEqual(probes[0]["item_id"], 2)
        self.assertEqual(probes[0]["y"], 0)

    def test_wilson_bounds(self):
        lo, hi = te.wilson(8, 10)
        self.assertLess(lo, 0.8)
        self.assertGreater(hi, 0.8)
        self.assertEqual(te.wilson(0, 0), [0.0, 0.0])

    def test_permutation_separates_clear_difference(self):
        fixed = [1] * 30
        fsrs = [0] * 30
        self.assertLess(te.permutation_p(fixed, fsrs, resamples=200), 0.02)
        same = te.permutation_p([1, 0] * 15, [1, 0] * 15, resamples=200)
        self.assertGreater(same, 0.05)

    def test_decision_labels(self):
        a = {"n": 50, "recalled": 45, "rate": 0.9}
        b = {"n": 50, "recalled": 35, "rate": 0.7}
        self.assertEqual(te.decide(a, b, 0.2, 0.01, [0.05, 0.35]), "benefit")
        self.assertEqual(te.decide(a, b, 0.02, 0.4, [-0.05, 0.09], mde=25.0), "underpowered")
        self.assertEqual(te.decide(a, b, 0.02, 0.4, [-0.05, 0.09], mde=3.0), "no_difference_detected")
        self.assertEqual(te.decide({"n": 5, "rate": 0.8}, {"n": 5, "rate": 0.6}, 0.2, 0.5, [0, 0]), "insufficient")

    def test_mde_shrinks_with_sample_size(self):
        self.assertGreater(te.mde_pp(60, 0.8), 15.0)
        self.assertLess(te.mde_pp(1000, 0.8), 6.0)
        self.assertIsNone(te.mde_pp(0, 0.8))

    def test_probe_arm_prefers_payload_code(self):
        self.assertEqual(te.probe_arm({"arm": "f", "item_id": 1}, "default"), "fixed")
        self.assertEqual(te.probe_arm({"arm": "s", "item_id": 1}, "default"), "fsrs")
        self.assertEqual(te.probe_arm({"arm": None, "item_id": 0}, "default"), "fixed")

    def test_collect_probes_reads_word_counts(self):
        rows = [ev(2, 200, "grade"),
                ev(2, 600, "probe", grade=1, feeds=0,
                   payload='{"g":1,"h":2,"n":3,"k":"2610056c","a":"f"}')]
        probes = te.collect_probes(rows, {2})
        self.assertEqual(probes[0]["hits"], 2)
        self.assertEqual(probes[0]["total"], 3)
        self.assertEqual(probes[0]["arm"], "f")
        self.assertEqual(probes[0]["key"], "2610056c")


if __name__ == "__main__":
    unittest.main()
