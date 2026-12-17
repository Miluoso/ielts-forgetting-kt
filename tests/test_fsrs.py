from __future__ import annotations

import math
import unittest

from server.fsrs import R, S_MAX, S_MIN, W, forget_s, interval, same_day_s, step


class FSRSTests(unittest.TestCase):
    def test_nineteen_fixed_weights(self):
        self.assertEqual(len(W), 19)

    def test_retrievability_anchors(self):
        self.assertAlmostEqual(R(0, 1.0), 1.0, places=12)
        self.assertAlmostEqual(R(1.0, 1.0), 0.9, places=12)
        self.assertEqual(R(1.0, 0.0), 0.0)

    def test_retrievability_is_monotone(self):
        values = [R(t, 3.0) for t in (0, 1, 3, 10, 30, 100)]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in values))

    def test_negative_elapsed_time_is_clamped(self):
        self.assertAlmostEqual(R(-5, 2.0), 1.0, places=12)

    def test_interval_is_bounded(self):
        self.assertGreaterEqual(interval(0.01), 1)
        self.assertLessEqual(interval(1_000_000), 36_500)

    def test_step_initializes_and_updates_valid_state(self):
        state = step(None, 3)
        self.assertGreater(state["s"], 0)
        self.assertGreaterEqual(state["d"], 1)
        self.assertLessEqual(state["d"], 10)
        self.assertGreaterEqual(state["iv"], 1)
        updated = step(state, 2, t=1.0)
        self.assertGreater(updated["s"], 0)
        self.assertGreaterEqual(updated["d"], 1)
        self.assertLessEqual(updated["d"], 10)


    def test_subday_review_uses_fsrs5_short_term_formula(self):
        state = step(None, 3)
        expected_s = state["s"] * math.exp(W[17] * (2 - 3 + W[18]))
        updated = step(state, 2, t=0.5)
        self.assertAlmostEqual(updated["s"], expected_s, places=12)
        self.assertAlmostEqual(updated["r"], R(0.5, state["s"]), places=12)

    def test_same_day_formula_is_capped(self):
        updated = same_day_s(S_MAX, 4)
        self.assertLessEqual(updated, S_MAX)
        self.assertGreater(updated, 0)


    def test_post_lapse_stability_uses_fsrs5_short_term_cap(self):
        state = step(None, 3)
        elapsed = 5.0
        retrievability = R(elapsed, state["s"])
        raw = (
            W[11] * state["d"] ** (-W[12])
            * ((state["s"] + 1) ** W[13] - 1)
            * math.exp(W[14] * (1 - retrievability))
        )
        short_term_cap = state["s"] * math.exp(-W[17] * W[18])
        expected = min(S_MAX, max(S_MIN, min(short_term_cap, raw)))
        self.assertAlmostEqual(
            forget_s(state["d"], state["s"], retrievability),
            expected,
            places=12,
        )
        updated = step(state, 1, t=elapsed)
        self.assertAlmostEqual(updated["s"], expected, places=12)
        self.assertLessEqual(updated["s"], short_term_cap)

    def test_review_r_is_retrievability_before_the_update(self):
        state = step(None, 3)
        updated = step(state, 3, t=1.25)
        self.assertAlmostEqual(updated["r"], R(1.25, state["s"]), places=12)


if __name__ == "__main__":
    unittest.main()
