from __future__ import annotations

import unittest

from server.fsrs import R, W, interval, step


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


if __name__ == "__main__":
    unittest.main()
