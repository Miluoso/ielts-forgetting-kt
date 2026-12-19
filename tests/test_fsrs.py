from __future__ import annotations

import math
import unittest

from server.fsrs import R, S_MAX, S_MIN, W, forget_s, interval, same_day_s, step


# Fixed FSRS-5 reference weights from the published specification.
FSRS5_REFERENCE_WEIGHTS = (
    0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604,
    0.0046, 1.54575, 0.1192, 1.01925, 1.9395, 0.11, 0.29605,
    2.2698, 0.2315, 2.9898, 0.51655, 0.6621,
)


def fsrs5_reference_step(state, grade, elapsed):
    """Independent transcription of the published FSRS-5 equations.

    The product enables short-term updates and extends that branch to every
    elapsed interval shorter than one day; canonical FSRS-5 uses t == 0.
    """
    w = FSRS5_REFERENCE_WEIGHTS
    s_min, s_max = 0.01, 36500.0

    def clamp_s(value):
        return min(s_max, max(s_min, value))

    def clamp_d(value):
        return min(10.0, max(1.0, value))

    def initial_d(g):
        return clamp_d(w[4] - math.exp(w[5] * (g - 1)) + 1)

    def get_interval(stability):
        raw = (81.0 * stability / 19.0) * (pow(0.9, -2.0) - 1.0)
        return max(1, min(36500, int(math.floor(raw + 0.5))))

    if state is None or state.get("s") is None:
        stability = clamp_s(w[grade - 1])
        difficulty = initial_d(grade)
        return {"s": stability, "d": difficulty, "r": 1.0,
                "iv": get_interval(stability)}

    previous_s = float(state["s"])
    previous_d = float(state["d"])
    elapsed = max(0.0, float(elapsed))
    retrievability = pow(1.0 + (19.0 / 81.0) * elapsed / previous_s, -0.5)

    if elapsed < 1.0:
        stability = clamp_s(
            previous_s * math.exp(w[17] * (grade - 3 + w[18]))
        )
    elif grade == 1:
        raw = (
            w[11] * pow(previous_d, -w[12])
            * (pow(previous_s + 1.0, w[13]) - 1.0)
            * math.exp(w[14] * (1.0 - retrievability))
        )
        cap = previous_s * math.exp(-w[17] * w[18])
        stability = clamp_s(min(raw, cap))
    else:
        hard_factor = w[15] if grade == 2 else 1.0
        easy_factor = w[16] if grade == 4 else 1.0
        growth = (
            math.exp(w[8]) * (11.0 - previous_d)
            * pow(previous_s, -w[9])
            * (math.exp(w[10] * (1.0 - retrievability)) - 1.0)
            * hard_factor * easy_factor
        )
        stability = clamp_s(previous_s * (1.0 + growth))

    delta_d = -w[6] * (grade - 3)
    damped_d = previous_d + delta_d * ((10.0 - previous_d) / 9.0)
    difficulty = clamp_d(w[7] * initial_d(4) + (1.0 - w[7]) * damped_d)
    return {
        "s": stability,
        "d": difficulty,
        "r": retrievability,
        "iv": get_interval(stability),
    }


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

    def test_all_grades_match_independent_fsrs5_reference(self):
        self.assertEqual(tuple(W), FSRS5_REFERENCE_WEIGHTS)
        for initial_grade in (1, 2, 3, 4):
            expected_initial = fsrs5_reference_step(None, initial_grade, 0.0)
            actual_initial = step(None, initial_grade, t=0.0, cat_seed=0.0)
            for field in ("s", "d", "r"):
                self.assertAlmostEqual(
                    actual_initial[field], expected_initial[field], places=12,
                    msg=f"initial grade {initial_grade}: {field}",
                )
            self.assertEqual(actual_initial["iv"], expected_initial["iv"])

            for grade in (1, 2, 3, 4):
                for elapsed in (0.0, 0.5, 1.0, 5.0):
                    expected = fsrs5_reference_step(
                        expected_initial, grade, elapsed
                    )
                    actual = step(actual_initial, grade, t=elapsed, cat_seed=0.0)
                    for field in ("s", "d", "r"):
                        self.assertAlmostEqual(
                            actual[field], expected[field], places=11,
                            msg=(
                                f"initial={initial_grade}, grade={grade}, "
                                f"elapsed={elapsed}, field={field}"
                            ),
                        )
                    self.assertEqual(
                        actual["iv"], expected["iv"],
                        (initial_grade, grade, elapsed),
                    )

    def test_review_r_is_retrievability_before_the_update(self):
        state = step(None, 3)
        updated = step(state, 3, t=1.25)
        self.assertAlmostEqual(updated["r"], R(1.25, state["s"]), places=12)


if __name__ == "__main__":
    unittest.main()
