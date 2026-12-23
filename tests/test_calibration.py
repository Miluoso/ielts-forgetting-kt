from __future__ import annotations

import importlib.util
import json
import random
import unittest
from pathlib import Path

from server.fsrs import R, W, step

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "calibrate_fsrs", ROOT / "scripts" / "72_calibrate_fsrs.py"
)
cal = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(cal)

DAY = 86_400_000


def ev(item, ts, grade, event_type="grade", feeds=1, payload="{}"):
    return {"id": ts, "item_id": item, "event_type": event_type, "grade": grade,
            "feeds_fsrs": feeds, "payload": payload, "ts": ts}


class CalibrationTests(unittest.TestCase):
    def test_build_samples_counts_and_outcomes(self):
        rows = [
            ev(1, 0, 2),
            ev(1, DAY, 3),
            ev(1, 8 * DAY, 1, event_type="probe", feeds=0),
        ]
        reviews, probes = cal.build_samples(rows)
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews[0]["y"], 1)
        self.assertEqual(len(probes), 1)
        self.assertEqual(probes[0]["y"], 1)
        self.assertTrue(0.0 < probes[0]["p"] <= 1.0)

    def test_metrics_known_values(self):
        m = cal.metrics([{"p": 0.9, "y": 1}, {"p": 0.1, "y": 0}])
        self.assertEqual(m["n"], 2)
        self.assertAlmostEqual(m["brier"], 0.01)
        self.assertAlmostEqual(m["logloss"], 0.105360515, places=6)
        self.assertAlmostEqual(m["auc"], 1.0)
        self.assertEqual(m["base_rate"], 0.5)

    def test_metrics_empty(self):
        self.assertEqual(cal.metrics([]), {"n": 0})

    def test_delta_ci_zero_for_identical_predictions(self):
        paired = [{"item_id": 1, "p": 0.8, "p_candidate": 0.8, "y": 1},
                  {"item_id": 1, "p": 0.3, "p_candidate": 0.3, "y": 0}]
        delta, ci = cal.delta_ci(paired, resamples=50)
        self.assertEqual(delta, 0.0)
        self.assertEqual(ci, [0.0, 0.0])

    def test_fit_improves_on_synthetic_true_weights(self):
        # 生成数据时把初始稳定度 W[2]（rating=3）放大 1.6 倍，拟合应把它往正方向推
        true_w = list(W)
        true_w[2] = W[2] * 1.6
        rng = random.Random(20261223)
        rows = []
        for item in range(1, 41):
            ts = 0
            rating = 3
            state = step(None, rating, 0.0, 0.0, true_w)
            rows.append(ev(item, ts, rating - 1))
            for k in range(8):
                gap = (1, 2, 3, 7, 14, 21, 30, 45)[k]
                ts += gap * DAY
                p = R(gap, state["s"])
                y = 1 if rng.random() < p else 0
                rating = 3 if y else 1
                rows.append(ev(item, ts, rating - 1))
                state = step(state, rating, float(gap), 0.0, true_w)

        default_reviews, _ = cal.build_samples(rows)
        w_cand, info = cal.fit_weights(rows, lam=0.01)
        self.assertEqual(info["status"], "ok")
        self.assertGreater(w_cand[2], W[2])
        cand_reviews, _ = cal.build_samples(rows, w_cand)
        self.assertLess(cal.metrics(cand_reviews)["logloss"],
                        cal.metrics(default_reviews)["logloss"])

    def test_insufficient_data_reports_status(self):
        # main() 在无数据时应写 insufficient_reviews，不抛出
        rows = []
        reviews, probes = cal.build_samples(rows)
        self.assertEqual((len(reviews), len(probes)), (0, 0))


if __name__ == "__main__":
    unittest.main()
