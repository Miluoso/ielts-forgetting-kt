from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "81_counterfactual.py"


def _load():
    spec = importlib.util.spec_from_file_location("counterfactual", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _rows():
    rows = []
    order = 0
    for u in range(12):
        for k in range(10):
            # 偶数事件遗忘，便于手算
            rows.append({"order": order, "user": f"u{u}", "item": f"i{k % 4}",
                         "gap": (order % 7) + 0.5, "outcome": 1 if order % 2 else 0})
            order += 1
    return rows


class CounterfactualTests(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def test_simulate_is_deterministic_with_ci(self):
        a = self.mod.simulate(_rows(), boot=30)
        b = self.mod.simulate(_rows(), boot=30)
        self.assertEqual(a, b)
        self.assertEqual(a["status"], "ok")
        self.assertEqual(sorted(a["budgets"]), ["0.1", "0.25", "0.4"])
        for slot in a["budgets"].values():
            self.assertEqual(set(slot["strategies"]), set(self.mod.STRATEGY_KEYS))
            for m in slot["strategies"].values():
                self.assertTrue(0 <= m["hit_rate"] <= 1)
                self.assertTrue(0 <= m["retention"] <= 1)
                lo, hi = m["hit_rate_ci95"]
                self.assertLessEqual(lo, hi)

    def test_chrono_strategy_matches_independent_reference(self):
        rows = _rows()
        rep = self.mod.simulate(rows, boot=10)
        slot = rep["budgets"]["0.1"]
        k = slot["k"]
        expected = sum(1 - r["outcome"] for r in rows[:k]) / k
        got = slot["strategies"]["A 按时序"]["hit_rate"]
        self.assertAlmostEqual(got, round(expected, 4), places=4)

    def test_retention_is_non_decreasing_in_budget(self):
        rep = self.mod.simulate(_rows(), boot=10)
        for name in self.mod.STRATEGY_KEYS:
            r10 = rep["budgets"]["0.1"]["strategies"][name]["retention"]
            r40 = rep["budgets"]["0.4"]["strategies"][name]["retention"]
            self.assertGreaterEqual(r40, r10, name)

    def test_report_boundary_and_js_payload(self):
        rep = self.mod.simulate(_rows(), boot=10)
        md = self.mod.render_md(rep)
        self.assertIn("不等同于随机对照", md)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cf.js"
            self.mod.write_js(rep, p)
            raw = p.read_text(encoding="utf-8")
            self.assertTrue(raw.startswith("window.CF_DATA = "))
            payload = json.loads(raw[len("window.CF_DATA = "):].rstrip(";\n"))
            self.assertEqual(payload["data_rows"], rep["data_rows"])

    def test_committed_assets_match_results(self):
        rep = json.loads((ROOT / "results" / "counterfactual.json").read_text(encoding="utf-8"))
        js = (ROOT / "assets" / "counterfactual_data.js").read_text(encoding="utf-8")
        data = json.loads(js[len("window.CF_DATA = "):].rstrip(";\n"))
        self.assertEqual(rep, data)
        self.assertEqual(rep["status"], "ok")
        self.assertEqual(rep["data_rows"], 12329)
        self.assertEqual(
            {k: v["k"] for k, v in rep["budgets"].items()},
            {"0.1": 1233, "0.25": 3082, "0.4": 4932},
        )
        for slot in rep["budgets"].values():
            for m in slot["strategies"].values():
                self.assertEqual(m["k"], slot["k"])
                self.assertLessEqual(m["caught"], m["forgot"])
                self.assertAlmostEqual(m["hit_rate"], round(m["caught"] / m["k"], 4), places=4)

    def test_frontend_panel_markers(self):
        source = (ROOT / "assets" / "app.js").read_text(encoding="utf-8")
        html = (ROOT / "assets" / "app_v10_source.html").read_text(encoding="utf-8")
        for marker in ("renderCounterfactual", "setCfBudget", "CF_DATA", "cfBox"):
            self.assertIn(marker, source, marker)
        self.assertIn('id="cfBox"', html)
        self.assertIn("assets/counterfactual_data.js", html)
        self.assertIn("renderCounterfactual()", source)


if __name__ == "__main__":
    unittest.main()
