from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

from server.fsrs import R, W, interval, step

ROOT = Path(__file__).resolve().parents[1]
APP_SOURCE = ROOT / "assets" / "app_v10_source.html"


@unittest.skipUnless(shutil.which("node"), "Node.js is required for browser/Python parity checks")
class FrontendFSRSParityTests(unittest.TestCase):
    def test_full_state_transitions_match_backend(self):
        source = APP_SOURCE.read_text(encoding="utf-8")
        start = source.index("var FSRS_W=")
        end = source.index("/* 每条记录的 D/S", start)
        js_fsrs = source[start:end]
        runner = """
function catS0(){return 1}
""" + js_fsrs + """
var initial=fsNext({s:null,d:null},3,0,0);
var shortTerm=fsNext(initial,2,0.5,0);
var regular=fsNext(shortTerm,3,1.25,0);
var lapse=fsNext(regular,1,1.5,0);
console.log(JSON.stringify({initial,shortTerm,regular,lapse}));
"""
        completed = subprocess.run(
            ["node", "-e", runner], check=True, capture_output=True, text=True
        )
        browser = json.loads(completed.stdout.strip().splitlines()[-1])

        state = step(None, 3, t=0.0, cat_seed=0.0)
        expected = {"initial": state}
        state = step(state, 2, t=0.5, cat_seed=0.0)
        expected["shortTerm"] = state
        state = step(state, 3, t=1.25, cat_seed=0.0)
        expected["regular"] = state
        state = step(state, 1, t=1.5, cat_seed=0.0)
        expected["lapse"] = state

        for name, python_state in expected.items():
            for field in ("s", "d", "r"):
                self.assertAlmostEqual(
                    browser[name][field], python_state[field], places=11,
                    msg=f"{name}.{field} differs across frontend/backend",
                )
            self.assertEqual(round(browser[name]["iv"]), python_state["iv"])

    def test_all_four_grades_and_time_branches_match_backend(self):
        source = APP_SOURCE.read_text(encoding="utf-8")
        start = source.index("var FSRS_W=")
        end = source.index("/* 每条记录的 D/S", start)
        js_fsrs = source[start:end]
        runner = """
function catS0(){return 1}
""" + js_fsrs + """
var results=[];
[1,2,3,4].forEach(function(initialGrade){
  var initial=fsNext({s:null,d:null},initialGrade,0,0);
  [1,2,3,4].forEach(function(grade){
    [0,0.5,1,5].forEach(function(elapsed){
      results.push({
        initialGrade:initialGrade,
        grade:grade,
        elapsed:elapsed,
        state:fsNext(initial,grade,elapsed,0)
      });
    });
  });
});
console.log(JSON.stringify(results));
"""
        completed = subprocess.run(
            ["node", "-e", runner], check=True, capture_output=True, text=True
        )
        browser_results = json.loads(completed.stdout.strip().splitlines()[-1])

        for result in browser_results:
            initial = step(None, result["initialGrade"], t=0.0, cat_seed=0.0)
            expected = step(
                initial, result["grade"], t=result["elapsed"], cat_seed=0.0
            )
            actual = result["state"]
            for field in ("s", "d", "r"):
                self.assertAlmostEqual(
                    actual[field], expected[field], places=11,
                    msg=(
                        f"initial={result['initialGrade']}, grade={result['grade']}, "
                        f"elapsed={result['elapsed']}, field={field}"
                    ),
                )
            self.assertEqual(round(actual["iv"]), expected["iv"])

    def test_weights_retrievability_and_interval_match(self):
        source = APP_SOURCE.read_text(encoding="utf-8")
        start = source.index("var FSRS_W=")
        end = source.index("/* 每条记录的 D/S", start)
        js_fsrs = source[start:end]
        runner = js_fsrs + """
console.log(JSON.stringify({
  weights: FSRS_W,
  retrievability: [[0,1],[1,1],[12,4],[-1,2]].map(function(p){return fsR(p[0],p[1])}),
  intervals: [0.01,0.5,2,14,1000].map(function(s){return fsInterval(s,FSRS_TARGET)})
}));
"""
        completed = subprocess.run(
            ["node", "-e", runner], check=True, capture_output=True, text=True
        )
        browser = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertEqual(browser["weights"], list(W))
        points = [(0, 1), (1, 1), (12, 4), (-1, 2)]
        for actual, (elapsed, stability) in zip(browser["retrievability"], points):
            self.assertAlmostEqual(actual, R(elapsed, stability), places=12)
        for actual, stability in zip(browser["intervals"], [0.01, 0.5, 2, 14, 1000]):
            self.assertEqual(round(actual), interval(stability))


if __name__ == "__main__":
    unittest.main()
