from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import unittest
from pathlib import Path

from pydantic import ValidationError

from server.contracts import Event
from server.fsrs import R, step

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "retention_report", ROOT / "scripts" / "71_retention_report.py"
)
report = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(report)

DAY = 86_400_000


def row(**kw):
    base = {"id": 0, "item_id": 1, "event_type": "grade", "grade": 2,
            "feeds_fsrs": 1, "payload": "{}", "ts": 0}
    base.update(kw)
    return base


class ProbeContractTests(unittest.TestCase):
    def test_probe_is_valid_and_does_not_feed_fsrs(self):
        event = Event(item_id=3, event_type="probe", source_agent="frontend", payload={"g": 1})
        self.assertFalse(event.feeds_fsrs)
        self.assertEqual(event.grade, 1)

    def test_probe_requires_binary_g(self):
        for bad in ({"g": 2}, {}, {"g": True}, {"g": "1"}, {"g": -1}):
            with self.assertRaises(ValidationError):
                Event(item_id=3, event_type="probe", source_agent="frontend", payload=bad)

    def test_probe_payload_rejects_extra_fields(self):
        with self.assertRaises(ValidationError):
            Event(item_id=3, event_type="probe", source_agent="frontend",
                  payload={"g": 1, "text": "private sentence"})

    def test_probe_rich_fields(self):
        event = Event(item_id=3, event_type="probe", source_agent="frontend",
                      payload={"g": 1, "h": 2, "n": 3, "k": "2610056c", "a": "f"})
        self.assertEqual(event.grade, 1)
        for bad in ({"g": 1, "k": "XYZ"}, {"g": 1, "a": "x"},
                    {"g": 1, "h": 4, "n": 3}, {"g": 1, "h": -1, "n": 3},
                    {"g": 1, "h": 1}):
            with self.assertRaises(ValidationError):
                Event(item_id=3, event_type="probe", source_agent="frontend", payload=bad)


class RetentionReportTests(unittest.TestCase):
    def test_no_probe_returns_no_probes(self):
        events = [row(id=1, ts=DAY), row(id=2, ts=2 * DAY)]
        out = report.analyse(events)
        self.assertEqual(out["status"], "no_probes")
        self.assertEqual(out["probes_usable"], 0)

    def test_probe_without_history_is_skipped(self):
        events = [row(id=1, item_id=2, event_type="probe", grade=1, feeds_fsrs=0, ts=DAY)]
        out = report.analyse(events)
        self.assertEqual(out["status"], "no_probes")
        self.assertEqual(out["skipped_no_history"], 1)

    def test_recall_brier_and_gap_bucket(self):
        t0 = 1_700_000_000_000
        events = [
            row(id=1, item_id=1, grade=2, ts=t0),
            row(id=2, item_id=1, grade=3, ts=t0 + DAY),
            row(id=3, item_id=1, event_type="probe", grade=1, feeds_fsrs=0, ts=t0 + 8 * DAY),
        ]
        out = report.analyse(events)
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["probes_usable"], 1)
        self.assertEqual(out["recall"], 1.0)
        # 预测 R 应与 FSRS 状态一致
        state = step(step(None, 3, 0.0, 0.0), 4, 1.0, 0.0)
        predicted = R(7.0, state["s"])
        self.assertAlmostEqual(out["brier"], (predicted - 1.0) ** 2, places=12)
        self.assertEqual([b["bucket"] for b in out["by_gap_bucket"]], ["5to9"])
        self.assertEqual(out["coverage"]["active_days"], 1)

    def test_wilson_interval_bounds(self):
        lo, hi = report.wilson(8, 10)
        self.assertLess(lo, 0.8)
        self.assertGreater(hi, 0.8)
        self.assertEqual(report.wilson(0, 0), (0.0, 0.0))


@unittest.skipUnless(shutil.which("node"), "Node.js is required for frontend probe checks")
class ProbeFrontendTests(unittest.TestCase):
    def test_candidate_window_excludes_recent_probes(self):
        source = (ROOT / "assets" / "app.js").read_text(encoding="utf-8")
        start = source.index("/* == probe-pure:start == */")
        end = source.index("/* == probe-pure:end == */")
        block = source[start:end]
        runner = "var DAY=86400000;\n" + block + """
var now=100*DAY;
var recs=[{i:1,t:now-7*DAY},{i:2,t:now-6*DAY},{i:3,t:now-10*DAY},{i:4,t:now-0.5*DAY},{i:5,t:now-7*DAY}];
var log=[{i:5,t:now-3*DAY,g:1}];
var out=probeCandidates(recs,log,now,6.5,7.5).map(function(x){return x.i});
console.log(JSON.stringify(out));
"""
        completed = subprocess.run(["node", "-e", runner], check=True,
                                   capture_output=True, text=True)
        ids = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertEqual(ids, [1])

    def test_word_hits_and_order_free_score(self):
        source = (ROOT / "assets" / "app.js").read_text(encoding="utf-8")
        start = source.index("function probeHits")
        end = source.index("function probeArmCode")
        block = source[start:end]
        runner = (
            "function norm(w){return String(w).toLowerCase().replace(/[^a-z]/g,'')}\n"
            "function normSet(good){var m={};good.split(/\\s+/).forEach(function(t){"
            "var w=norm(t);if(w)m[w]=1});return m}\n"
            + block + """
console.log(JSON.stringify([
  probeHits('I go there','I went there'),
  probeHits('the cat sat','the cat sat'),
  probeScore('sat cat the','the cat sat')
]));
"""
        )
        done = subprocess.run(["node", "-e", runner], check=True,
                              capture_output=True, text=True)
        hits = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(hits[0], {"hit": 2, "total": 3})
        self.assertEqual(hits[1], {"hit": 3, "total": 3})
        self.assertTrue(hits[2])


if __name__ == "__main__":
    unittest.main()
