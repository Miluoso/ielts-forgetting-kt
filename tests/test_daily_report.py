from __future__ import annotations

import importlib.util
import json
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "daily_report", ROOT / "scripts" / "75_daily_report.py"
)
dr = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(dr)

DAY = 86_400_000


def _export(uid: str, t0: int):
    records, probes = [], []
    for item in range(1, 16):
        records.append({"i": item, "t": t0 + item * 1000, "g": 2})
        records.append({"i": item, "t": t0 + DAY + item * 1000, "g": 3})
        probes.append({"i": item, "t": t0 + 8 * DAY + item * 1000,
                       "g": 0 if item % 3 == 0 else 1,
                       "h": 2 if item % 3 == 0 else 4, "n": 5,
                       "k": "0000000%d" % (item % 16),
                       "a": "f" if item % 2 else "s"})
    return {"app": "ielts-forgetting-kt", "kind": "probe_export", "version": 1,
            "exported_at": t0, "uid": uid, "trial": {"on": True, "start": t0 - 1000},
            "probes": probes, "records": records}


class DailyReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "dl"
        self.dir.mkdir()
        self.db = Path(self.tmp.name) / "ev.sqlite3"

    def tearDown(self):
        self.tmp.cleanup()

    def test_find_exports_filters_and_sorts(self):
        p1 = self.dir / "ielts-probe-20261222-0900.json"
        p2 = self.dir / "ielts-probe-20261223-0900.json"
        other = self.dir / "backup.json"
        p1.write_text("{}", encoding="utf-8")
        time.sleep(0.01)
        p2.write_text("{}", encoding="utf-8")
        other.write_text("{}", encoding="utf-8")
        found = dr.find_exports(self.dir)
        self.assertEqual([p.name for p in found],
                         ["ielts-probe-20261223-0900.json", "ielts-probe-20261222-0900.json"])
        self.assertEqual(dr.find_exports(self.dir / "missing"), [])

    def test_ingest_is_idempotent(self):
        t0 = 1_700_000_000_000
        path = self.dir / "ielts-probe-20261223-1800.json"
        path.write_text(json.dumps(_export("u-demo", t0)), encoding="utf-8")
        first = dr.ingest_files([path], self.db)
        self.assertEqual(first[0]["status"], "ok")
        self.assertEqual(first[0]["created"], 46)
        second = dr.ingest_files([path], self.db)
        self.assertEqual(second[0]["created"], 0)
        self.assertEqual(second[0]["duplicates"], 46)

    def test_summarize_user_reports_recall_and_trial(self):
        t0 = 1_700_000_000_000
        path = self.dir / "ielts-probe-20261223-1800.json"
        path.write_text(json.dumps(_export("u-demo", t0)), encoding="utf-8")
        dr.ingest_files([path], self.db)
        row = dr.summarize_user(self.db, "u-demo")
        self.assertEqual(row["probes"], 15)
        self.assertAlmostEqual(row["recall"], 10 / 15, places=6)
        self.assertEqual(row["word_hit_rate"], (10 * 4 + 5 * 2) / (15 * 5))
        self.assertEqual(row["trial"]["status"], "ok")
        self.assertIn(row["trial"]["decision"], ("insufficient", "underpowered",
                                                  "no_difference_detected", "benefit", "harm"))
        self.assertEqual(row["calibration"]["status"], "insufficient_reviews")


if __name__ == "__main__":
    unittest.main()
