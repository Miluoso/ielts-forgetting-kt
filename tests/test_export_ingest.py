from __future__ import annotations

import importlib.util
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DAY = 86_400_000


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


ingest74 = _load("ingest74", "scripts/74_ingest_probe_export.py")
report71 = _load("report71", "scripts/71_retention_report.py")

T0 = 1_700_000_000_000


def sample_export():
    records = []
    for item in (1, 2):
        for k, gap in enumerate([0, 1, 3, 7]):
            records.append({"i": item, "t": T0 + item * 1000 + k * DAY, "g": 2 if k % 2 else 0})
    probes = [
        {"i": 1, "t": int(T0 + 1 * 1000 + 7.5 * DAY), "g": 1, "h": 3, "n": 3,
         "k": "28100892", "a": "f"},
        {"i": 2, "t": int(T0 + 2 * 1000 + 7.5 * DAY), "g": 0, "h": 1, "n": 3,
         "k": "2610056c", "a": "s"},
    ]
    return {"app": "ielts-forgetting-kt", "kind": "probe_export", "version": 1,
            "exported_at": T0 + 10 * DAY, "uid": "u_dryrun",
            "trial": {"on": True, "start": T0},
            "probes": probes, "records": records}


class ExportBuildTests(unittest.TestCase):
    def test_build_events_shapes(self):
        events = ingest74.build_events(sample_export(), "u_dryrun")
        kinds = [e["event_type"] for e in events]
        self.assertEqual(kinds.count("trial"), 1)
        self.assertEqual(kinds.count("grade"), 8)
        self.assertEqual(kinds.count("probe"), 2)
        probe = [e for e in events if e["event_type"] == "probe"][0]
        self.assertEqual(probe["payload"], {"g": 1, "h": 3, "n": 3, "k": "28100892", "a": "f"})
        self.assertEqual(probe["event_key"], f"u_dryrun:probe:1:{probe['ts']}")

    def test_build_events_drops_malformed(self):
        export = sample_export()
        export["probes"].append({"i": -1, "t": 5, "g": 1})
        export["probes"].append({"i": 3, "t": 5, "g": 7})
        export["records"].append({"i": 1, "t": 0, "g": 2})
        events = ingest74.build_events(export, "u_x")
        self.assertEqual(sum(1 for e in events if e["event_type"] == "probe"), 2)
        self.assertEqual(sum(1 for e in events if e["event_type"] == "grade"), 8)

    def test_bad_files_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text('{"app":"other","kind":"probe_export","version":1}', encoding="utf-8")
            with self.assertRaises(ValueError):
                ingest74.load_export(bad)


class IngestRoundTripTests(unittest.TestCase):
    def test_ingest_is_idempotent_and_feeds_report(self):
        from server import evidence_bus

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "probe.sqlite3"
            env_before = os.environ.get("EVIDENCE_DB_PATH")
            os.environ["EVIDENCE_DB_PATH"] = str(db)
            old_path = evidence_bus.DB_PATH
            evidence_bus.DB_PATH = db
            try:
                evidence_bus.init_db()
                events = ingest74.build_events(sample_export(), "u_dryrun")
                first = ingest74.ingest(events, "u_dryrun")
                self.assertEqual(first["created"], len(events))
                second = ingest74.ingest(events, "u_dryrun")
                self.assertEqual(second["created"], 0)
                self.assertEqual(second["duplicates"], len(events))

                conn = sqlite3.connect(str(db))
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT id, item_id, event_type, grade, feeds_fsrs, payload, ts "
                    "FROM events WHERE user_id=? ORDER BY ts, id", ("u_dryrun",)
                ).fetchall()
                conn.close()
                out = report71.analyse(rows)
                self.assertEqual(out["status"], "ok")
                self.assertEqual(out["probes_usable"], 2)
                self.assertAlmostEqual(out["recall"], 0.5)
                self.assertAlmostEqual(out["word_hit_rate"], (3 + 1) / (3 + 3))
                self.assertGreater(out["completion"]["planned_slots"], 0)
                self.assertIsNotNone(out["completion"]["completion"])
            finally:
                evidence_bus.DB_PATH = old_path
                if env_before is None:
                    os.environ.pop("EVIDENCE_DB_PATH", None)
                else:
                    os.environ["EVIDENCE_DB_PATH"] = env_before


if __name__ == "__main__":
    unittest.main()
