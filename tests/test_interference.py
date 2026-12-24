from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "82_interference.py"
PROTOCOL = ROOT / "docs" / "interference_protocol_v1.json"


def _load():
    spec = importlib.util.spec_from_file_location("interference", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class InterferenceTests(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def test_confusion_graph_edges_similar_items_only(self):
        items = [
            {"i": 0, "t": "固定句式", "g": "With the development of society, people's living standards have improved."},
            {"i": 1, "t": "固定句式", "g": "With the improvement of society, people's living standards have grown."},
            {"i": 2, "t": "其他", "g": "I like apples very much."},
        ]
        edges = self.mod.build_graph(items)
        self.assertIn((0, 1), edges)
        self.assertNotIn((0, 2), edges)
        self.assertNotIn((1, 2), edges)

    def test_annotation_and_detection_on_synthetic_events(self):
        edges = {(0, 1)}
        hour = 3_600_000
        events = []
        eid = 0
        for u in range(40):
            t = 1_000_000 + u * 10 * hour
            events.append({"id": eid, "user_id": f"u{u}", "item_id": 1, "ts": t, "grade": 3}); eid += 1
            events.append({"id": eid, "user_id": f"u{u}", "item_id": 0, "ts": t + hour, "grade": 1}); eid += 1
            events.append({"id": eid, "user_id": f"v{u}", "item_id": 5, "ts": t, "grade": 3}); eid += 1
            events.append({"id": eid, "user_id": f"v{u}", "item_id": 5, "ts": t + hour, "grade": 3}); eid += 1
        events.sort(key=lambda e: (e["user_id"], e["ts"], e["id"]))
        rows = self.mod.annotate(events, edges, 24 * hour)
        rep = self.mod.summarize(rows)
        self.assertEqual(rep["status"], "ok")
        self.assertEqual(rep["decision"], "detected")
        self.assertLess(rep["recall_exposed"], rep["recall_unexposed"])
        self.assertLess(rep["diff_ci95"][1], 0)

    def test_insufficient_data(self):
        rep = self.mod.summarize([])
        self.assertEqual(rep["status"], "insufficient_data")
        self.assertEqual(rep["decision"], "insufficient_data")
        missing = self.mod.run(Path(__file__).resolve().parent / "no_such_db.sqlite3")
        self.assertEqual(missing["status"], "insufficient_data")

    def test_protocol_frozen_and_script_readonly(self):
        proto = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        self.assertEqual(proto["exposure"]["window_hours"], 24)
        self.assertEqual(proto["analysis"]["alpha"], 0.05)
        self.assertEqual(proto["analysis"]["min_pairs"], {"exposed": 30, "unexposed": 30})
        self.assertIn("decision_rule", proto)
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("interference_protocol_v1.json", source)
        for sql in ("INSERT", "UPDATE", "DELETE", "DROP"):
            self.assertNotIn(sql, source, sql)


if __name__ == "__main__":
    unittest.main()
