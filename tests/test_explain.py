from __future__ import annotations

import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path

from server import evidence_bus as eb
from server import explain
from server.contracts import Event

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "80_verify_explanations.py"


def _load_audit():
    spec = importlib.util.spec_from_file_location("verify_explanations", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class ExplainTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = eb.DB_PATH
        self.tmp = tempfile.TemporaryDirectory()
        eb.DB_PATH = Path(self.tmp.name) / "events.sqlite3"
        eb.init_db()
        self.now = 1_766_500_000_000
        day = 86_400_000
        self.grade_ids = []
        for days_ago, g in ((3, 0), (2, 1), (1, 2)):
            self.grade_ids.append(eb.emit(Event(
                item_id=1, event_type="grade", source_agent="frontend",
                payload={"g": g}, ts=self.now - days_ago * day,
            )))
        self.probe_ids = [
            eb.emit(Event(item_id=1, event_type="probe", source_agent="frontend",
                          payload={"g": 0, "h": 2, "n": 4}, ts=self.now - 2 * day)),
            eb.emit(Event(item_id=1, event_type="probe", source_agent="frontend",
                          payload={"g": 0, "h": 1, "n": 6}, ts=self.now - day)),
        ]
        self.other_id = eb.emit(Event(
            item_id=2, event_type="grade", source_agent="frontend",
            payload={"g": 3}, ts=self.now,
        ))

    def tearDown(self):
        eb.DB_PATH = self.original_db_path
        self.tmp.cleanup()

    def test_explain_item_returns_verified_claims_with_ids(self):
        res = explain.explain_item(1, "default", now_ms=self.now)
        self.assertEqual(res["total"], 3)
        self.assertEqual(res["verified_count"], 3)
        by_kind = {c["kind"]: c for c in res["claims"]}
        self.assertEqual(by_kind["last_grade"]["cited_event_ids"], [self.grade_ids[-1]])
        self.assertEqual(by_kind["last_grade"]["value"], {"g": 2, "days": 1.0})
        self.assertEqual(by_kind["recent_avg"]["cited_event_ids"], self.grade_ids)
        self.assertEqual(by_kind["recent_avg"]["value"], {"avg": 1.0, "n": 3})
        self.assertEqual(by_kind["probe_rate"]["cited_event_ids"], self.probe_ids)
        self.assertEqual(by_kind["probe_rate"]["value"], {"hit": 3, "total": 10, "rate": 0.3})
        self.assertTrue(all(c["verified"] and not c["problems"] for c in res["claims"]))

    def test_claim_citing_other_item_is_rejected(self):
        ledger = explain.build_ledger_by_id(eb.list_events(None, "default", 1000))
        bad = {"kind": "last_grade", "cited_event_ids": [self.other_id],
               "value": {"g": 3, "days": 0.0}}
        result = explain.verify_claim(bad, ledger, 1)
        self.assertFalse(result["ok"])
        self.assertIn(f"wrong_item:{self.other_id}", result["problems"])

    def test_missing_event_and_value_mismatch_are_rejected(self):
        ledger = explain.build_ledger_by_id(eb.list_events(None, "default", 1000))
        missing = {"kind": "last_grade", "cited_event_ids": [999999],
                   "value": {"g": 0, "days": 0.0}}
        self.assertIn("missing_event:999999", explain.verify_claim(missing, ledger, 1)["problems"])
        res = explain.explain_item(1, "default", now_ms=self.now)
        by_kind = {c["kind"]: c for c in res["claims"]}
        wrong_g = copy.deepcopy(by_kind["last_grade"]); wrong_g["value"]["g"] = 3
        self.assertIn("grade_mismatch", explain.verify_claim(wrong_g, ledger, 1)["problems"])
        wrong_avg = copy.deepcopy(by_kind["recent_avg"]); wrong_avg["value"]["avg"] = 2.5
        self.assertIn("avg_mismatch", explain.verify_claim(wrong_avg, ledger, 1)["problems"])
        wrong_rate = copy.deepcopy(by_kind["probe_rate"]); wrong_rate["value"]["rate"] = 0.9
        self.assertIn("rate_mismatch", explain.verify_claim(wrong_rate, ledger, 1)["problems"])
        empty = {"kind": "last_grade", "cited_event_ids": [], "value": {"g": 0}}
        self.assertIn("missing_citation", explain.verify_claim(empty, ledger, 1)["problems"])

    def test_audit_script_reports_clean_and_detects_negative_control(self):
        mod = _load_audit()
        rep = mod.audit(eb.DB_PATH)
        self.assertEqual(rep["status"], "ok")
        self.assertEqual(rep["unsupported_claims"], 0)
        self.assertEqual(rep["citation_valid_rate"], 1.0)
        self.assertEqual(rep["negative_control"], {"tested": 1, "detected": 1})
        self.assertIsNotNone(rep["unsupported_claim_ci95"])

    def test_audit_script_handles_empty_db(self):
        mod = _load_audit()
        empty = Path(self.tmp.name) / "empty.sqlite3"
        eb.DB_PATH = empty
        eb.init_db()
        rep = mod.audit(empty)
        self.assertEqual(rep["status"], "insufficient_data")

    def test_app_exposes_why_endpoint(self):
        source = (ROOT / "server" / "app.py").read_text(encoding="utf-8")
        self.assertIn('@app.get("/api/why")', source)
        self.assertIn("explain_mod.explain_item", source)

    def test_frontend_shows_why_with_citations(self):
        source = (ROOT / "assets" / "app.js").read_text(encoding="utf-8")
        html = (ROOT / "assets" / "app_v10_source.html").read_text(encoding="utf-8")
        for marker in ("loadWhy", "localWhy", "/api/why", "why-claim", "未通过验真"):
            self.assertIn(marker, source, marker)
        self.assertIn('id="whyBox"', html)
        self.assertIn("loadWhy(card)", source)


if __name__ == "__main__":
    unittest.main()
