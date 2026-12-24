from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "83_listen_report.py"


def _load():
    spec = importlib.util.spec_from_file_location("listen_report", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class ListenReportTests(unittest.TestCase):
    def setUp(self):
        self.mod = _load()

    def test_empty_is_insufficient(self):
        rep = self.mod.build_report({"att": []})
        self.assertEqual(rep["status"], "insufficient_data")
        self.assertIn("暂无听力记录", self.mod.render_md(rep))

    def test_build_report_aggregates(self):
        day = 86_400_000
        base = 1_700_000_000_000
        att = [
            {"mode": "diag", "tag": "连读", "ok": True, "t": base, "replays": 1, "first": True},
            {"mode": "diag", "tag": "连读", "ok": False, "t": base + day, "replays": 2, "first": False},
            {"mode": "diag", "tag": "吞音", "ok": False, "t": base + day, "replays": 3},
            {"mode": "partial", "i": 7, "hit": 2, "total": 2, "tags": ["连读"], "replays": 1, "first": True, "t": base + 2 * day},
            {"mode": "partial", "i": 8, "hit": 1, "total": 3, "tags": ["弱读", "连读"], "replays": 2, "first": False, "t": base + 3 * day},
        ]
        rep = self.mod.build_report({"att": att, "lastNote": {"t": base, "weak": "连读"}})
        self.assertEqual(rep["status"], "ok")
        self.assertEqual(rep["n_attempts"], 5)
        self.assertEqual(rep["diag"]["连读"], {"n": 2, "ok": 1, "rate": 0.5})
        self.assertEqual(rep["diag"]["吞音"], {"n": 1, "ok": 0, "rate": 0.0})
        self.assertEqual(rep["diag"]["生词"], {"n": 0, "ok": 0, "rate": None})
        self.assertEqual(rep["partial"], {"n": 2, "hit": 3, "total": 5, "rate": 0.6})
        self.assertEqual(rep["first_listen"], {"n": 4, "hit": 2, "rate": 0.5})
        self.assertEqual(rep["error_tags"], {"连读": 2, "弱读": 1})
        self.assertEqual(rep["days_active"], 4)
        self.assertEqual(rep["last_note"], {"t": base, "weak": "连读"})

    def test_load_backup_wrapper_and_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "backup.json"
            payload = {"app": "ielts-forgetting-kt", "version": 1,
                       "data": {"kt_listen_v1": json.dumps({"att": [
                           {"mode": "diag", "tag": "弱读", "ok": True, "t": 1700000000000}
                       ]})}}
            p.write_text(json.dumps(payload), encoding="utf-8")
            data = self.mod.load_listen(p)
            self.assertEqual(len(data["att"]), 1)
            md = self.mod.render_md(self.mod.build_report(data))
            self.assertIn("| 弱读 | 1 | 1 | 1.0 |", md)


if __name__ == "__main__":
    unittest.main()
