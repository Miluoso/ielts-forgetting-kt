from __future__ import annotations

import csv
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Nof1PlanTests(unittest.TestCase):
    def test_plan_doc_has_decision_criteria(self):
        doc = (ROOT / "docs" / "25_听力Nof1验证方案.md").read_text(encoding="utf-8")
        for marker in ("T1 − T0 ≥ +2 题", "≥15pp", "样本只有 1 人，不做显著性检验",
                       "listen_nof1_template.csv", "docs/26_听力4周结果.md"):
            self.assertIn(marker, doc, marker)

    def test_template_columns_and_phases(self):
        rows = list(csv.DictReader((ROOT / "docs" / "listen_nof1_template.csv").open(encoding="utf-8", newline="")))
        self.assertEqual(
            list(rows[0].keys()),
            ["date", "phase", "minutes", "diag_ok", "diag_n", "partial_hit", "partial_total",
             "first_hit", "first_n", "ext_test", "ext_score", "note"],
        )
        self.assertIn(rows[0]["phase"], ("baseline", "intervention", "followup"))


if __name__ == "__main__":
    unittest.main()
