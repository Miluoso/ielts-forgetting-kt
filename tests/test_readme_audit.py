from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReadmeAuditTests(unittest.TestCase):
    def test_readme_marks_withdrawn_numbers(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("## 2. 当前有效结果", readme)
        self.assertIn("### 4.2 证伪与撤回记录", readme)
        self.assertIn("暂无当前有效数字", readme)
        for num in ("0.7027", "0.6062", "0.7025"):
            lines = [ln for ln in readme.splitlines() if num in ln]
            self.assertTrue(lines, num)
            for line in lines:
                self.assertIn("撤回", line, f"{num} must be marked withdrawn")

    def test_verify_script_has_current_results_guard(self):
        source = (ROOT / "scripts" / "52_verify_readme.py").read_text(encoding="utf-8")
        self.assertIn("当前有效守卫", source)
        self.assertIn("unguarded", source)
        self.assertIn("撤回", source)

    def test_audit_summary_page(self):
        doc = (ROOT / "docs" / "24_审计摘要.md").read_text(encoding="utf-8")
        self.assertIn("已撤回", doc)
        self.assertIn("暂无当前有效 AUC", doc)
        self.assertIn("0.7027", doc)
        self.assertIn("当前有效守卫", (ROOT / "scripts" / "52_verify_readme.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
