from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReadmeAuditTests(unittest.TestCase):
    def test_readme_marks_withdrawn_numbers(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("## 5. 当前有效结果", readme)
        self.assertIn("### 7.2 证伪与撤回记录", readme)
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
        self.assertIn("§5 / §7.2", doc)

    def test_readme_product_sections_and_screenshots(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for marker in ("## 1. 它是什么", "## 2. 场景演示", "## 3. 快速开始", "## 4. 文档",
                       "## 5. 当前有效结果", "## 6. 方法与数据", "## 8. 研究复现", "## 9. 详细历史",
                       'href="docs/26_用户手册.md"', "shields.io",
                       "docs/assets/banner.svg", "30 秒上手"):
            self.assertIn(marker, readme, marker)
        self.assertTrue((ROOT / "docs" / "assets" / "banner.svg").exists())
        self.assertGreaterEqual(readme.count("点个 Star"), 4, "Star CTA must appear in first screens and exits")
        for scenario in ("### 2.1 雅思考生", "### 2.2 听力总听不清", "### 2.3 想确认"):
            self.assertIn(scenario, readme, scenario)
        shots = ROOT / "docs" / "assets" / "screenshots"
        for name in ("01-today.png", "02-learn.png", "03-listen.png",
                     "04-data.png", "05-counterfactual.png"):
            path = shots / name
            self.assertTrue(path.exists(), name)
            self.assertGreater(path.stat().st_size, 20_000, name)
        for name in ("01-today.png", "02-learn.png", "03-listen.png", "05-counterfactual.png"):
            self.assertIn(f"docs/assets/screenshots/{name}", readme)

    def test_onboarding_docs_and_meta_files(self):
        for rel in ("docs/26_用户手册.md", "docs/27_学习机制.md", "docs/28_部署.md",
                    "CHANGELOG.md", "CONTRIBUTING.md", "CITATION.cff"):
            path = ROOT / rel
            self.assertTrue(path.exists(), rel)
            self.assertGreater(path.stat().st_size, 500, rel)
        user = (ROOT / "docs" / "26_用户手册.md").read_text(encoding="utf-8")
        for marker in ("每天 10 分钟", "kt_listen_v1", "export backup", "75_daily_report.py"):
            self.assertIn(marker, user, marker)
        deploy = (ROOT / "docs" / "28_部署.md").read_text(encoding="utf-8")
        for marker in ("76_serve_local.py", "8899", "8765", "EVIDENCE_DB_PATH", "docker compose"):
            self.assertIn(marker, deploy, marker)
        index = (ROOT / "docs" / "INDEX.md").read_text(encoding="utf-8")
        for marker in ("26_用户手册.md", "27_学习机制.md", "28_部署.md"):
            self.assertIn(marker, index, marker)
        citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("cff-version: 1.2.0", citation)
        self.assertIn("license: MIT", citation)


if __name__ == "__main__":
    unittest.main()
