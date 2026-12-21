from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PublishPipelineTests(unittest.TestCase):
    def test_stylesheet_is_external_and_present(self):
        source = (ROOT / "assets" / "app_v10_source.html").read_text(encoding="utf-8")
        published = (ROOT / "index.html").read_text(encoding="utf-8")
        stylesheet = ROOT / "assets" / "app.css"
        self.assertTrue(stylesheet.is_file())
        self.assertIn('<link rel="stylesheet" href="assets/app.css">', source)
        self.assertIn('<link rel="stylesheet" href="assets/app.css">', published)
        self.assertNotIn("<style>", source)

    def test_javascript_is_external_and_present(self):
        source = (ROOT / "assets" / "app_v10_source.html").read_text(encoding="utf-8")
        published = (ROOT / "index.html").read_text(encoding="utf-8")
        script = ROOT / "assets" / "app.js"
        self.assertTrue(script.is_file())
        self.assertIn('<script src="assets/app.js"></script>', source)
        self.assertIn('<script src="assets/app.js"></script>', published)
        self.assertNotIn("<script>", source)

    def test_index_is_up_to_date(self):
        index_path = ROOT / "index.html"
        before = index_path.read_bytes()
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "44_publish_app.py")],
            cwd=ROOT, check=True, capture_output=True, text=True
        )
        after = index_path.read_bytes()
        self.assertEqual(after, before, "index.html is stale; regenerate from app_v10_source.html")


if __name__ == "__main__":
    unittest.main()
