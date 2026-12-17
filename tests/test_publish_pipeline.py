from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PublishPipelineTests(unittest.TestCase):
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
