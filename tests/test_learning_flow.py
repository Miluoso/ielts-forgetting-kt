from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_JS = ROOT / "assets" / "app.js"


@unittest.skipUnless(shutil.which("node"), "Node.js is required for frontend learning-flow checks")
class LearningFlowTests(unittest.TestCase):
    def _run(self, body: str):
        source = APP_JS.read_text(encoding="utf-8")
        start = source.index("/* == learn-pure:start == */")
        end = source.index("/* == learn-pure:end == */")
        block = source[start:end]
        runner = block + "\n" + body
        done = subprocess.run(["node", "-e", runner], check=True,
                              capture_output=True, text=True)
        return json.loads(done.stdout.strip().splitlines()[-1])

    def test_need_study_for_new_or_lapsed_items(self):
        out = self._run(
            "console.log(JSON.stringify(["
            "learnNeedStudy([]),"
            "learnNeedStudy([{g:0}]),"
            "learnNeedStudy([{g:1}]),"
            "learnNeedStudy([{g:2}]),"
            "learnNeedStudy([{g:1},{g:2}])]));"
        )
        self.assertEqual(out, [True, True, True, False, False])

    def test_queue_order_puts_unseen_first(self):
        out = self._run(
            "var all=[0,1,2,3],seen={1:1,3:1};"
            "console.log(JSON.stringify(learnSortQueue(all,seen)));"
        )
        self.assertEqual(out, [0, 2, 1, 3])

    def test_app_has_study_first_and_today_order(self):
        source = APP_JS.read_text(encoding="utf-8")
        for marker in ("studyPreviewHTML", "studyToWrite", "learnToWrite", "learn-route",
                       "TODAY\\'S ORDER"):
            self.assertIn(marker, source, marker)

    def test_queue_puts_unseen_items_behind_due_reviews(self):
        source = APP_JS.read_text(encoding="utf-8")
        self.assertIn("if(!r)return -1;", source)


if __name__ == "__main__":
    unittest.main()
