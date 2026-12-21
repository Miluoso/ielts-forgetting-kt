from __future__ import annotations

import json
import subprocess
import sys
import time
import unittest
import urllib.request
from pathlib import Path

try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
PORT = 8898
BASE_URL = f"http://{HOST}:{PORT}/index.html"


@unittest.skipIf(sync_playwright is None, "Playwright is installed in CI only")
class ProductFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = subprocess.Popen(
            [sys.executable, "-m", "http.server", str(PORT), "--bind", HOST],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        ready = False
        for _ in range(40):
            try:
                with urllib.request.urlopen(BASE_URL, timeout=1) as response:
                    ready = response.status == 200
                if ready:
                    break
            except Exception:
                time.sleep(0.25)
        if not ready:
            cls.server.terminate()
            raise RuntimeError("local static server did not start")

    @classmethod
    def tearDownClass(cls):
        cls.server.terminate()
        try:
            cls.server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            cls.server.kill()

    def setUp(self):
        self.p = sync_playwright()
        self.browser = self.p.__enter__().chromium.launch(headless=True)
        self.page = self.browser.new_page(viewport={"width": 1440, "height": 900})
        self.page_errors = []
        self.page.on("pageerror", lambda error: self.page_errors.append(str(error)))
        self.page.goto(BASE_URL, wait_until="domcontentloaded")
        self.page.locator(".nav button").first.wait_for(state="visible")

    def tearDown(self):
        self.browser.close()
        self.p.__exit__(None, None, None)

    def test_all_five_review_modes_write_through_shared_evidence_hook(self):
        page = self.page
        page.evaluate("""
          (() => {
            window.__syncedGrades = [];
            window.apiSyncGrade = function(itemId, grade) {
              window.__syncedGrades.push({itemId: itemId, grade: grade, stack: (new Error()).stack});
            };
          })();
        """)
        initial_sync = page.evaluate("({events: window.__syncedGrades, records: rec, localKeys: Object.keys(localStorage)})")
        self.assertEqual(
            len(initial_sync["events"]), 0,
            "unexpected sync before navigation: " + json.dumps(initial_sync, ensure_ascii=False),
        )
        page.locator('.nav button[onclick="go(1)"]').click()
        modes = ["dictation", "cloze", "choice", "judge", "flash"]
        self.assertEqual(
            page.evaluate("window.__syncedGrades.length"), 0,
            "unexpected sync when opening review: " + page.evaluate("JSON.stringify(window.__syncedGrades)"),
        )

        for index, mode in enumerate(modes):
            page.locator("#modeSw span").nth(index).click()

            if mode == "dictation":
                page.locator("#my").fill("A deliberately incomplete answer.")
                page.locator("#mainBtn").click()
            elif mode == "cloze":
                page.locator("#mainBtn").click()
                page.locator("#clozeLine .cmask").first.wait_for(state="visible")
            elif mode == "choice":
                page.locator("#quizBox .qz-opt").first.click()
            elif mode == "judge":
                page.locator("#quizBox .qz-yn button").first.click()
            else:
                page.locator("#fc").click()

            page.locator("#reveal.show").wait_for(state="visible")
            page.locator("#reveal .rate button").first.click()
            page.wait_for_function(
                "(n) => window.__syncedGrades.length >= n",
                arg=index + 1,
                timeout=3000,
            )
            # The next item is loaded one second after a saved rating.
            page.wait_for_timeout(1050)
            count_after_mode = page.evaluate("window.__syncedGrades.length")
            self.assertEqual(
                count_after_mode, index + 1,
                f"mode {mode} caused unexpected evidence count: {page.evaluate('JSON.stringify(window.__syncedGrades)')}",
            )

        result = page.evaluate("({count: window.__syncedGrades.length, grades: window.__syncedGrades, records: rec.length})")
        self.assertEqual(result["count"], 5, result)
        self.assertEqual([x["grade"] for x in result["grades"]], [0, 0, 0, 0, 0])
        self.assertGreaterEqual(result["records"], 5)
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

    def test_backup_restore_rebuilds_photo_bank_and_clear_removes_it(self):
        page = self.page
        phrase = {
            "t": "学术语域",
            "b": "The original phrasing is awkward.",
            "g": "The revised phrasing is natural.",
            "w": "A test-only explanation.",
            "cn": "测试导入的中文提示",
            "photo": 1,
            "src": "photo",
            "ts": 1730000000000,
        }
        backup = {
            "app": "ielts-forgetting-kt",
            "version": 1,
            "exported": "2026-12-17T00:00:00Z",
            "data": {
                "kt_v2": "[]",
                "kt_checkin": "[]",
                "kt_phrase_rec": "[]",
                "kt_photo": json.dumps([phrase], ensure_ascii=False),
                "kt_ai_cache": "{}",
            },
        }
        page.locator("#importFile").set_input_files({
            "name": "restore-test.json",
            "mimeType": "application/json",
            "buffer": json.dumps(backup, ensure_ascii=False).encode("utf-8"),
        })
        page.wait_for_function("BANK.some(item => item.photo && item.b === 'The original phrasing is awkward.')")
        self.assertEqual(
            page.evaluate("allNotes().find(note => note.id === 'imp_学术语域').idx.length"),
            1,
        )
        self.assertIsNotNone(page.evaluate("localStorage.getItem('kt_photo')"))

        page.on("dialog", lambda dialog: dialog.accept())
        page.evaluate("clearData()")
        self.assertEqual(page.evaluate("BANK.filter(item => item.photo).length"), 0)
        self.assertIsNone(page.evaluate("localStorage.getItem('kt_photo')"))
        self.assertEqual(page.evaluate("rec.length"), 0)
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

    def test_invalid_backup_shape_rolls_back_existing_local_data(self):
        page = self.page
        page.evaluate("localStorage.setItem('kt_photo', '[{\"t\":\"keep\"}]')")
        malformed = {
            "app": "ielts-forgetting-kt",
            "version": 1,
            "data": {
                "kt_v2": "{}",
                "kt_checkin": "[]",
                "kt_phrase_rec": "[]",
                "kt_photo": "[]",
                "kt_ai_cache": "{}",
            },
        }
        page.on("dialog", lambda dialog: dialog.accept())
        page.locator("#importFile").set_input_files({
            "name": "bad-shape.json",
            "mimeType": "application/json",
            "buffer": json.dumps(malformed).encode("utf-8"),
        })
        page.wait_for_function("document.getElementById('importFile').value === ''")
        self.assertEqual(page.evaluate("localStorage.getItem('kt_photo')"), '[{"t":"keep"}]')
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

    def test_storage_quota_failure_rolls_back_record_and_skips_api_sync(self):
        result = self.page.evaluate("""
          (() => {
            const original = Storage.prototype.setItem;
            let apiCalls = 0;
            window.apiSyncGrade = () => { apiCalls += 1; };
            const before = rec.length;
            Storage.prototype.setItem = function(key, value) {
              if (key === 'kt_v2') throw new DOMException('quota', 'QuotaExceededError');
              return original.call(this, key, value);
            };
            let saved;
            try { saved = writeGrade(0, 2, 'test'); }
            finally { Storage.prototype.setItem = original; }
            return {saved, before, after: rec.length, apiCalls};
          })()
        """)
        self.assertIsNone(result["saved"])
        self.assertEqual(result["before"], result["after"])
        self.assertEqual(result["apiCalls"], 0)
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")


    def test_app_starts_when_browser_blocks_local_storage(self):
        page = self.browser.new_page(viewport={"width": 390, "height": 844})
        page_errors = []
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        page.add_init_script("""
          const blocked = () => { throw new DOMException('blocked', 'SecurityError'); };
          Storage.prototype.getItem = blocked;
          Storage.prototype.setItem = blocked;
          Storage.prototype.removeItem = blocked;
        """)
        page.goto(BASE_URL, wait_until="domcontentloaded")
        page.locator(".nav button").first.wait_for(state="visible")
        labels = [text.strip() for text in page.locator(".nav button").all_text_contents()]
        self.assertEqual(labels, ["今日", "复习", "资料", "数据"])
        self.assertEqual(page_errors, [], "uncaught errors when browser storage is blocked")
        page.close()

    def test_cloud_ai_consent_does_not_enable_when_storage_write_fails(self):
        page = self.browser.new_page(viewport={"width": 1280, "height": 800})
        page.add_init_script("""
          const original = Storage.prototype.setItem;
          Storage.prototype.setItem = function(key, value) {
            if (key === 'kt_ai_cloud') throw new DOMException('quota', 'QuotaExceededError');
            return original.call(this, key, value);
          };
        """)
        page.goto(BASE_URL, wait_until="domcontentloaded")
        result = page.evaluate("""
          (() => {
            const before = AI_ALLOW_CLOUD;
            setCloudAI(true);
            return {before, after: AI_ALLOW_CLOUD, stored: localStorage.getItem('kt_ai_cloud')};
          })()
        """)
        self.assertFalse(result["before"])
        self.assertFalse(result["after"])
        self.assertIsNone(result["stored"])
        page.close()

    def test_csv_import_deduplicates_and_exports_user_notes(self):
        page = self.page
        csv_text = (
            'category,original,corrected,explanation,translation,source,timestamp\r\n'
            '"时态","He go to school.","He goes to school.",'
            '"第三人称单数","他去上学","manual",1730000000000\r\n'
        )
        upload = {
            "name": "custom-vocabulary.csv",
            "mimeType": "text/csv",
            "buffer": csv_text.encode("utf-8"),
        }
        page.on("dialog", lambda dialog: dialog.accept())
        page.locator("#importCsvFile").set_input_files(upload)
        page.wait_for_function(
            "BANK.filter(item => item.photo && item.b === 'He go to school.').length === 1"
        )
        page.locator("#importCsvFile").set_input_files(upload)
        page.wait_for_timeout(150)
        self.assertEqual(
            page.evaluate("BANK.filter(item => item.photo && item.b === 'He go to school.').length"),
            1,
        )
        with page.expect_download() as download_info:
            page.evaluate("exportCsv()")
        download = download_info.value
        exported = Path(download.path()).read_text(encoding="utf-8-sig")
        self.assertIn("He go to school.", exported)
        self.assertIn("He goes to school.", exported)
        self.assertIn("第三人称单数", exported)
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

if __name__ == "__main__":
    unittest.main()
