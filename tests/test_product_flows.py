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
                "kt_library_meta_v1": json.dumps({
                    "favorites": {"item:0": True},
                    "tags": {"item:0": ["grammar", "idiom"]},
                    "decks": [{"id": "deck_test", "name": "Test deck", "items": ["item:0"]}],
                }, ensure_ascii=False),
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
        library_meta = page.evaluate("loadLibraryMeta()")
        self.assertTrue(library_meta["favorites"]["item:0"])
        self.assertEqual(library_meta["tags"]["item:0"], ["grammar", "idiom"])
        self.assertEqual(library_meta["decks"][0]["name"], "Test deck")
        page.evaluate("""
          (() => {
            localStorage.setItem('kt_focus_sessions', JSON.stringify([{
              id: 'focus_abc12345_done',
              started_ts: 1730000000000,
              completed_ts: 1730001500000,
              duration_sec: 1500
            }]));
            localStorage.setItem('kt_focus_state', JSON.stringify({
              status: 'paused',
              session_id: 'focus_abc12345_active',
              started_ts: 1730002000000,
              duration_sec: 1500,
              remaining_sec: 600,
              end_ts: null
            }));
          })()
        """)
        self.assertEqual(page.evaluate("focusSessions().length"), 1)

        page.on("dialog", lambda dialog: dialog.accept())
        page.evaluate("clearData()")
        self.assertEqual(page.evaluate("BANK.filter(item => item.photo).length"), 0)
        self.assertIsNone(page.evaluate("localStorage.getItem('kt_photo')"))
        self.assertIsNone(page.evaluate("localStorage.getItem('kt_focus_sessions')"))
        self.assertIsNone(page.evaluate("localStorage.getItem('kt_focus_state')"))
        self.assertEqual(page.evaluate("focusSessions().length"), 0)
        self.assertEqual(page.evaluate("focusState"), None)
        self.assertIn("记录 · 0", page.locator("#focusHistoryBtn").inner_text())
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



    def test_legacy_backup_without_library_metadata_preserves_newer_local_state(self):
        page = self.page
        existing = {
            "favorites": {"item:0": True},
            "tags": {"item:0": ["grammar"]},
            "decks": [{"id": "deck_keep", "name": "Keep me", "items": ["item:0"]}],
        }
        existing_focus_sessions = [{
            "id": "focus_abc12345_keepme",
            "started_ts": 1730000000000,
            "completed_ts": 1730001500000,
            "duration_sec": 1500,
        }]
        existing_focus_state = {
            "status": "paused",
            "session_id": "focus_abc12345_paused",
            "started_ts": 1730002000000,
            "duration_sec": 1500,
            "remaining_sec": 900,
            "end_ts": None,
        }
        page.evaluate(
            """(value) => {
              localStorage.setItem('kt_library_meta_v1', JSON.stringify(value.library));
              localStorage.setItem('kt_focus_sessions', JSON.stringify(value.sessions));
              localStorage.setItem('kt_focus_state', JSON.stringify(value.state));
            }""",
            {"library": existing, "sessions": existing_focus_sessions, "state": existing_focus_state},
        )
        legacy_backup = {
            "app": "ielts-forgetting-kt",
            "version": 1,
            "data": {
                "kt_v2": "[]",
                "kt_checkin": "[]",
                "kt_phrase_rec": "[]",
                "kt_photo": "[]",
                "kt_ai_cache": "{}",
            },
        }
        page.on("dialog", lambda dialog: dialog.accept())
        page.locator("#importFile").set_input_files({
            "name": "legacy-backup.json",
            "mimeType": "application/json",
            "buffer": json.dumps(legacy_backup).encode("utf-8"),
        })
        page.wait_for_function("document.getElementById('todayStat').textContent.includes('restored')")
        restored = page.evaluate("""({
          library: loadLibraryMeta(),
          sessions: focusSessions(),
          state: JSON.parse(localStorage.getItem('kt_focus_state'))
        })""")
        self.assertTrue(restored["library"]["favorites"]["item:0"])
        self.assertEqual(restored["library"]["tags"]["item:0"], ["grammar"])
        self.assertEqual(restored["library"]["decks"][0]["id"], "deck_keep")
        self.assertEqual(restored["sessions"], existing_focus_sessions)
        self.assertEqual(restored["state"]["session_id"], "focus_abc12345_paused")
        self.assertEqual(restored["state"]["remaining_sec"], 900)
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

    def test_library_favorites_tags_and_custom_decks_share_stable_item_ids(self):
        page = self.page
        page.locator('.nav button[onclick="go(3)"]').click()
        result = page.evaluate("""
          (() => {
            const id = createLibraryDeck('Weekly review');
            toggleFavorite(0);
            setItemTags(0, 'grammar, verb');
            setDeckMembership(0, id, true);
            return {
              id,
              favorite: findNote('favorites').idx.includes(0),
              tags: findNote('tag_grammar').idx.includes(0),
              deck: findNote('deck_' + id).idx.includes(0),
              totalBuiltins: allLibraryIndices().length
            };
          })()
        """)
        self.assertTrue(result["favorite"], result)
        self.assertTrue(result["tags"], result)
        self.assertTrue(result["deck"], result)
        self.assertGreater(result["totalBuiltins"], 1000, result)
        page.evaluate("openNote('favorites')")
        self.assertEqual(page.locator("#libRoot .lib-fav").get_attribute("aria-pressed"), "true")
        self.assertIn("朗读", page.locator("#libRoot .lib-speak").first.inner_text())
        page.evaluate("(id) => openNote('deck_' + id)", result["id"])
        self.assertEqual(page.locator("#libRoot .lib-delete-deck").count(), 1)
        page.on("dialog", lambda dialog: dialog.accept())
        page.locator("#libRoot .lib-delete-deck").click()
        page.wait_for_function(
            "(id) => !allNotes().some(note => note.id === 'deck_' + id)",
            arg=result["id"],
        )
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

    def test_device_speech_synthesis_is_user_triggered_and_stops_on_navigation(self):
        page = self.page
        result = page.evaluate("""
          (() => {
            const synth = {
              cancelCount: 0, spoken: null,
              cancel() { this.cancelCount += 1; },
              getVoices() { return [{lang: 'en-GB', name: 'Test English'}]; },
              speak(utterance) { this.spoken = utterance; }
            };
            Object.defineProperty(window, 'speechSynthesis', {
              configurable: true, value: synth
            });
            window.SpeechSynthesisUtterance = function(text) { this.text = text; };
            speakItem(0);
            const afterSpeak = {
              count: synth.cancelCount,
              text: synth.spoken.text,
              lang: synth.spoken.lang,
              voice: synth.spoken.voice && synth.spoken.voice.lang
            };
            go(0);
            return {afterSpeak, afterNavigation: synth.cancelCount};
          })()
        """)
        self.assertEqual(result["afterSpeak"]["count"], 1)
        self.assertTrue(result["afterSpeak"]["text"])
        self.assertEqual(result["afterSpeak"]["lang"], "en-GB")
        self.assertEqual(result["afterSpeak"]["voice"], "en-GB")
        self.assertEqual(result["afterNavigation"], 2)
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

    def test_xlsx_import_reuses_csv_validation_and_xlsx_export_is_user_data_only(self):
        page = self.page
        page.evaluate("""
          (() => {
            window.__xlsxCsv = [
              'category,original,corrected,explanation,translation,source,timestamp',
              '"搭配错误","He did a decision.","He made a decision.","verb collocation","他做了决定","xlsx",1730000000000'
            ].join('\\r\\n');
            window.XLSX = {
              read() {
                return {SheetNames: ['Vocabulary'], Sheets: {Vocabulary: {'!ref': 'A1:G2'}}};
              },
              utils: {
                decode_range() { return {s: {r: 0, c: 0}, e: {r: 1, c: 6}}; },
                encode_cell() { return 'A1'; },
                sheet_to_csv() { return window.__xlsxCsv; },
                aoa_to_sheet(rows) { return {rows}; },
                book_new() { return {}; },
                book_append_sheet(book, sheet) { book.sheet = sheet; }
              },
              writeFile(book, filename) {
                window.__xlsxExport = {filename, rows: book.sheet.rows};
              }
            };
          })()
        """)
        page.on("dialog", lambda dialog: dialog.accept())
        page.locator("#importXlsxFile").set_input_files({
            "name": "vocabulary.xlsx",
            "mimeType": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "buffer": b"mock xlsx bytes",
        })
        page.wait_for_function(
            "BANK.some(item => item.photo && item.b === 'He did a decision.')"
        )
        page.evaluate("exportXlsx()")
        page.wait_for_function("Boolean(window.__xlsxExport)")
        exported = page.evaluate("window.__xlsxExport")
        self.assertEqual(exported["filename"].split(".")[-1], "xlsx")
        self.assertEqual(len(exported["rows"]), 2, exported)
        self.assertIn("He did a decision.", exported["rows"][1])
        self.assertNotIn(
            "As society has developed, living standards have improved.",
            json.dumps(exported["rows"]),
        )
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")



    def test_speech_recognition_displays_provider_processing_notice(self):
        page = self.browser.new_page(viewport={"width": 390, "height": 844})
        page_errors = []
        page.on("pageerror", lambda error: page_errors.append(str(error)))
        page.add_init_script("""
          window.SpeechRecognition = function() {
            this.start = function() {};
            this.stop = function() {};
          };
        """)
        page.goto(BASE_URL, wait_until="domcontentloaded")
        page.evaluate("goLearn(); openLearnCell(0)")
        note = page.locator(".speech-privacy")
        note.wait_for(state="visible")
        self.assertIn("可能将音频发送给服务提供方", note.inner_text())
        self.assertEqual(page_errors, [], "uncaught browser JavaScript errors")
        page.close()

    def test_xlsx_formula_cells_are_rejected_before_import(self):
        page = self.page
        dialogs = []
        page.on("dialog", lambda dialog: (dialogs.append(dialog.message), dialog.accept()))
        page.evaluate("""
          window.XLSX = {
            read() {
              return {
                SheetNames: ['Vocabulary'],
                Sheets: {Vocabulary: {'!ref': 'A1', A1: {t: 'n', v: 2, f: '1+1'}}}
              };
            },
            utils: {
              decode_range() { return {s: {r: 0, c: 0}, e: {r: 0, c: 0}}; },
              encode_cell() { return 'A1'; },
              sheet_to_csv() { throw new Error('must not convert a formula workbook'); }
            }
          };
        """)
        before = page.evaluate("BANK.filter(item => item.photo).length")
        page.locator("#importXlsxFile").set_input_files({
            "name": "formula.xlsx",
            "mimeType": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "buffer": b"mock formula workbook",
        })
        page.wait_for_function("document.getElementById('importXlsxFile').value === ''")
        after = page.evaluate("BANK.filter(item => item.photo).length")
        self.assertEqual(before, after)
        self.assertTrue(any("公式" in message for message in dialogs), dialogs)
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

    def test_library_management_controls_remain_usable_on_narrow_screens(self):
        page = self.page
        page.set_viewport_size({"width": 320, "height": 780})
        page.locator('.nav button[onclick="go(3)"]').click()
        page.evaluate("""
          (() => {
            const id = createLibraryDeck('Mobile review');
            toggleFavorite(0);
            setItemTags(0, 'mobile');
            setDeckMembership(0, id, true);
            openNote('builtin');
          })()
        """)
        metrics = page.evaluate("""
          (() => {
            const root = document.getElementById('libRoot');
            const fav = root.querySelector('.lib-fav');
            const speak = root.querySelector('.lib-speak');
            const input = root.querySelector('.lib-tags input');
            return {
              rootWidth: root.clientWidth,
              rootScrollWidth: root.scrollWidth,
              viewportWidth: document.documentElement.clientWidth,
              favoriteHeight: fav.getBoundingClientRect().height,
              speakHeight: speak.getBoundingClientRect().height,
              tagInputWidth: input.getBoundingClientRect().width,
              pageScrollWidth: document.documentElement.scrollWidth
            };
          })()
        """)
        self.assertLessEqual(metrics["rootScrollWidth"], metrics["rootWidth"] + 1, metrics)
        self.assertLessEqual(metrics["pageScrollWidth"], metrics["viewportWidth"] + 1, metrics)
        self.assertGreaterEqual(metrics["favoriteHeight"], 24, metrics)
        self.assertGreaterEqual(metrics["speakHeight"], 24, metrics)
        self.assertGreater(metrics["tagInputWidth"], 80, metrics)
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")



    def test_focus_timer_persists_pause_resume_and_records_completion_once(self):
        page = self.page
        result = page.evaluate("""
          (() => {
            let now = Date.now();
            Date.now = () => now;
            window.__advanceFocusClock = (milliseconds) => { now += milliseconds; };
            window.__focusTickCallback = null;
            window.setInterval = (callback) => {
              window.__focusTickCallback = callback;
              return 9876;
            };
            window.clearInterval = () => {};
            goLearn();
            focusToggle();
            const initial = JSON.parse(localStorage.getItem('kt_focus_state'));
            window.__advanceFocusClock(5 * 60 * 1000);
            window.__focusTickCallback();
            focusToggle();
            const paused = JSON.parse(localStorage.getItem('kt_focus_state'));
            const sessionsWhilePaused = focusSessions().length;
            focusResetRuntime();
            focusRestore();
            const restored = {
              state: JSON.parse(localStorage.getItem('kt_focus_state')),
              button: document.getElementById('focusBtn').textContent
            };
            focusToggle();
            const resumed = JSON.parse(localStorage.getItem('kt_focus_state'));
            window.__advanceFocusClock(resumed.remaining_sec * 1000 + 1000);
            window.__focusTickCallback();
            const sessions = JSON.parse(localStorage.getItem('kt_focus_sessions') || '[]');
            window.__focusTickCallback();
            toggleFocusHistory();
            return {
              initial, paused, sessionsWhilePaused, restored, resumed, sessions,
              stateAfterFinish: localStorage.getItem('kt_focus_state'),
              historyText: document.getElementById('focusHistoryPanel').innerText,
              expanded: document.getElementById('focusHistoryBtn').getAttribute('aria-expanded')
            };
          })()
        """)
        self.assertEqual(result["initial"]["status"], "running", result)
        self.assertEqual(result["paused"]["status"], "paused", result)
        self.assertEqual(result["sessionsWhilePaused"], 0, result)
        self.assertGreater(result["paused"]["remaining_sec"], 0, result)
        self.assertLess(result["paused"]["remaining_sec"], 1500, result)
        self.assertEqual(result["restored"]["state"]["status"], "paused", result)
        self.assertEqual(result["restored"]["button"], "继续", result)
        self.assertEqual(result["resumed"]["status"], "running", result)
        self.assertEqual(len(result["sessions"]), 1, result)
        self.assertEqual(result["sessions"][0]["duration_sec"], 1500, result)
        self.assertIsNone(result["stateAfterFinish"], result)
        self.assertIn("不代表应用验证了实际学习时长", result["historyText"])
        self.assertEqual(result["expanded"], "true")
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

    def test_expired_running_focus_timer_is_completed_once_on_restore(self):
        page = self.page
        result = page.evaluate("""
          (() => {
            const now = Date.now();
            Date.now = () => now;
            window.setInterval = () => 9876;
            window.clearInterval = () => {};
            const state = {
              status: 'running',
              session_id: 'focus_abc12345_expired',
              started_ts: now - 1501000,
              duration_sec: 1500,
              remaining_sec: 1,
              end_ts: now - 1000
            };
            localStorage.setItem('kt_focus_state', JSON.stringify(state));
            focusRestore();
            const first = focusSessions();
            focusRestore();
            return {
              sessions: focusSessions(),
              countAfterFirst: first.length,
              state: localStorage.getItem('kt_focus_state')
            };
          })()
        """)
        self.assertEqual(result["countAfterFirst"], 1, result)
        self.assertEqual(len(result["sessions"]), 1, result)
        self.assertEqual(result["sessions"][0]["id"], "focus_abc12345_expired", result)
        self.assertIsNone(result["state"], result)
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

    def test_focus_timer_export_includes_state_and_completed_history(self):
        page = self.page
        page.evaluate("""
          (() => {
            localStorage.setItem('kt_focus_sessions', JSON.stringify([{
              id:'focus_abc12345_backup',
              started_ts:1730000000000,
              completed_ts:1730001500000,
              duration_sec:1500
            }]));
            localStorage.setItem('kt_focus_state', JSON.stringify({
              status:'paused',
              session_id:'focus_abc12345_paused',
              started_ts:1730002000000,
              duration_sec:1500,
              remaining_sec:800,
              end_ts:null
            }));
          })()
        """)
        with page.expect_download() as download_info:
            page.evaluate("exportData()")
        backup = json.loads(Path(download_info.value.path()).read_text(encoding="utf-8"))
        self.assertIn("kt_focus_sessions", backup["data"])
        self.assertIn("kt_focus_state", backup["data"])
        self.assertEqual(json.loads(backup["data"]["kt_focus_sessions"])[0]["duration_sec"], 1500)
        self.assertEqual(json.loads(backup["data"]["kt_focus_state"])["remaining_sec"], 800)
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

    def test_focus_timer_backup_validation_rejects_inconsistent_timestamps(self):
        bad = [{
            "id": "focus_abc12345_bad",
            "started_ts": 1730001500000,
            "completed_ts": 1730000000000,
            "duration_sec": 1500,
        }]
        with self.assertRaises(Exception):
            self.page.evaluate(
                "(value) => validateBackupValue('kt_focus_sessions', JSON.stringify(value))",
                bad,
            )
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

    def test_focus_timer_completes_when_returning_from_background(self):
        page = self.page
        result = page.evaluate("""
          (() => {
            let now = Date.now();
            Date.now = () => now;
            window.setInterval = () => 9876;
            window.clearInterval = () => {};
            goLearn();
            focusToggle();
            now += 1501 * 1000;
            document.dispatchEvent(new Event('visibilitychange'));
            return {
              sessions: focusSessions(),
              state: localStorage.getItem('kt_focus_state')
            };
          })()
        """)
        self.assertEqual(len(result["sessions"]), 1, result)
        self.assertIsNone(result["state"], result)
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

    def test_focus_completion_pending_is_retried_after_storage_recovers(self):
        page = self.page
        result = page.evaluate("""
          (() => {
            const now = Date.now();
            Date.now = () => now;
            const originalSetItem = Storage.prototype.setItem;
            window.setInterval = () => 9876;
            window.clearInterval = () => {};
            const state = {
              status: 'running',
              session_id: 'focus_abc12345_pending',
              started_ts: now - 1501000,
              duration_sec: 1500,
              remaining_sec: 1,
              end_ts: now - 1000
            };
            localStorage.setItem('kt_focus_state', JSON.stringify(state));
            Storage.prototype.setItem = function(key, value) {
              if (key === 'kt_focus_sessions') throw new Error('simulated quota');
              return originalSetItem.call(this, key, value);
            };
            focusRestore();
            const pending = JSON.parse(localStorage.getItem('kt_focus_state'));
            const firstCount = focusSessions().length;
            Storage.prototype.setItem = originalSetItem;
            focusRestore();
            return {
              pending,
              firstCount,
              sessions: focusSessions(),
              activeState: localStorage.getItem('kt_focus_state')
            };
          })()
        """)
        self.assertEqual(result["pending"]["status"], "complete_pending", result)
        self.assertEqual(result["firstCount"], 0, result)
        self.assertEqual(len(result["sessions"]), 1, result)
        self.assertEqual(result["sessions"][0]["id"], "focus_abc12345_pending", result)
        self.assertIsNone(result["activeState"], result)
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

    def test_focus_timer_backup_validation_rejects_invalid_history(self):
        result = self.page.evaluate("""
          (() => {
            try {
              validateBackupValue('kt_focus_sessions', JSON.stringify([{id:'bad',duration_sec:10}]));
              return false;
            } catch (error) {
              return true;
            }
          })()
        """)
        self.assertTrue(result)
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")



    def test_csv_formula_escape_roundtrip_handles_leading_whitespace(self):
        page = self.page
        encoded = page.evaluate("""
          (() => ['=1+1', ' +SUM(A1:A2)', '-1', '@name'].map(value => ({
            value,
            cell: csvCell(value),
            parsed: parseCsv(csvCell(value))[0][0]
          })))()
        """)
        for item in encoded:
            self.assertTrue(item["cell"].startswith('"'), item)
            self.assertEqual(item["parsed"], "'" + item["value"], item)

        csv_text = (
            'category,original,corrected,explanation,translation\\r\\n'
            '"Imported","\'  =1+1","A normal corrected sentence.","test","","'
        )
        page.on("dialog", lambda dialog: dialog.accept())
        page.locator("#importCsvFile").set_input_files({
            "name": "spreadsheet-safe-roundtrip.csv",
            "mimeType": "text/csv",
            "buffer": csv_text.encode("utf-8"),
        })
        page.wait_for_function(
            "BANK.some(item => item.photo && item.b === '=1+1')"
        )
        self.assertFalse(
            page.evaluate("BANK.some(item => item.photo && item.b === \"'=1+1\")")
        )
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")


    def test_library_navigation_uses_delegated_click_and_keyboard_events(self):
        page = self.page
        page.locator('.nav button[onclick="go(3)"]').click()
        root = page.locator("#libRoot")
        card = root.locator(".lib-card").first
        self.assertIsNone(card.get_attribute("onclick"))
        self.assertEqual(card.get_attribute("data-lib-action"), "open-note")
        self.assertEqual(
            page.evaluate("escAttr('id\" data-x=\"injected&')"),
            "id&quot; data-x=&quot;injected&amp;",
        )
        card.focus()
        card.press("Enter")
        page.locator("#libRoot .nd-title").wait_for(state="visible")
        back = page.locator("#libRoot .nd-back")
        self.assertIsNone(back.get_attribute("onclick"))
        back.focus()
        back.press("Space")
        page.locator("#libRoot .lib-grid").wait_for(state="visible")
        page.evaluate("renderLib(); renderLib()")
        self.assertEqual(
            page.evaluate("document.getElementById('libRoot').dataset.libraryEventsBound"),
            "1",
        )
        page.locator("#libRoot .lib-card").first.click()
        page.locator("#libRoot .nd-title").wait_for(state="visible")
        self.assertEqual(self.page_errors, [], "uncaught browser JavaScript errors")

if __name__ == "__main__":
    unittest.main()
