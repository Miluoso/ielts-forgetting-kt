from __future__ import annotations

import os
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
PORT = 8899
BASE_URL = f"http://{HOST}:{PORT}/index.html"


@unittest.skipIf(sync_playwright is None, "Playwright is installed in CI only")
class BrowserSmokeTests(unittest.TestCase):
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

    def test_four_tabs_and_learning_view_render_without_page_errors(self):
        page_errors = []
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda error: page_errors.append(str(error)))
            page.goto(BASE_URL, wait_until="domcontentloaded")
            page.locator(".nav button").first.wait_for(state="visible")

            labels = [text.strip() for text in page.locator(".nav button").all_text_contents()]
            self.assertEqual(labels, ["今日", "复习", "资料", "数据"])

            for action, view_id in [("go(0)", "v0"), ("go(1)", "v1"), ("go(3)", "v3"), ("go(2)", "v2")]:
                page.locator(f'.nav button[onclick="{action}"]').click()
                page.locator(f"#{view_id}.on").wait_for(state="attached")

            # Return to Today and exercise the learning sub-view if present.
            page.locator('.nav button[onclick="go(0)"]').click()
            learn_button = page.locator('[onclick="goLearn()"]')
            if learn_button.count():
                learn_button.first.click()
                page.locator("#v4.on").wait_for(state="attached")
                page.locator("#learnRoot .learn-back").first.wait_for(state="visible")
                page.locator("#learnRoot .learn-back").first.click()
                page.locator("#v0.on").wait_for(state="attached")

            self.assertEqual(page_errors, [], "uncaught browser JavaScript errors")
            browser.close()

    def test_touch_navigation_has_no_horizontal_overflow_on_narrow_screens(self):
        page_errors = []
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                viewport={"width": 390, "height": 844},
                is_mobile=True,
                has_touch=True,
            )
            page = context.new_page()
            page.on("pageerror", lambda error: page_errors.append(str(error)))
            page.goto(BASE_URL, wait_until="domcontentloaded")
            page.locator(".nav button").first.wait_for(state="visible")

            for width in [320, 360, 390, 768]:
                page.set_viewport_size({"width": width, "height": 844})
                for action, view_id in [
                    ("go(0)", "v0"),
                    ("go(1)", "v1"),
                    ("go(3)", "v3"),
                    ("go(2)", "v2"),
                ]:
                    page.locator(f'.nav button[onclick="{action}"]').tap()
                    page.locator(f"#{view_id}.on").wait_for(state="attached")
                    metrics = page.evaluate("""
                      (() => {
                        const root = document.documentElement;
                        const nav = document.querySelector(".nav");
                        const navRect = nav.getBoundingClientRect();
                        const buttons = Array.from(nav.querySelectorAll("button")).map((button) => {
                          const r = button.getBoundingClientRect();
                          return {left: r.left, right: r.right, width: r.width, height: r.height};
                        });
                        return {
                          viewport: root.clientWidth,
                          documentWidth: root.scrollWidth,
                          navLeft: navRect.left,
                          navRight: navRect.right,
                          buttons
                        };
                      })()
                    """)
                    self.assertLessEqual(
                        metrics["documentWidth"], width + 1,
                        f"horizontal document overflow at {width}px in {view_id}: {metrics}",
                    )
                    self.assertGreaterEqual(metrics["navLeft"], -1, metrics)
                    self.assertLessEqual(metrics["navRight"], width + 1, metrics)
                    for index, button in enumerate(metrics["buttons"]):
                        self.assertGreaterEqual(button["height"], 40, metrics)
                        self.assertGreater(button["width"], 0, metrics)
                        if index:
                            self.assertGreaterEqual(
                                button["left"], metrics["buttons"][index - 1]["right"] - 1,
                                f"navigation buttons overlap at {width}px: {metrics}",
                            )

            self.assertEqual(page_errors, [], "uncaught browser JavaScript errors")
            browser.close()

    def test_desktop_and_mobile_viewports_remain_operable(self):
        page_errors = []
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.on("pageerror", lambda error: page_errors.append(str(error)))
            page.goto(BASE_URL, wait_until="domcontentloaded")
            for viewport in [{"width": 1440, "height": 900}, {"width": 768, "height": 1024}, {"width": 390, "height": 844}]:
                page.set_viewport_size(viewport)
                page.locator(".nav button").first.wait_for(state="visible")
                page.locator('.nav button[onclick="go(1)"]').click()
                page.locator("#v1.on").wait_for(state="attached")
                page.locator('.nav button[onclick="go(0)"]').click()
                page.locator("#v0.on").wait_for(state="attached")
            self.assertEqual(page_errors, [], "uncaught browser JavaScript errors")
            browser.close()


if __name__ == "__main__":
    unittest.main()