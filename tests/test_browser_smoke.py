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


    def test_review_layout_orders_category_filters_before_practice_on_mobile(self):
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(BASE_URL, wait_until="domcontentloaded")
            page.locator('.nav button[onclick="go(1)"]').click()
            desktop = page.evaluate("""
              (() => {
                const rail = document.querySelector("#v1 .rail").getBoundingClientRect();
                const stage = document.querySelector("#v1 .stage").getBoundingClientRect();
                return {railLeft: rail.left, stageRight: stage.right};
              })()
            """)
            self.assertGreater(desktop["railLeft"], desktop["stageRight"] - 1, desktop)
            page.set_viewport_size({"width": 390, "height": 844})
            mobile = page.evaluate("""
              (() => {
                const rail = document.querySelector("#v1 .rail").getBoundingClientRect();
                const stage = document.querySelector("#v1 .stage").getBoundingClientRect();
                return {railTop: rail.top, railBottom: rail.bottom, stageTop: stage.top};
              })()
            """)
            self.assertLess(mobile["railTop"], mobile["stageTop"], mobile)
            self.assertLessEqual(mobile["railBottom"], mobile["stageTop"] + 1, mobile)
            browser.close()

    def test_library_grid_uses_content_fitted_columns_and_legible_metadata(self):
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(BASE_URL, wait_until="domcontentloaded")
            page.locator('.nav button[onclick="go(3)"]').click()
            page.locator("#libRoot .lib-card").first.wait_for(state="visible")
            metrics = page.evaluate("""
              (() => {
                const grid = document.querySelector("#libRoot .lib-grid");
                const meta = document.querySelector("#libRoot .lib-card .meta");
                const title = document.querySelector("#libRoot .lib-card .tt");
                return {
                  columns: getComputedStyle(grid).gridTemplateColumns.split(" ").length,
                  metaFont: parseFloat(getComputedStyle(meta).fontSize),
                  titleFont: parseFloat(getComputedStyle(title).fontSize),
                  documentWidth: document.documentElement.scrollWidth,
                  viewportWidth: document.documentElement.clientWidth
                };
              })()
            """)
            self.assertEqual(metrics["columns"], 4, metrics)
            self.assertGreaterEqual(metrics["metaFont"], 11, metrics)
            self.assertGreater(metrics["titleFont"], metrics["metaFont"], metrics)
            self.assertLessEqual(metrics["documentWidth"], metrics["viewportWidth"] + 1, metrics)
            browser.close()

    def test_custom_controls_are_keyboard_accessible_and_photo_dialog_closes_on_escape(self):
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 390, "height": 844})
            page.goto(BASE_URL, wait_until="domcontentloaded")
            review_link = page.locator('.today-subs [onclick="go(1)"]')
            self.assertEqual(review_link.get_attribute("role"), "button")
            self.assertEqual(review_link.get_attribute("tabindex"), "0")
            review_link.focus()
            review_link.press("Enter")
            page.locator("#v1.on").wait_for(state="attached")
            self.assertEqual(page.locator('.nav button[onclick="go(1)"]').get_attribute("aria-current"), "page")

            page.locator('.nav button[onclick="go(0)"]').click()
            import_link = page.locator('.today-subs [onclick="openPhoto()"]')
            import_link.focus()
            import_link.press("Enter")
            dialog = page.locator('#pmask [role="dialog"][aria-modal="true"]')
            dialog.wait_for(state="visible")
            close_button = page.locator("#pmask .px")
            self.assertEqual(close_button.get_attribute("aria-label"), "关闭导入窗口")
            page.keyboard.press("Escape")
            dialog.wait_for(state="hidden")
            browser.close()


    def test_data_dashboard_labels_and_summary_match_metric_denominators(self):
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(BASE_URL, wait_until="domcontentloaded")
            page.locator('.nav button[onclick="go(2)"]').click()
            page.evaluate("""
              (() => {
                const now = Date.now();
                const visibleDay = new Date(now - 30 * DAY);
                visibleDay.setHours(12, 0, 0, 0);
                const first = visibleDay.getTime();
                window.rec = [
                  {i: 0, g: 3, t: first},
                  {i: 0, g: 2, t: first + 3600000},
                  {i: 1, g: 1, t: now - 210 * DAY}
                ];
                renderBars();
                renderKpis();
                renderHeatmap();
              })()
            """)
            values = page.evaluate("""
              (() => ({
                events: document.querySelector("#kpiReviews").textContent,
                riskName: document.querySelector("#dataRiskName").textContent,
                riskValue: document.querySelector("#dataRiskValue").textContent,
                riskMeta: document.querySelector("#dataRiskMeta").textContent,
                priorityLabel: document.querySelector(".kpi-primary .k").textContent,
                streakLabel: document.querySelector(".kpi:last-child .k").textContent,
                heatmapSummary: document.querySelector("#hmStat").textContent
              }))()
            """)
            self.assertEqual(values["events"], "3", values)
            self.assertIn("条已练习", values["riskMeta"], values)
            self.assertNotEqual(values["riskName"], "暂无可比较的复习记录", values)
            self.assertIn("%", values["riskValue"], values)
            self.assertEqual(values["priorityLabel"], "REVIEW PRIORITY", values)
            self.assertEqual(values["streakLabel"], "CHECK-IN STREAK", values)
            self.assertIn("近 18 周 2 次复习", values["heatmapSummary"], values)
            self.assertIn("1 个有记录的日子", values["heatmapSummary"], values)
            browser.close()

    def test_data_secondary_sections_reflow_from_two_columns_to_one(self):
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(BASE_URL, wait_until="domcontentloaded")
            page.locator('.nav button[onclick="go(2)"]').click()
            desktop = page.evaluate("""
              (() => {
                const grid = document.querySelector("#v2 .data-secondary-grid");
                const mastery = document.querySelector("#v2 .mastery-wrap").getBoundingClientRect();
                const ledger = document.querySelector("#v2 .ledger-wrap").getBoundingClientRect();
                return {
                  columns: getComputedStyle(grid).gridTemplateColumns.split(" ").length,
                  masteryTop: mastery.top,
                  ledgerTop: ledger.top
                };
              })()
            """)
            self.assertEqual(desktop["columns"], 2, desktop)
            self.assertLess(abs(desktop["masteryTop"] - desktop["ledgerTop"]), 4, desktop)
            page.set_viewport_size({"width": 390, "height": 844})
            mobile = page.evaluate("""
              (() => {
                const grid = document.querySelector("#v2 .data-secondary-grid");
                const mastery = document.querySelector("#v2 .mastery-wrap").getBoundingClientRect();
                const ledger = document.querySelector("#v2 .ledger-wrap").getBoundingClientRect();
                return {
                  columns: getComputedStyle(grid).gridTemplateColumns.split(" ").length,
                  masteryBottom: mastery.bottom,
                  ledgerTop: ledger.top,
                  docWidth: document.documentElement.scrollWidth,
                  viewport: document.documentElement.clientWidth
                };
              })()
            """)
            self.assertEqual(mobile["columns"], 1, mobile)
            self.assertGreaterEqual(mobile["ledgerTop"], mobile["masteryBottom"], mobile)
            self.assertLessEqual(mobile["docWidth"], mobile["viewport"] + 1, mobile)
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



    def test_visual_qa_screenshots_for_all_views_and_reference_viewports(self):
        """Capture top/middle/bottom of each internal scroll view for manual review."""
        output_dir = ROOT / "artifacts" / "ui-qa"
        output_dir.mkdir(parents=True, exist_ok=True)
        page_errors = []
        viewports = [
            (320, 780),
            (390, 844),
            (768, 1024),
            (1024, 900),
            (1440, 900),
        ]
        routes = [
            ("today", "go(0)", "#v0.on"),
            ("review", "go(1)", "#v1.on"),
            ("library", "go(3)", "#v3.on"),
            ("data", "go(2)", "#v2.on"),
        ]
        captured = []
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
            page.emulate_media(color_scheme="light", reduced_motion="reduce")
            page.on("pageerror", lambda error: page_errors.append(str(error)))
            for width, height in viewports:
                page.set_viewport_size({"width": width, "height": height})
                page.goto(BASE_URL, wait_until="domcontentloaded")
                page.locator(".nav button").first.wait_for(state="visible")
                current_routes = list(routes)
                for name, action, selector in current_routes:
                    page.locator(f'.nav button[onclick="{action}"]').click()
                    view = page.locator(selector)
                    view.wait_for(state="visible")
                    metrics = view.evaluate("""
                      (el) => ({
                        clientWidth: el.clientWidth,
                        scrollWidth: el.scrollWidth,
                        clientHeight: el.clientHeight,
                        scrollHeight: el.scrollHeight
                      })
                    """)
                    self.assertLessEqual(
                        metrics["scrollWidth"],
                        metrics["clientWidth"] + 1,
                        f"{name} view overflows horizontally at {width}px: {metrics}",
                    )
                    max_scroll = max(0, metrics["scrollHeight"] - metrics["clientHeight"])
                    positions = [
                        ("top", 0),
                        ("middle", round(max_scroll / 2)),
                        ("bottom", max_scroll),
                    ]
                    seen_positions = set()
                    for segment, y in positions:
                        if y in seen_positions:
                            continue
                        seen_positions.add(y)
                        view.evaluate("(el, value) => { el.scrollTop = value; }", y)
                        page.screenshot(
                            path=str(output_dir / f"{width}x{height}-{name}-{segment}.png"),
                            full_page=False,
                            animations="disabled",
                            caret="hide",
                        )
                        captured.append((width, name, segment))
                    document_widths = page.evaluate("""
                      (() => ({
                        viewport: document.documentElement.clientWidth,
                        document: document.documentElement.scrollWidth,
                        body: document.body.scrollWidth
                      }))()
                    """)
                    self.assertLessEqual(
                        max(document_widths["document"], document_widths["body"]),
                        width + 1,
                        f"{name} document overflows at {width}px: {document_widths}",
                    )

                page.locator('.nav button[onclick="go(0)"]').click()
                learn_button = page.locator('[onclick="goLearn()"]').first
                self.assertGreater(learn_button.count(), 0, "learning entry action missing")
                learn_button.click()
                learn_view = page.locator("#v4.on")
                learn_view.wait_for(state="visible")
                metrics = learn_view.evaluate("""
                  (el) => ({
                    clientWidth: el.clientWidth,
                    scrollWidth: el.scrollWidth,
                    clientHeight: el.clientHeight,
                    scrollHeight: el.scrollHeight
                  })
                """)
                self.assertLessEqual(
                    metrics["scrollWidth"],
                    metrics["clientWidth"] + 1,
                    f"learning view overflows horizontally at {width}px: {metrics}",
                )
                max_scroll = max(0, metrics["scrollHeight"] - metrics["clientHeight"])
                positions = [("top", 0), ("middle", round(max_scroll / 2)), ("bottom", max_scroll)]
                seen_positions = set()
                for segment, y in positions:
                    if y in seen_positions:
                        continue
                    seen_positions.add(y)
                    learn_view.evaluate("(el, value) => { el.scrollTop = value; }", y)
                    page.screenshot(
                        path=str(output_dir / f"{width}x{height}-learning-{segment}.png"),
                        full_page=False,
                        animations="disabled",
                        caret="hide",
                    )
                    captured.append((width, "learning", segment))
                page.evaluate("backFromLearn()")
                page.locator("#v0.on").wait_for(state="visible")
            self.assertEqual(page_errors, [], "uncaught browser JavaScript errors")
            browser.close()
        self.assertGreaterEqual(len(captured), len(viewports) * 5)
        screenshot_files = list(output_dir.glob("*.png"))
        self.assertEqual(len(screenshot_files), len(captured))
        print(f"UI QA captures generated: {len(captured)} PNG files")
        self.assertTrue(
            all(any(width == target and route == name for width, route, _ in captured)
                for target, _ in viewports for name in ["today", "review", "library", "data", "learning"]),
            "each route/viewport pair must produce at least one screenshot",
        )

if __name__ == "__main__":
    unittest.main()