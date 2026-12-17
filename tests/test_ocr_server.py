from __future__ import annotations

import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from tools import ocr_server


def png_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (24, 24), "white").save(output, format="PNG")
    return output.getvalue()


class OCRServerTests(unittest.TestCase):
    def setUp(self):
        ocr_server.app.config.update(TESTING=True)
        self.client = ocr_server.app.test_client()

    def test_decode_accepts_small_png(self):
        decoded = ocr_server.decode_upload(png_bytes())
        self.assertEqual(decoded.mode, "RGB")
        self.assertEqual(decoded.size, (24, 24))

    def test_decode_rejects_oversized_input(self):
        with self.assertRaises(OverflowError):
            ocr_server.decode_upload(b"x" * (ocr_server.MAX_IMAGE_BYTES + 1))

    def test_decode_rejects_unsupported_format(self):
        output = io.BytesIO()
        Image.new("RGB", (2, 2), "white").save(output, format="GIF")
        with self.assertRaises(ValueError):
            ocr_server.decode_upload(output.getvalue())

    def test_route_rejects_unsupported_mime(self):
        response = self.client.post(
            "/ocr", data={"file": (io.BytesIO(b"GIF89a"), "x.gif", "image/gif")}
        )
        self.assertEqual(response.status_code, 415)

    def test_route_runs_ocr_and_returns_text(self):
        fake_engine = lambda _pixels: SimpleNamespace(txts=["recognized text"])
        with patch.object(ocr_server, "engine", return_value=fake_engine):
            response = self.client.post(
                "/ocr",
                data={"file": (io.BytesIO(png_bytes()), "x.png", "image/png")},
                headers={"Origin": "http://localhost:8899"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertIn("recognized text", response.get_data(as_text=True))
        self.assertEqual(
            response.headers.get("Access-Control-Allow-Origin"), "http://localhost:8899"
        )

    def test_opaque_null_origin_gets_no_cors_permission(self):
        response = self.client.get("/health", headers={"Origin": "null"})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.headers.get("Access-Control-Allow-Origin"))

    def test_untrusted_origin_gets_no_cors_permission(self):
        response = self.client.get("/health", headers={"Origin": "https://evil.example"})
        self.assertIsNone(response.headers.get("Access-Control-Allow-Origin"))


if __name__ == "__main__":
    unittest.main()
