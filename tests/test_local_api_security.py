from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from server.app import app


class LocalAPICorsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_local_frontend_origin_is_allowed(self):
        response = self.client.get("/health", headers={"Origin": "http://localhost:8899"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers.get("access-control-allow-origin"),
            "http://localhost:8899",
        )

    def test_opaque_null_origin_is_not_allowed_by_default(self):
        response = self.client.get("/health", headers={"Origin": "null"})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.headers.get("access-control-allow-origin"))

    def test_untrusted_web_origin_is_not_allowed(self):
        response = self.client.get("/health", headers={"Origin": "https://evil.example"})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.headers.get("access-control-allow-origin"))


if __name__ == "__main__":
    unittest.main()
