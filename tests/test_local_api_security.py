from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from server import evidence_bus as eb
from server.app import app


class LocalAPICorsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_db_path = eb.DB_PATH
        eb.DB_PATH = Path(self.temp_dir.name) / "api-events.sqlite3"
        eb.init_db()

    def tearDown(self):
        eb.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def test_http_routes_keep_user_partitions_separate(self):
        event = {
            "item_id": 17,
            "event_type": "grade",
            "severity": "major",
            "source_agent": "api-test",
            "payload": {},
            "ts": int(time.time() * 1000),
            "event_key": "same-logical-event",
        }
        alice_first = self.client.post(
            "/api/emit?user_id=alice", json=event
        )
        alice_retry = self.client.post(
            "/api/emit?user_id=alice", json=event
        )
        bob_write = self.client.post(
            "/api/emit?user_id=bob", json=event
        )
        self.assertEqual(alice_first.status_code, 200)
        self.assertEqual(alice_retry.status_code, 200)
        self.assertEqual(bob_write.status_code, 200)
        self.assertEqual(alice_first.json()["id"], alice_retry.json()["id"])
        self.assertNotEqual(alice_first.json()["id"], bob_write.json()["id"])

        alice_ledger = self.client.get("/api/ledger?user_id=alice").json()["events"]
        bob_ledger = self.client.get("/api/ledger?user_id=bob").json()["events"]
        self.assertEqual(len(alice_ledger), 1)
        self.assertEqual(len(bob_ledger), 1)
        self.assertEqual(alice_ledger[0]["user_id"], "alice")
        self.assertEqual(bob_ledger[0]["user_id"], "bob")

        alice_state = self.client.get("/api/mastery/17?user_id=alice").json()
        bob_state = self.client.get("/api/mastery/17?user_id=bob").json()
        self.assertEqual(alice_state["reps"], 1)
        self.assertEqual(bob_state["reps"], 1)

    def test_compose_publishes_api_only_on_loopback(self):
        compose = (Path(__file__).resolve().parents[1] / "compose.yaml").read_text(
            encoding="utf-8"
        )
        self.assertIn('"127.0.0.1:8765:8765"', compose)
        self.assertNotIn('"8765:8765"', compose)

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

    def test_emit_endpoint_rejects_raw_answer_payload(self):
        response = self.client.post(
            "/api/emit?user_id=alice",
            json={
                "item_id": 17,
                "event_type": "grade",
                "severity": "major",
                "source_agent": "frontend",
                "payload": {
                    "g": 0,
                    "t": int(time.time() * 1000),
                    "answer": "this raw answer must not enter the evidence ledger",
                },
                "ts": int(time.time() * 1000),
                "event_key": "raw-answer-rejected",
            },
        )
        self.assertEqual(response.status_code, 422)
        ledger = self.client.get("/api/ledger?user_id=alice").json()["events"]
        self.assertEqual(ledger, [])


if __name__ == "__main__":
    unittest.main()
