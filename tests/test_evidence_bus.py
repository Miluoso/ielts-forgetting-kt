from __future__ import annotations

import os
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from server import evidence_bus as eb
from server.agents.scheduler import Scheduler
from server.contracts import Event
from server.fsrs import s0, step


def make_event(event_type="grade", event_key=None, severity="major", payload=None):
    return Event(item_id=0, event_type=event_type, severity=severity, source_agent="test",
                 payload=payload or {}, ts=int(time.time() * 1000), event_key=event_key)


class EvidenceBusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.original_db_path = eb.DB_PATH
        eb.DB_PATH = Path(self.tmp.name) / "events.sqlite3"
        eb.init_db()

    def tearDown(self):
        eb.DB_PATH = self.original_db_path
        self.tmp.cleanup()

    def test_database_path_env_override(self):
        configured = Path(self.tmp.name) / "configured" / "events.sqlite3"
        with patch.dict(os.environ, {"EVIDENCE_DB_PATH": str(configured)}):
            self.assertEqual(eb.database_path_from_env(), configured)

    def test_online_backup_contains_committed_wal_data_and_passes_integrity(self):
        eb.emit(make_event(event_key="backup-event"), "u_one")
        destination = Path(self.tmp.name) / "backups" / "snapshot.sqlite3"
        result = eb.backup_database(destination)
        self.assertEqual(result["integrity"], "ok")
        self.assertEqual(result["events"], 1)
        connection = sqlite3.connect(destination)
        try:
            self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            rows = connection.execute(
                "SELECT user_id, event_key FROM events ORDER BY id"
            ).fetchall()
        finally:
            connection.close()
        self.assertEqual(rows, [("u_one", "backup-event")])

    def test_backup_refuses_to_overwrite_live_database(self):
        with self.assertRaisesRegex(ValueError, "must differ"):
            eb.backup_database(eb.DB_PATH)

    def test_backup_requires_existing_database(self):
        missing = Path(self.tmp.name) / "missing.sqlite3"
        eb.DB_PATH = missing
        with self.assertRaises(FileNotFoundError):
            eb.backup_database(Path(self.tmp.name) / "backup.sqlite3")

    def test_restore_requires_explicit_backend_stop_confirmation(self):
        source = Path(self.tmp.name) / "source.sqlite3"
        eb.backup_database(source)
        with self.assertRaisesRegex(ValueError, "stop the local backend"):
            eb.restore_database(
                source, Path(self.tmp.name) / "safety.sqlite3",
                backend_stopped=False,
            )

    def test_restore_restores_snapshot_and_creates_safety_backup(self):
        eb.emit(make_event(event_key="before-restore"), "u_one")
        source = Path(self.tmp.name) / "restore-source.sqlite3"
        eb.backup_database(source)
        eb.emit(make_event(event_key="after-backup"), "u_one")
        safety = Path(self.tmp.name) / "safety" / "before-restore.sqlite3"

        result = eb.restore_database(source, safety, backend_stopped=True)
        self.assertEqual(result["integrity"], "ok")
        self.assertEqual(result["restored_events"], 1)
        self.assertEqual(result["safety_backup_events"], 2)

        connection = sqlite3.connect(eb.DB_PATH)
        try:
            restored = connection.execute(
                "SELECT event_key FROM events ORDER BY id"
            ).fetchall()
        finally:
            connection.close()
        self.assertEqual(restored, [("before-restore",)])

        safety_connection = sqlite3.connect(safety)
        try:
            safety_rows = safety_connection.execute(
                "SELECT event_key FROM events ORDER BY id"
            ).fetchall()
        finally:
            safety_connection.close()
        self.assertEqual(safety_rows, [("before-restore",), ("after-backup",)])

    def test_restore_rejects_future_schema_before_touching_live_database(self):
        eb.emit(make_event(event_key="keep-live"), "u_one")
        future = Path(self.tmp.name) / "future.sqlite3"
        source = sqlite3.connect(eb.DB_PATH)
        target = sqlite3.connect(future)
        try:
            source.backup(target)
            target.execute("PRAGMA user_version = 99")
            target.commit()
        finally:
            target.close()
            source.close()
        with self.assertRaisesRegex(ValueError, "does not match supported"):
            eb.restore_database(
                future, Path(self.tmp.name) / "safety.sqlite3",
                backend_stopped=True,
            )
        connection = sqlite3.connect(eb.DB_PATH)
        try:
            rows = connection.execute("SELECT event_key FROM events").fetchall()
        finally:
            connection.close()
        self.assertEqual(rows, [("keep-live",)])

    def test_user_id_isolation(self):
        eb.emit(make_event(), "u_one")
        self.assertEqual(eb.replay(0, "u_one")["reps"], 1)
        self.assertEqual(eb.replay(0, "u_two")["reps"], 0)

    def test_event_key_is_idempotent_per_user(self):
        event = make_event(event_key="u_one:0:1730000000000")
        first = eb.emit(event, "u_one")
        second = eb.emit(event, "u_one")
        other_user = eb.emit(event, "u_two")
        self.assertEqual(first, second)
        self.assertNotEqual(first, other_user)
        self.assertEqual(eb.replay(0, "u_one")["reps"], 1)
        self.assertEqual(eb.replay(0, "u_two")["reps"], 1)

    def test_cost_and_review_markers_do_not_change_memory(self):
        eb.emit(make_event("cost", payload={"tokens": 12, "usd": 0.02}), "u_one")
        eb.emit(make_event("review_pass"), "u_one")
        self.assertEqual(eb.replay(0, "u_one")["reps"], 0)
        self.assertEqual(eb.cost_summary("u_one")["tokens"], 12)

    def test_scheduler_does_not_treat_cost_event_as_studied_item(self):
        eb.emit(make_event("cost", payload={"tokens": 1, "usd": 0.01}), "u_one")
        queue = Scheduler().build([0], "u_one")
        self.assertEqual(len(queue), 1)
        self.assertEqual(queue[0].item_id, 0)
        self.assertAlmostEqual(queue[0].risk, 0.44)

    def test_user_id_is_validated(self):
        with self.assertRaises(ValueError):
            eb.replay(0, "bad user id")


    def test_frontend_category_seed_is_preserved_in_replay(self):
        event = Event(
            item_id=0,
            event_type="grade",
            source_agent="frontend",
            payload={"g": 2, "cat_seed": -1.5},
            ts=int(time.time() * 1000),
            event_key="u_one:0:category-seed",
        )
        eb.emit(event, "u_one")
        state = eb.replay(0, "u_one")
        self.assertAlmostEqual(state["s"], s0(3, -1.5), places=12)


    def test_later_category_seed_can_rebuild_legacy_item_history(self):
        first_ts = 1_730_000_000_000
        legacy = Event(
            item_id=0, event_type="grade", severity="major",
            source_agent="test", payload={}, ts=first_ts,
        )
        current = Event(
            item_id=0, event_type="grade", source_agent="frontend",
            payload={"g": 2, "cat_seed": -1.5},
            ts=first_ts + 2 * 86_400_000,
            event_key="u_one:0:later-category-seed",
        )
        eb.emit(legacy, "u_one")
        eb.emit(current, "u_one")
        actual = eb.replay(0, "u_one")
        expected = step(None, 1, cat_seed=-1.5)
        expected = step(expected, 3, t=2.0, cat_seed=-1.5)
        self.assertAlmostEqual(actual["s"], expected["s"], places=12)
        self.assertAlmostEqual(actual["d"], expected["d"], places=12)

    def test_schema_version_is_recorded_after_initialization(self):
        connection = sqlite3.connect(eb.DB_PATH)
        try:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
        finally:
            connection.close()
        self.assertEqual(version, eb.SCHEMA_VERSION)

    def test_database_from_newer_schema_is_not_opened_as_older_code(self):
        connection = sqlite3.connect(eb.DB_PATH)
        connection.execute("PRAGMA user_version = 99")
        connection.commit()
        connection.close()
        with self.assertRaisesRegex(RuntimeError, "newer than supported"):
            eb.init_db()

    def test_additive_migration_preserves_legacy_rows(self):
        legacy_path = Path(self.tmp.name) / "legacy.sqlite3"
        connection = sqlite3.connect(legacy_path)
        connection.execute("""
            CREATE TABLE events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL DEFAULT 'default',
                item_id INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                source_agent TEXT NOT NULL,
                grade INTEGER NOT NULL,
                feeds_fsrs INTEGER NOT NULL,
                payload TEXT NOT NULL,
                ts INTEGER NOT NULL
            )
        """)
        connection.execute(
            "INSERT INTO events(user_id,item_id,event_type,severity,source_agent,grade,feeds_fsrs,payload,ts) "
            "VALUES ('u_one',0,'grade','major','test',0,1,'{}',1730000000000)"
        )
        connection.commit()
        connection.close()
        eb.DB_PATH = legacy_path
        eb.init_db()
        connection = sqlite3.connect(legacy_path)
        columns = {row[1] for row in connection.execute("PRAGMA table_info(events)")}
        count = connection.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        connection.close()
        self.assertIn("event_key", columns)
        self.assertEqual(count, 1)
        self.assertEqual(eb.replay(0, "u_one")["reps"], 1)


if __name__ == "__main__":
    unittest.main()
