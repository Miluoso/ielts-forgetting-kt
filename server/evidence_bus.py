"""SQLite evidence ledger with atomic writes and idempotent event ingestion."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import tempfile
from contextlib import contextmanager
import os
from pathlib import Path
from typing import Iterator

from .contracts import Event
from .fsrs import R, step

def database_path_from_env() -> Path:
    """Return the configured local SQLite path, defaulting beside this module."""
    configured = os.environ.get("EVIDENCE_DB_PATH", "").strip()
    return Path(configured).expanduser() if configured else Path(__file__).resolve().parent / "evidence.sqlite3"


DB_PATH = database_path_from_env()
SCHEMA_VERSION = 1
_lock = threading.Lock()
_USER_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def _validate_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or not _USER_ID_RE.fullmatch(user_id):
        raise ValueError("invalid user_id")
    return user_id


def _conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(DB_PATH), timeout=10.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout=10000")
    return connection


@contextmanager
def _transaction() -> Iterator[sqlite3.Connection]:
    connection = _conn()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def init_db() -> None:
    with _lock:
        connection = _conn()
        try:
            current_version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if current_version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"evidence database schema {current_version} is newer than supported {SCHEMA_VERSION}"
                )
            connection.execute("PRAGMA journal_mode=WAL")
            with connection:
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT NOT NULL DEFAULT 'default',
                        item_id INTEGER NOT NULL,
                        event_type TEXT NOT NULL,
                        severity TEXT NOT NULL,
                        source_agent TEXT NOT NULL,
                        grade INTEGER NOT NULL,
                        feeds_fsrs INTEGER NOT NULL,
                        payload TEXT NOT NULL,
                        ts INTEGER NOT NULL,
                        event_key TEXT
                    )
                """)
                columns = {
                    row["name"] for row in connection.execute("PRAGMA table_info(events)")
                }
                if "event_key" not in columns:
                    connection.execute("ALTER TABLE events ADD COLUMN event_key TEXT")
                # Correct legacy review markers written by the previous version:
                # they were mistakenly treated as successful FSRS reviews.
                connection.execute(
                    "UPDATE events SET feeds_fsrs=0 WHERE event_type='review_pass'"
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS ix_ev_user_item "
                    "ON events(user_id, item_id, ts, id)"
                )
                connection.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_ev_user_event_key "
                    "ON events(user_id, event_key) WHERE event_key IS NOT NULL"
                )
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS session_state (
                        user_id TEXT PRIMARY KEY,
                        compacted TEXT NOT NULL DEFAULT '[]',
                        token_count INTEGER NOT NULL DEFAULT 0,
                        updated_ts INTEGER NOT NULL
                    )
                """)
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS cost_ledger (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT NOT NULL DEFAULT 'default',
                        agent TEXT NOT NULL,
                        tokens INTEGER NOT NULL DEFAULT 0,
                        usd REAL NOT NULL DEFAULT 0.0,
                        ts INTEGER NOT NULL
                    )
                """)
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        finally:
            connection.close()


def backup_database(destination: str | Path) -> dict:
    """Create an atomic, integrity-checked SQLite snapshot, including committed WAL data."""
    source_path = Path(DB_PATH).expanduser().resolve()
    destination_path = Path(destination).expanduser().resolve()
    if source_path == destination_path:
        raise ValueError("backup destination must differ from the live database")
    if not source_path.is_file():
        raise FileNotFoundError(f"evidence database does not exist: {source_path}")
    destination_path.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination_path.name}.", suffix=".tmp",
        dir=str(destination_path.parent),
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        with _lock:
            source = sqlite3.connect(str(source_path), timeout=10.0)
            target = sqlite3.connect(str(temporary_path), timeout=10.0)
            try:
                source.backup(target)
                result = target.execute("PRAGMA integrity_check").fetchone()
                if not result or result[0] != "ok":
                    raise sqlite3.DatabaseError("SQLite backup integrity check failed")
                table_count = target.execute(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type='table'"
                ).fetchone()[0]
                event_count = target.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            finally:
                target.close()
                source.close()
        os.replace(temporary_path, destination_path)
        return {
            "path": str(destination_path),
            "integrity": "ok",
            "tables": int(table_count),
            "events": int(event_count),
        }
    finally:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass


def restore_database(
    source: str | Path,
    safety_backup_destination: str | Path,
    *,
    backend_stopped: bool = False,
) -> dict:
    """Restore a verified same-schema snapshot after the local backend is stopped."""
    if backend_stopped is not True:
        raise ValueError("stop the local backend and explicitly confirm before restoring")
    live_path = Path(DB_PATH).expanduser().resolve()
    source_path = Path(source).expanduser().resolve()
    safety_path = Path(safety_backup_destination).expanduser().resolve()
    if source_path == live_path or safety_path == live_path or safety_path == source_path:
        raise ValueError("live database, restore source, and safety backup must be distinct")
    if not source_path.is_file():
        raise FileNotFoundError(f"restore source does not exist: {source_path}")
    if not live_path.is_file():
        raise FileNotFoundError(f"live evidence database does not exist: {live_path}")

    # Reject corrupt or incompatible snapshots before creating or changing anything.
    check = sqlite3.connect(str(source_path), timeout=10.0)
    try:
        integrity = check.execute("PRAGMA integrity_check").fetchone()
        schema_version = int(check.execute("PRAGMA user_version").fetchone()[0])
        has_events = check.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'"
        ).fetchone()
        restored_events = int(check.execute("SELECT COUNT(*) FROM events").fetchone()[0]) if has_events else 0
    finally:
        check.close()
    if not integrity or integrity[0] != "ok":
        raise sqlite3.DatabaseError("restore source failed SQLite integrity_check")
    if schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"restore source schema {schema_version} does not match supported {SCHEMA_VERSION}"
        )
    if not has_events:
        raise sqlite3.DatabaseError("restore source is missing the events table")

    safety_result = backup_database(safety_path)
    live_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{live_path.name}.restore.", suffix=".tmp",
        dir=str(live_path.parent),
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        with _lock:
            source_connection = sqlite3.connect(str(source_path), timeout=10.0)
            target_connection = sqlite3.connect(str(temporary_path), timeout=10.0)
            try:
                source_connection.backup(target_connection)
                copied_integrity = target_connection.execute(
                    "PRAGMA integrity_check"
                ).fetchone()
                copied_version = int(
                    target_connection.execute("PRAGMA user_version").fetchone()[0]
                )
                if not copied_integrity or copied_integrity[0] != "ok":
                    raise sqlite3.DatabaseError("restored snapshot failed integrity_check")
                if copied_version != SCHEMA_VERSION:
                    raise ValueError("restore snapshot schema changed during copy")
            finally:
                target_connection.close()
                source_connection.close()

            live_connection = sqlite3.connect(str(live_path), timeout=10.0)
            try:
                checkpoint = live_connection.execute(
                    "PRAGMA wal_checkpoint(TRUNCATE)"
                ).fetchone()
                if checkpoint and int(checkpoint[0]) != 0:
                    raise sqlite3.DatabaseError(
                        "live database has an active WAL reader/writer; stop all users before restore"
                    )
            finally:
                live_connection.close()

            Path(str(live_path) + "-wal").unlink(missing_ok=True)
            Path(str(live_path) + "-shm").unlink(missing_ok=True)
            os.replace(temporary_path, live_path)

        return {
            "path": str(live_path),
            "integrity": "ok",
            "schema_version": SCHEMA_VERSION,
            "restored_events": restored_events,
            "safety_backup": safety_result["path"],
            "safety_backup_events": safety_result["events"],
        }
    finally:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass


def emit(event: Event, user_id: str = "default") -> int:
    """Append one event; repeated event_key submissions return the original ID."""
    user_id = _validate_user_id(user_id)
    with _lock, _transaction() as connection:
        if event.event_key:
            existing = connection.execute(
                "SELECT id FROM events WHERE user_id=? AND event_key=?",
                (user_id, event.event_key),
            ).fetchone()
            if existing:
                return int(existing["id"])

        try:
            cursor = connection.execute(
                """INSERT INTO events
                   (user_id,item_id,event_type,severity,source_agent,grade,feeds_fsrs,payload,ts,event_key)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    user_id, event.item_id, event.event_type, event.severity,
                    event.source_agent, event.grade, int(event.feeds_fsrs),
                    json.dumps(event.payload, ensure_ascii=False, allow_nan=False),
                    event.ts, event.event_key,
                ),
            )
        except sqlite3.IntegrityError:
            if event.event_key:
                existing = connection.execute(
                    "SELECT id FROM events WHERE user_id=? AND event_key=?",
                    (user_id, event.event_key),
                ).fetchone()
                if existing:
                    return int(existing["id"])
            raise

        event_id = int(cursor.lastrowid)
        if event.event_type == "cost":
            connection.execute(
                "INSERT INTO cost_ledger(user_id,agent,tokens,usd,ts) VALUES (?,?,?,?,?)",
                (
                    user_id,
                    event.source_agent,
                    int(event.payload.get("tokens", 0)),
                    float(event.payload.get("usd", 0.0)),
                    event.ts,
                ),
            )
        return event_id


def replay(item_id: int, user_id: str = "default", cat_seed: float = 0.0) -> dict:
    """Rebuild D/S/R from memory-feeding events only."""
    user_id = _validate_user_id(user_id)
    with _lock, _transaction() as connection:
        rows = connection.execute(
            """SELECT grade, feeds_fsrs, ts, payload FROM events
               WHERE user_id=? AND item_id=? AND feeds_fsrs=1 ORDER BY ts, id""",
            (user_id, item_id),
        ).fetchall()

    # Category is an item-level prior. A newer event can supply it for replay
    # of older rows that predate the cat_seed payload field.
    effective_seed = float(cat_seed)
    for row in rows:
        payload = json.loads(row["payload"] or "{}")
        if "cat_seed" not in payload:
            continue
        candidate = payload["cat_seed"]
        if (isinstance(candidate, bool) or not isinstance(candidate, (int, float))
                or not math.isfinite(float(candidate)) or not -5 <= candidate <= 5):
            raise ValueError("stored cat_seed must be finite and between -5 and 5")
        effective_seed = float(candidate)
        break

    state = None
    last_ts = None
    for row in rows:
        t_days = 0.0 if last_ts is None else max(0.0, (row["ts"] - last_ts) / 86_400_000)
        state = step(state, row["grade"] + 1, t_days, effective_seed)
        last_ts = row["ts"]
    if state is None:
        return {"s": None, "d": None, "iv": None, "r": None, "r_now": None, "reps": 0}
    t_now = max(0.0, (_now() - last_ts) / 86_400_000)
    return {**state, "r_now": R(t_now, state["s"]), "reps": len(rows)}


def list_events(item_id: int | None = None, user_id: str = "default", limit: int = 100) -> list[dict]:
    user_id = _validate_user_id(user_id)
    safe_limit = max(1, min(1000, int(limit)))
    with _lock, _transaction() as connection:
        if item_id is None:
            rows = connection.execute(
                "SELECT * FROM events WHERE user_id=? ORDER BY ts DESC, id DESC LIMIT ?",
                (user_id, safe_limit),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT * FROM events WHERE user_id=? AND item_id=? "
                "ORDER BY ts DESC, id DESC LIMIT ?",
                (user_id, item_id, safe_limit),
            ).fetchall()
    return [
        {**dict(row), "payload": json.loads(row["payload"]),
         "feeds_fsrs": bool(row["feeds_fsrs"])}
        for row in rows
    ]


def cost_summary(user_id: str = "default") -> dict:
    user_id = _validate_user_id(user_id)
    with _lock, _transaction() as connection:
        row = connection.execute(
            "SELECT COALESCE(SUM(tokens),0) t, COALESCE(SUM(usd),0) u, COUNT(*) n "
            "FROM cost_ledger WHERE user_id=?",
            (user_id,),
        ).fetchone()
    return {"tokens": row["t"], "usd": round(row["u"], 4), "calls": row["n"]}


def compact_session(user_id: str, compacted: list, token_count: int) -> None:
    user_id = _validate_user_id(user_id)
    if token_count < 0:
        raise ValueError("token_count must be non-negative")
    with _lock, _transaction() as connection:
        connection.execute(
            """INSERT INTO session_state(user_id,compacted,token_count,updated_ts)
               VALUES (?,?,?,?)
               ON CONFLICT(user_id) DO UPDATE SET
                 compacted=excluded.compacted, token_count=excluded.token_count,
                 updated_ts=excluded.updated_ts""",
            (user_id, json.dumps(compacted, ensure_ascii=False), token_count, _now()),
        )


def get_session(user_id: str = "default") -> dict:
    user_id = _validate_user_id(user_id)
    with _lock, _transaction() as connection:
        row = connection.execute(
            "SELECT * FROM session_state WHERE user_id=?", (user_id,)
        ).fetchone()
    if not row:
        return {"compacted": [], "token_count": 0}
    return {"compacted": json.loads(row["compacted"]), "token_count": row["token_count"]}


def _now() -> int:
    from datetime import datetime, timezone
    return int(datetime.now(timezone.utc).timestamp() * 1000)


init_db()
