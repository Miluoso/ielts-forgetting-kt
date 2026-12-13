"""证据总线 + SQLite 事件库（E-19 事件溯源、E-21 持久化）。

初心归位的核心：所有 Agent 的判错都归一化成 Event 写进这里，
掌握度可由事件重放重建。成本事件只记看板，不喂 FSRS。
设了 userId 维度（E-40 RAG 按用户过滤），单用户时是默认值。
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from .contracts import Event
from .fsrs import R, step

DB_PATH = Path(__file__).resolve().parent / "evidence.sqlite3"
_lock = threading.Lock()


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(str(DB_PATH))
    c.row_factory = sqlite3.Row
    return c


def init_db() -> None:
    with _lock, _conn() as c:
        c.execute("""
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
                ts INTEGER NOT NULL
            )
        """)
        c.execute("CREATE INDEX IF NOT EXISTS ix_ev_user_item ON events(user_id, item_id, ts)")
        # 会话压缩（E-20）：按 token 阈值的当前会话状态；与长期记忆老化分开
        c.execute("""
            CREATE TABLE IF NOT EXISTS session_state (
                user_id TEXT PRIMARY KEY,
                compacted TEXT NOT NULL DEFAULT '[]',
                token_count INTEGER NOT NULL DEFAULT 0,
                updated_ts INTEGER NOT NULL
            )
        """)
        # 成本账本（E-59）：Token/调用量，只进看板
        c.execute("""
            CREATE TABLE IF NOT EXISTS cost_ledger (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL DEFAULT 'default',
                agent TEXT NOT NULL,
                tokens INTEGER NOT NULL DEFAULT 0,
                usd REAL NOT NULL DEFAULT 0.0,
                ts INTEGER NOT NULL
            )
        """)


def emit(event: Event, user_id: str = "default") -> int:
    """任何 Agent 的判错统一入口。返回事件 id。"""
    with _lock, _conn() as c:
        cur = c.execute(
            """INSERT INTO events
               (user_id,item_id,event_type,severity,source_agent,grade,feeds_fsrs,payload,ts)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (user_id, event.item_id, event.event_type, event.severity,
             event.source_agent, event.grade, int(event.feeds_fsrs),
             json.dumps(event.payload, ensure_ascii=False), event.ts),
        )
        eid = int(cur.lastrowid)
        if event.event_type == "cost":
            c.execute(
                "INSERT INTO cost_ledger(user_id,agent,tokens,usd,ts) VALUES (?,?,?,?,?)",
                (user_id, event.source_agent,
                 event.payload.get("tokens", 0), event.payload.get("usd", 0.0), event.ts),
            )
    return eid


def replay(item_id: int, user_id: str = "default", cat_seed: float = 0.0) -> dict:
    """由事件重放重建掌握度（可审计）。返回当前 D/S/R 与事件数。"""
    with _lock, _conn() as c:
        rows = c.execute(
            """SELECT grade, feeds_fsrs, ts FROM events
               WHERE user_id=? AND item_id=? AND feeds_fsrs=1 ORDER BY ts, id""",
            (user_id, item_id),
        ).fetchall()
    state = None
    last_ts = None
    for r in rows:
        # grade 0..3 → FSRS 1..4；用相邻事件时间差作 t（天）
        t_days = 0.0 if last_ts is None else max(0.0, (r["ts"] - last_ts) / 86_400_000)
        state = step(state, r["grade"] + 1, t_days, cat_seed)
        last_ts = r["ts"]
    if state is None:
        return {"s": None, "d": None, "iv": None, "r": None, "reps": 0}
    t_now = 0.0 if last_ts is None else max(0.0, (_now() - last_ts) / 86_400_000)
    return {**state, "r_now": R(t_now, state["s"]), "reps": len(rows)}


def list_events(item_id: int | None = None, user_id: str = "default", limit: int = 100) -> list[dict]:
    with _lock, _conn() as c:
        if item_id is None:
            rows = c.execute(
                "SELECT * FROM events WHERE user_id=? ORDER BY ts DESC, id DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        else:
            rows = c.execute(
                "SELECT * FROM events WHERE user_id=? AND item_id=? ORDER BY ts DESC, id DESC LIMIT ?",
                (user_id, item_id, limit),
            ).fetchall()
    return [
        {**dict(r), "payload": json.loads(r["payload"]),
         "feeds_fsrs": bool(r["feeds_fsrs"])}
        for r in rows
    ]


def cost_summary(user_id: str = "default") -> dict:
    with _lock, _conn() as c:
        r = c.execute(
            "SELECT COALESCE(SUM(tokens),0) t, COALESCE(SUM(usd),0) u, COUNT(*) n "
            "FROM cost_ledger WHERE user_id=?", (user_id,)
        ).fetchone()
    return {"tokens": r["t"], "usd": round(r["u"], 4), "calls": r["n"]}


def compact_session(user_id: str, compacted: list, token_count: int) -> None:
    """会话压缩：只影响当前会话上下文，不碰长期记忆老化。"""
    with _lock, _conn() as c:
        c.execute(
            """INSERT INTO session_state(user_id,compacted,token_count,updated_ts)
               VALUES (?,?,?,?)
               ON CONFLICT(user_id) DO UPDATE SET
                 compacted=excluded.compacted, token_count=excluded.token_count,
                 updated_ts=excluded.updated_ts""",
            (user_id, json.dumps(compacted, ensure_ascii=False), token_count, _now()),
        )


def get_session(user_id: str = "default") -> dict:
    with _lock, _conn() as c:
        r = c.execute("SELECT * FROM session_state WHERE user_id=?", (user_id,)).fetchone()
    if not r:
        return {"compacted": [], "token_count": 0}
    return {"compacted": json.loads(r["compacted"]), "token_count": r["token_count"]}


def _now() -> int:
    from datetime import datetime, timezone
    return int(datetime.now(timezone.utc).timestamp() * 1000)


init_db()
