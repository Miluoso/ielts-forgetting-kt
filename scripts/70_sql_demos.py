"""70 SQL 能力演示：用标准库 sqlite3 执行 analyses/sql_capability.sql，并与 Python 路径逐项对照。

用法：
    python scripts/70_sql_demos.py            # 生成 results/sql_vs_python.md
    python scripts/70_sql_demos.py --quiet    # 只输出结论行

产物：
    results/sql_vs_python.md     SQL 与 Python 结果对照表 + 索引计划

数据：脚本内生成的合成事件（5 个知识点 / 1 个学习者），写入临时库，运行后删除。
      不读取、不修改本地真实证据库。
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / ".pydeps", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SQL_FILE = ROOT / "analyses" / "sql_capability.sql"
OUT_FILE = ROOT / "results" / "sql_vs_python.md"

USER = "demo"
BASE_TS = 1735689600000  # 2025-01-01T00:00:00Z
GAPS_DAYS = [0.5, 1.0, 3.0, 7.0, 14.0]
GRADES = [2, 3, 1, 2, 3, 1, 2]
ITEMS = [1, 2, 3, 4, 5]


def load_queries(path: Path = SQL_FILE) -> dict[str, str]:
    """Parse `-- @query: name` blocks into {name: sql}."""
    text = path.read_text(encoding="utf-8")
    queries: dict[str, str] = {}
    name = None
    buf: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^--\s*@query:\s*(\S+)\s*$", line)
        if match:
            if name:
                queries[name] = "\n".join(buf).strip()
            name = match.group(1)
            buf = []
            continue
        if name is not None:
            buf.append(line)
    if name:
        queries[name] = "\n".join(buf).strip()
    return {k: v for k, v in queries.items() if v}


def seed(db_path: Path, bus=None) -> None:
    """Create synthetic events through the public contract, not raw INSERTs."""
    bus = bus or importlib.import_module("server.evidence_bus")
    Event = importlib.import_module("server.contracts").Event
    bus.DB_PATH = db_path
    bus.init_db()

    for idx, item_id in enumerate(ITEMS):
        reps = 3 + idx % 3
        ts = BASE_TS + idx * 3_600_000
        seed_value = round(-1.5 + 0.75 * idx, 2) if idx < 3 else None
        for rep in range(reps):
            if rep:
                ts += int(GAPS_DAYS[(idx + rep) % len(GAPS_DAYS)] * 86_400_000)
            payload = {"g": GRADES[(idx + rep) % len(GRADES)]}
            if seed_value is not None:
                payload["cat_seed"] = seed_value
            bus.emit(
                Event(item_id=item_id, event_type="grade", source_agent="frontend",
                      payload=payload, ts=ts),
                user_id=USER,
            )

    # 一条不进入 FSRS 的审计标记，用于验证 feeds_fsrs 过滤
    bus.emit(
        Event(item_id=1, event_type="review_pass", source_agent="grader",
              payload={"reason_code": "verify"}, ts=BASE_TS + 40 * 86_400_000),
        user_id=USER,
    )
    # 一条进入 FSRS 的 speak 事件，用于验证多事件类型的聚合
    bus.emit(
        Event(item_id=3, event_type="speak", source_agent="grader",
              payload={"category": "G", "score": 0.5}, ts=BASE_TS + 41 * 86_400_000),
        user_id=USER,
    )
    # 成本事件：两条写入 cost_ledger，跨两天
    for offset, tokens, usd in ((0, 1200, 0.0015), (0, 800, 0.0009), (1, 2000, 0.0024)):
        bus.emit(
            Event(item_id=0, event_type="cost", source_agent="grader",
                  payload={"tokens": tokens, "usd": usd},
                  ts=BASE_TS + offset * 86_400_000 + 4_000),
            user_id=USER,
        )


def _rows(bus, user: str, item_id: int | None = None) -> list[dict]:
    return list(reversed(bus.list_events(item_id=item_id, user_id=user, limit=1000)))


def run_queries(conn: sqlite3.Connection, queries: dict[str, str], item: int) -> dict[str, list[sqlite3.Row]]:
    params = {"uid": USER, "item": item}
    return {name: conn.execute(sql, params).fetchall() for name, sql in queries.items()}


def compare(conn: sqlite3.Connection, queries: dict[str, str], bus) -> tuple[list[tuple[str, str, str, bool]], list[str]]:
    """Return (comparison rows, explain plan lines)."""
    out: list[tuple[str, str, str, bool]] = []
    rows = _rows(bus, USER)
    feed = [r for r in rows if r["feeds_fsrs"]]

    # Q1 事件分布
    sql1 = sorted((r["event_type"], r["severity"], r["n"], r["memory_events"]) for r in conn.execute(
        queries["event_distribution"], {"uid": USER}))
    counts = Counter((r["event_type"], r["severity"]) for r in rows)
    feeds = Counter((r["event_type"], r["severity"]) for r in rows if r["feeds_fsrs"])
    py1 = sorted((t, s, n, feeds[(t, s)]) for (t, s), n in counts.items())
    ok1 = sql1 == py1
    out.append(("事件分布（事件类型 × 严重度）", f"{len(sql1)} 组", f"{len(py1)} 组", ok1))

    # Q2 成本看板
    py2 = bus.cost_summary(USER)
    r2 = conn.execute(queries["cost_summary"], {"uid": USER}).fetchone()
    ok2 = (r2["calls"], r2["tokens"], round(r2["usd"], 4)) == (py2["calls"], py2["tokens"], py2["usd"])
    out.append(("成本看板（calls / tokens / usd）", f"{r2['calls']} / {r2['tokens']} / {r2['usd']}",
                f"{py2['calls']} / {py2['tokens']} / {py2['usd']}", ok2))

    # Q3 间隔序列
    sql3 = [(r["item_id"], r["rep_no"], r["grade"], float(r["gap_days"])) for r in conn.execute(
        queries["rep_gap_days"], {"uid": USER})]
    py3 = []
    for item in sorted({r["item_id"] for r in feed}):
        prev = None
        for rep_no, r in enumerate([x for x in feed if x["item_id"] == item], start=1):
            if prev is not None:
                py3.append((item, rep_no, r["grade"], (r["ts"] - prev) / 86_400_000))
            prev = r["ts"]
    ok3 = sql3 == py3
    out.append(("复习间隔序列（LAG，间隔天数）", f"{len(sql3)} 行", f"{len(py3)} 行", ok3))

    # Q4 每组最新
    sql4 = [(r["item_id"], r["grade"], r["ts"]) for r in conn.execute(queries["latest_state"], {"uid": USER})]
    py4 = []
    for item in sorted({r["item_id"] for r in feed}):
        last = max((x for x in feed if x["item_id"] == item), key=lambda x: (x["ts"], x["id"]))
        py4.append((item, last["grade"], last["ts"]))
    ok4 = sql4 == py4
    out.append(("每个知识点最新状态（ROW_NUMBER top-1）", f"{len(sql4)} 行", f"{len(py4)} 行", ok4))

    # Q5 累计次数
    sql5 = [(r["item_id"], r["ts"], r["grade"], r["cum_reps"]) for r in conn.execute(
        queries["cumulative_reps"], {"uid": USER})]
    py5 = []
    for item in sorted({r["item_id"] for r in feed}):
        for i, r in enumerate([x for x in feed if x["item_id"] == item], start=1):
            py5.append((item, r["ts"], r["grade"], i))
    ok5 = sql5 == py5
    out.append(("累计复习次数（窗口帧）", f"{len(sql5)} 行", f"{len(py5)} 行", ok5))

    # Q6 JSON 提取
    sql6 = [(r["item_id"], r["event_type"], float(r["cat_seed"])) for r in conn.execute(
        queries["payload_cat_seed"], {"uid": USER})]
    py6 = [(r["item_id"], r["event_type"], float(r["payload"]["cat_seed"]))
           for r in sorted(rows, key=lambda x: (x["ts"], x["id"]), reverse=True)
           if "cat_seed" in r["payload"]][:20]
    ok6 = sql6 == py6
    out.append(("JSON 提取 cat_seed", f"{len(sql6)} 行", f"{len(py6)} 行", ok6))

    # Q7 按天成本
    sql7 = [(r["day"], r["calls"], round(r["daily_usd"], 4)) for r in conn.execute(
        queries["daily_cost"], {"uid": USER})]
    agg: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
    for r in conn.execute("SELECT ts, usd FROM cost_ledger WHERE user_id=?", (USER,)):
        day = datetime.fromtimestamp(r["ts"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        agg[day][0] += 1
        agg[day][1] += r["usd"]
    py7 = [(d, v[0], round(v[1], 4)) for d, v in sorted(agg.items())]
    ok7 = sql7 == py7
    out.append(("按天成本趋势（unixepoch）", f"{len(sql7)} 天", f"{len(py7)} 天", ok7))

    # Q8 grade 透视
    sql8 = [tuple(r) for r in conn.execute(queries["grade_pivot"], {"uid": USER})]
    py8 = []
    for item in sorted({r["item_id"] for r in feed}):
        c = Counter(r["grade"] for r in feed if r["item_id"] == item)
        py8.append((item, c.get(0, 0), c.get(1, 0), c.get(2, 0), c.get(3, 0)))
    ok8 = sql8 == py8
    out.append(("grade 分布透视（条件聚合）", f"{len(sql8)} 行", f"{len(py8)} 行", ok8))

    # Q9 SQL 间隔序列驱动 step() 与 replay() 一致
    fsrs = importlib.import_module("server.fsrs")
    match = 0
    total = 0
    gaps_by_item: dict[int, list[float]] = defaultdict(list)
    for item, rep_no, grade, gap in sql3:
        gaps_by_item[item].append(gap)
    for item in sorted({r["item_id"] for r in feed}):
        total += 1
        item_rows = [r for r in feed if r["item_id"] == item]
        seed_value = 0.0
        for r in item_rows:
            if "cat_seed" in r["payload"]:
                seed_value = float(r["payload"]["cat_seed"])
                break
        state = None
        gaps = [0.0] + gaps_by_item.get(item, [])
        for r, t_days in zip(item_rows, gaps):
            state = fsrs.step(state, r["grade"] + 1, t_days, seed_value)
        replay = bus.replay(item, USER)
        if (round(state["s"], 9), round(state["d"], 9), round(state["iv"], 9)) == (
                round(replay["s"], 9), round(replay["d"], 9), round(replay["iv"], 9)):
            match += 1
    ok9 = match == total and total > 0
    out.append(("SQL 间隔 → step() → 与 replay() 最终状态", f"{match}/{total} 一致", f"{total} 个知识点", ok9))

    # Q9 索引计划
    plan = [" ".join(str(x) for x in row) for row in conn.execute(
        "EXPLAIN QUERY PLAN " + queries["replay_rows"], {"uid": USER, "item": 1})]
    uses_index = any("ix_ev_user_item" in line for line in plan)
    out.append(("EXPLAIN QUERY PLAN 使用 ix_ev_user_item", "是" if uses_index else "否", "—", uses_index))
    return out, plan


def write_report(rows: list[tuple[str, str, str, bool]], plan: list[str], n_events: int, n_items: int) -> None:
    lines = [
        "# SQL 与 Python 路径对照",
        "",
        f"样本：合成事件 {n_events} 条 / {n_items} 个知识点 / 1 个学习者；临时库，运行后删除。",
        "生成：`python scripts/70_sql_demos.py`；查询：`analyses/sql_capability.sql`。",
        "",
        "| 对照项 | SQL | Python | 一致 |",
        "|---|---|---|---|",
    ]
    for name, sql_v, py_v, ok in rows:
        lines.append(f"| {name} | {sql_v} | {py_v} | {'是' if ok else '否'} |")
    lines += ["", "## EXPLAIN QUERY PLAN（replay_rows）", "", "```text", *plan, "```", ""]
    lines.append(
        f"结论：{sum(1 for r in rows if r[3])}/{len(rows)} 项一致；"
        "SQL 负责取数与序列聚合，FSRS 状态转移仍在 Python（`server/fsrs.py`）。"
    )
    OUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quiet", action="store_true", help="only print the summary line")
    args = parser.parse_args()

    queries = load_queries()
    if "rep_gap_days" not in queries:
        print(f"[fail] 未在 {SQL_FILE.name} 找到查询块", file=sys.stderr)
        return 2

    tmp = Path(tempfile.mkdtemp(prefix="sql-demos-"))
    try:
        db_path = tmp / "evidence.sqlite3"
        seed(db_path)
        bus = importlib.import_module("server.evidence_bus")
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            rows, plan = compare(conn, queries, bus)
            n_events = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            n_items = conn.execute("SELECT COUNT(DISTINCT item_id) FROM events WHERE feeds_fsrs=1").fetchone()[0]
        finally:
            conn.close()
        write_report(rows, plan, n_events, n_items)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    ok = sum(1 for r in rows if r[3])
    if not args.quiet:
        for name, sql_v, py_v, good in rows:
            print(f"{'[ok]' if good else '[FAIL]'} {name}: SQL={sql_v} / Python={py_v}")
        print(f"[saved] {OUT_FILE.relative_to(ROOT)}")
    print(f"SQL/Python 对照 {ok}/{len(rows)} 一致")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
