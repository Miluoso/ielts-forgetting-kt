"""71 延迟回忆抽查报告：从本地证据账本读出 probe 事件，给出回忆率、校准与覆盖率。

用法：
    python scripts/71_retention_report.py
    python scripts/71_retention_report.py --db data/evidence.sqlite3 --user default
    python scripts/71_retention_report.py --out results/retention_report.json

口径：
    * probe 事件由产品抽查产生，只记录 g=0/1 与时间戳，不改变 D/S/R；
    * 预测值来自抽查前该条目的 FSRS 状态：R_pred = R((probe_ts - last_review_ts) / 86400000, S)；
    * 样本少于 30 时仍输出点估计，区间宽属正常，不据此下结论。
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / ".pydeps", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from server.fsrs import R, step  # noqa: E402

DAY_MS = 86_400_000
GAP_BUCKETS = (("lt5", 0.0, 5.0), ("5to9", 5.0, 9.0), ("ge9", 9.0, float("inf")))
PRED_BUCKETS = (("lt50", 0.0, 0.50), ("50to70", 0.50, 0.70),
                ("70to85", 0.70, 0.85), ("ge85", 0.85, 1.0001))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _payload(raw: str) -> dict:
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except (ValueError, TypeError):
        return {}


def planned_slots(events: list[sqlite3.Row], probe_count: int) -> dict:
    """Approximate how many probe slots the product actually offered, day by day.

    A slot exists on a day when an item's most recent review is 1–30 days old
    (the widest candidate window probePlan uses) and it was not probed in the
    previous 14 days. Up to three slots per day.
    """
    reviews = [e for e in events if e["feeds_fsrs"] == 1]
    if not reviews:
        return {"planned_slots": 0, "offered_days": 0, "completion": None}
    rev_by_item: dict[int, list[int]] = defaultdict(list)
    for e in reviews:
        rev_by_item[int(e["item_id"])].append(int(e["ts"]))
    for ts_list in rev_by_item.values():
        ts_list.sort()
    probe_by_item: dict[int, list[int]] = defaultdict(list)
    for e in events:
        if e["event_type"] == "probe":
            probe_by_item[int(e["item_id"])].append(int(e["ts"]))
    for ts_list in probe_by_item.values():
        ts_list.sort()

    first_day = min(int(e["ts"]) for e in reviews) // DAY_MS
    last_ts = max(int(e["ts"]) for e in events)
    last_day = last_ts // DAY_MS
    planned = 0
    offered_days = 0
    for day in range(first_day, last_day + 1):
        start = day * DAY_MS
        eligible = 0
        for item, ts_list in rev_by_item.items():
            pos = bisect.bisect_left(ts_list, start)
            if pos == 0:
                continue
            last = ts_list[pos - 1]
            gap = (start - last) / DAY_MS
            if not (1.0 <= gap <= 30.0):
                continue
            plist = probe_by_item.get(item, [])
            ppos = bisect.bisect_left(plist, start)
            if ppos > 0 and start - plist[ppos - 1] < 14 * DAY_MS:
                continue
            eligible += 1
        if eligible:
            planned += min(3, eligible)
            offered_days += 1
    return {
        "planned_slots": planned,
        "offered_days": offered_days,
        "completion": (probe_count / planned) if planned else None,
    }


def _state_before(events: list[sqlite3.Row], index: int) -> tuple[float, float] | None:
    """Replay memory-feeding events before `index`; return (S, last_ts) or None."""
    feeding = [e for e in events[:index] if e["feeds_fsrs"] == 1]
    if not feeding:
        return None
    seed = None
    for e in feeding:
        payload = _payload(e["payload"])
        if "cat_seed" in payload:
            try:
                seed = float(payload["cat_seed"])
            except (TypeError, ValueError):
                seed = None
            if seed is not None:
                break
    state = None
    last_ts = None
    for e in feeding:
        t_days = 0.0 if last_ts is None else max(0.0, (e["ts"] - last_ts) / DAY_MS)
        state = step(state, int(e["grade"]) + 1, t_days, 0.0 if seed is None else seed)
        last_ts = e["ts"]
    return float(state["s"]), float(last_ts)


def analyse(events: list[sqlite3.Row]) -> dict:
    probes = []
    skipped = 0
    for idx, e in enumerate(events):
        if e["event_type"] != "probe":
            continue
        state = _state_before(events, idx)
        if state is None:
            skipped += 1
            continue
        stability, last_ts = state
        gap_days = max(0.0, (e["ts"] - last_ts) / DAY_MS)
        predicted = float(R(gap_days, stability))
        observed = 1 if int(e["grade"]) == 1 else 0
        payload = _payload(e["payload"])
        hits, total = payload.get("h"), payload.get("n")
        probes.append({
            "item_id": int(e["item_id"]),
            "ts": int(e["ts"]),
            "gap_days": gap_days,
            "predicted_r": predicted,
            "observed": observed,
            "hits": hits if isinstance(hits, int) else None,
            "total": total if isinstance(total, int) else None,
        })

    if not probes:
        return {"status": "no_probes", "probes_total": 0, "probes_usable": 0,
                "skipped_no_history": skipped}

    k = sum(p["observed"] for p in probes)
    n = len(probes)
    low, high = wilson(k, n)
    by_gap = []
    for name, lo, hi in GAP_BUCKETS:
        rows = [p for p in probes if lo <= p["gap_days"] < hi]
        if rows:
            hit = sum(p["observed"] for p in rows)
            l, h = wilson(hit, len(rows))
            by_gap.append({"bucket": name, "n": len(rows), "recall": hit / len(rows),
                           "ci95": [l, h]})
    by_pred = []
    for name, lo, hi in PRED_BUCKETS:
        rows = [p for p in probes if lo <= p["predicted_r"] < hi]
        if rows:
            by_pred.append({"bucket": name, "n": len(rows),
                            "mean_predicted": sum(p["predicted_r"] for p in rows) / len(rows),
                            "observed": sum(p["observed"] for p in rows) / len(rows)})
    brier = sum((p["predicted_r"] - p["observed"]) ** 2 for p in probes) / n
    days = sorted({datetime.fromtimestamp(p["ts"] / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
                   for p in probes})
    span = len(days)
    word_probes = [p for p in probes if p["hits"] is not None and p["total"]]
    word_hit_rate = (sum(p["hits"] for p in word_probes) / sum(p["total"] for p in word_probes)
                     if word_probes else None)
    completion = planned_slots(events, n)
    return {
        "status": "ok",
        "probes_total": n + skipped,
        "probes_usable": n,
        "skipped_no_history": skipped,
        "recall": k / n,
        "recall_ci95": [low, high],
        "word_hit_rate": word_hit_rate,
        "word_hit_probes": len(word_probes),
        "brier": brier,
        "by_gap_bucket": by_gap,
        "calibration": by_pred,
        "coverage": {
            "first_day": days[0],
            "last_day": days[-1],
            "active_days": span,
            "probes_per_active_day": n / span,
        },
        "completion": completion,
    }


def _load(db_path: Path, user_id: str) -> list[sqlite3.Row]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(
            "SELECT id, item_id, event_type, grade, feeds_fsrs, payload, ts "
            "FROM events WHERE user_id=? ORDER BY ts, id",
            (user_id,),
        ).fetchall()
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.environ.get("EVIDENCE_DB_PATH", ""),
                        help="SQLite 路径（默认 EVIDENCE_DB_PATH 或 server/evidence.sqlite3）")
    parser.add_argument("--user", default="default")
    parser.add_argument("--out", default=str(ROOT / "results" / "retention_report.json"))
    args = parser.parse_args()

    db_path = Path(args.db).expanduser() if args.db else ROOT / "server" / "evidence.sqlite3"
    if not db_path.is_file():
        print(f"[skip] 账本不存在：{db_path}")
        return 0
    report = analyse(_load(db_path, args.user))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report["status"] == "no_probes":
        print(f"抽查样本：0（尚无可用 probe；跳过 {report.get('skipped_no_history', 0)} 条无历史）")
    else:
        lo, hi = report["recall_ci95"]
        print(f"抽查样本：n={report['probes_usable']}  回忆率 {report['recall']:.3f} "
              f"[{lo:.3f}, {hi:.3f}]  Brier {report['brier']:.4f}")
        for row in report["by_gap_bucket"]:
            print(f"  间隔 {row['bucket']:<5} n={row['n']:<4} 回忆率 {row['recall']:.3f}")
        print(f"活跃天数 {report['coverage']['active_days']}，"
              f"日均 {report['coverage']['probes_per_active_day']:.1f} 条")
        if report["word_hit_rate"] is not None:
            print(f"词命中率 {report['word_hit_rate']:.3f}（{report['word_hit_probes']} 条带词数记录）")
        comp = report.get("completion") or {}
        if comp.get("completion") is not None:
            print(f"抽查完成率 {comp['completion']:.2f}"
                  f"（已完成 {report['probes_usable']} / 计划 {comp['planned_slots']}）")
    print(f"[saved] {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
