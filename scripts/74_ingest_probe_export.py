"""74 导入产品导出的抽查数据（exportProbe）到本机证据账本。

用法：
    python scripts/74_ingest_probe_export.py --file ~/Downloads/ielts-probe-20261224-0930.json
    python scripts/74_ingest_probe_export.py --file ... --db data/evidence.sqlite3

导出文件来自设置面板「导出抽查数据」：只含条目编号、时间戳、0/1 与命中词数，
不含英文句子正文；导入时按 (user_id, event_key) 幂等去重，可重复导入同一文件。
导入完成后即可运行 71/72/73 出报告。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / ".pydeps", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

UID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")


def load_export(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("app") != "ielts-forgetting-kt":
        raise ValueError("不是本产品导出的文件")
    if data.get("kind") != "probe_export" or data.get("version") != 1:
        raise ValueError("不是 probe_export v1 文件")
    return data


def build_events(export: dict, user_id: str) -> list[dict]:
    events: list[dict] = []
    trial = export.get("trial") or {}
    if trial.get("on") and int(trial.get("start") or 0) > 0:
        start = int(trial["start"])
        events.append({"item_id": 0, "event_type": "trial", "severity": "minor",
                       "source_agent": "frontend", "payload": {"state": "on"},
                       "ts": start, "event_key": f"{user_id}:trial:on:{start}"})

    for r in export.get("records") or []:
        if not isinstance(r, dict):
            continue
        i, t, g = r.get("i"), r.get("t"), r.get("g")
        if not isinstance(i, int) or i < 0 or not isinstance(t, int) or t <= 0:
            continue
        if not isinstance(g, int) or not 0 <= g <= 3:
            continue
        severity = "major" if g == 0 else ("minor" if g == 1 else "style")
        events.append({"item_id": i, "event_type": "grade", "severity": severity,
                       "source_agent": "frontend", "payload": {"g": g}, "ts": t,
                       "event_key": f"{user_id}:g:{i}:{t}"})

    for p in export.get("probes") or []:
        if not isinstance(p, dict):
            continue
        i, t, g = p.get("i"), p.get("t"), p.get("g")
        if not isinstance(i, int) or i < 0 or not isinstance(t, int) or t <= 0:
            continue
        if g not in (0, 1):
            continue
        payload: dict = {"g": int(g)}
        for src, dst in (("h", "h"), ("n", "n")):
            if isinstance(p.get(src), int) and 0 <= p[src] <= 200:
                payload[dst] = p[src]
        if isinstance(p.get("k"), str) and re.fullmatch(r"[0-9a-f]{8}", p["k"]):
            payload["k"] = p["k"]
        if p.get("a") in ("f", "s"):
            payload["a"] = p["a"]
        events.append({"item_id": i, "event_type": "probe", "severity": "minor",
                       "source_agent": "frontend", "payload": payload, "ts": t,
                       "event_key": f"{user_id}:probe:{i}:{t}"})
    return events


def ingest(events: list[dict], user_id: str) -> dict:
    from server.contracts import Event
    from server import evidence_bus

    def count() -> int:
        conn = evidence_bus._conn()
        try:
            return int(conn.execute(
                "SELECT COUNT(*) FROM events WHERE user_id=?", (user_id,)
            ).fetchone()[0])
        finally:
            conn.close()

    before = count()
    for raw in events:
        evidence_bus.emit(Event(**raw), user_id=user_id)
    created = count() - before
    return {"created": created, "duplicates": len(events) - created}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, help="exportProbe 导出的 JSON 文件")
    parser.add_argument("--db", default=os.environ.get("EVIDENCE_DB_PATH", ""))
    parser.add_argument("--user", default="")
    args = parser.parse_args()

    path = Path(args.file).expanduser()
    if not path.is_file():
        print(f"找不到文件：{path}")
        return 1
    export = load_export(path)
    user_id = args.user or str(export.get("uid") or "")
    if not UID_RE.fullmatch(user_id):
        print("导出文件里的 uid 不可用，请用 --user 指定账本分区。")
        return 1

    db_path = Path(args.db).expanduser() if args.db else ROOT / "server" / "evidence.sqlite3"
    os.environ["EVIDENCE_DB_PATH"] = str(db_path)

    from server import evidence_bus
    evidence_bus.DB_PATH = db_path
    evidence_bus.init_db()

    events = build_events(export, user_id)
    result = ingest(events, user_id)
    print(f"导入 {path.name}：记录 {sum(1 for e in events if e['event_type']=='grade')} 条，"
          f"抽查 {sum(1 for e in events if e['event_type']=='probe')} 条，"
          f"新增 {result['created']}，重复 {result['duplicates']}")
    print("接下来：")
    print(f"  python scripts/71_retention_report.py --user {user_id}")
    print(f"  python scripts/72_calibrate_fsrs.py --user {user_id}")
    print(f"  python scripts/73_trial_eval.py --user {user_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
