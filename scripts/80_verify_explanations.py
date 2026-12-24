"""80 证据解释验真：对账本生成的全部「为什么是它」结论逐条验真。

用法：
    python scripts/80_verify_explanations.py
    python scripts/80_verify_explanations.py --db server/evidence.sqlite3 --out results/explanation_audit.json

核验三项：
    1) 引用的 event id 存在，且属于该 item；
    2) 被引用事件确实支持该结论（数值一致）；
    3) 结论中的数字/命中率与事件一致（按 kind 逐项比对）。
同时执行阴性对照：把一条合法结论的数值改错，验真必须判为不通过。
"""

from __future__ import annotations

import argparse
import copy
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / ".pydeps", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from server import evidence_bus as eb  # noqa: E402
from server import explain  # noqa: E402


def _read_events(db: Path, user_id: str) -> list[dict]:
    connection = sqlite3.connect(str(db), timeout=10.0)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            "SELECT * FROM events WHERE user_id=? ORDER BY item_id, ts, id", (user_id,)
        ).fetchall()
    finally:
        connection.close()
    out = []
    for row in rows:
        item = dict(row)
        item["payload"] = json.loads(item.get("payload") or "{}")
        out.append(item)
    return out


def _users(db: Path) -> list[str]:
    connection = sqlite3.connect(str(db), timeout=10.0)
    try:
        rows = connection.execute("SELECT DISTINCT user_id FROM events ORDER BY user_id").fetchall()
    finally:
        connection.close()
    return [r[0] for r in rows]


def audit(db: Path) -> dict:
    if not db.exists():
        return {"status": "insufficient_data", "reason": "db_missing", "n_claims": 0}
    users = _users(db)
    total_claims = total_citations = valid_citations = unsupported = 0
    checked_items = 0
    negative = {"tested": 0, "detected": 0}
    per_kind: dict[str, dict] = {}
    for user_id in users:
        events = _read_events(db, user_id)
        by_item: dict[int, list[dict]] = {}
        for event in events:
            by_item.setdefault(int(event["item_id"]), []).append(event)
        ledger = explain.build_ledger_by_id(events)
        for item_id, item_events in by_item.items():
            checked_items += 1
            claims = explain.build_claims(item_events)
            for claim in claims:
                total_claims += 1
                total_citations += len(claim.get("cited_event_ids") or [])
                for raw_id in claim.get("cited_event_ids") or []:
                    event = ledger.get(int(raw_id))
                    if event is not None and int(event.get("item_id", -1)) == item_id:
                        valid_citations += 1
                result = explain.verify_claim(claim, ledger, item_id)
                if not result["ok"]:
                    unsupported += 1
                slot = per_kind.setdefault(claim["kind"], {"claims": 0, "unsupported": 0})
                slot["claims"] += 1
                if not result["ok"]:
                    slot["unsupported"] += 1
                if negative["tested"] == 0:
                    bad = copy.deepcopy(claim)
                    val = bad.get("value") or {}
                    if bad["kind"] == "last_grade":
                        val["g"] = (int(val.get("g", 0)) + 1) % 4
                    elif bad["kind"] == "recent_avg":
                        val["avg"] = float(val.get("avg", 0)) + 1.0
                    else:
                        val["rate"] = round(min(1.0, float(val.get("rate", 0)) + 0.5), 3)
                    bad["value"] = val
                    negative["tested"] = 1
                    negative["detected"] = 0 if explain.verify_claim(bad, ledger, item_id)["ok"] else 1
    if total_claims == 0:
        return {"status": "insufficient_data", "reason": "no_claims", "users": len(users),
                "n_claims": 0, "negative_control": negative}
    valid_rate = round(valid_citations / total_citations, 4) if total_citations else None
    unsup_rate = round(unsupported / total_claims, 4)
    return {
        "status": "ok",
        "users": len(users),
        "n_items": checked_items,
        "n_claims": total_claims,
        "n_citations": total_citations,
        "citations_valid": valid_citations,
        "citation_valid_rate": valid_rate,
        "citation_valid_ci95": explain.wilson(valid_citations, total_citations) if total_citations else None,
        "unsupported_claims": unsupported,
        "unsupported_claim_rate": unsup_rate,
        "unsupported_claim_ci95": explain.wilson(unsupported, total_claims),
        "by_kind": per_kind,
        "negative_control": negative,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="80 证据解释验真")
    parser.add_argument("--db", default=str(ROOT / "server" / "evidence.sqlite3"))
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    report = audit(Path(args.db))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {out}")
    if report.get("status") == "ok":
        if report.get("unsupported_claims"):
            return 1
        if report.get("negative_control", {}).get("tested") and not report["negative_control"].get("detected"):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
