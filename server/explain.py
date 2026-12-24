"""规则型证据解释（Evidence-Grounded Explanation）。

每条结论必须引用证据账本中的 event id，且可以被程序独立验真：
1. 引用的 id 存在于账本且属于该 item；
2. 被引用事件确实支持该结论（数值一致）；
3. 未来若接入 LLM，LLM 只允许复述这些 claim 并原样携带 cited_event_ids，验真逻辑不变。
"""

from __future__ import annotations

import math
from typing import Any

from . import evidence_bus as eb

GRADE_LABEL = {0: "没写出来", 1: "写错较多", 2: "基本正确", 3: "正确"}


def _grade_of(event: dict) -> int:
    raw = event.get("grade")
    if raw is None:
        raw = (event.get("payload") or {}).get("g", 0)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def _sorted_asc(events: list[dict]) -> list[dict]:
    return sorted(events, key=lambda e: (e.get("ts") or 0, e.get("id") or 0))


def build_claims(events: list[dict], now_ms: int | None = None) -> list[dict[str, Any]]:
    """Build claims for ONE item from its events (already filtered by user + item)."""
    ev = _sorted_asc([e for e in events if e.get("event_type") in ("grade", "probe")])
    grades = [e for e in ev if e["event_type"] == "grade"]
    probes = [e for e in ev if e["event_type"] == "probe"]
    claims: list[dict[str, Any]] = []

    if grades:
        last = grades[-1]
        g = _grade_of(last)
        days = 0.0
        if now_ms is not None and isinstance(last.get("ts"), (int, float)):
            days = max(0.0, round((now_ms - float(last["ts"])) / 86_400_000, 1))
        claims.append({
            "kind": "last_grade",
            "text": f"最近一次复习：g={g}（{GRADE_LABEL.get(g, '')}），约 {days} 天前",
            "cited_event_ids": [int(last["id"])],
            "value": {"g": g, "days": days},
        })

    if len(grades) >= 2:
        recent = grades[-3:]
        gs = [_grade_of(e) for e in recent]
        avg = round(sum(gs) / len(gs), 2)
        claims.append({
            "kind": "recent_avg",
            "text": f"最近 {len(recent)} 次平均 g={avg}",
            "cited_event_ids": [int(e["id"]) for e in recent],
            "value": {"avg": avg, "n": len(gs)},
        })

    if probes:
        recent = probes[-20:]
        hit = sum(int((e.get("payload") or {}).get("h") or 0) for e in recent)
        total = sum(int((e.get("payload") or {}).get("n") or 0) for e in recent)
        if total > 0:
            rate = round(hit / total, 3)
            claims.append({
                "kind": "probe_rate",
                "text": f"最近 {len(recent)} 次抽查：命中 {hit}/{total} 个词（{rate}）",
                "cited_event_ids": [int(e["id"]) for e in recent],
                "value": {"hit": hit, "total": total, "rate": rate},
            })
    return claims


def verify_claim(claim: dict, ledger_by_id: dict[int, dict], item_id: int) -> dict:
    """Programmatic verification of one claim against the ledger."""
    problems: list[str] = []
    ids = claim.get("cited_event_ids")
    if not isinstance(ids, list) or not ids:
        return {"ok": False, "problems": ["missing_citation"]}
    cited: list[dict] = []
    for raw_id in ids:
        try:
            eid = int(raw_id)
        except (TypeError, ValueError):
            problems.append("bad_event_id")
            continue
        event = ledger_by_id.get(eid)
        if event is None:
            problems.append(f"missing_event:{eid}")
            continue
        if int(event.get("item_id", -1)) != int(item_id):
            problems.append(f"wrong_item:{eid}")
        cited.append(event)
    if problems:
        return {"ok": False, "problems": problems}

    kind = claim.get("kind")
    value = claim.get("value") or {}
    if kind == "last_grade":
        last = max(cited, key=lambda e: (e.get("ts") or 0, e.get("id") or 0))
        if _grade_of(last) != int(value.get("g", -1)):
            problems.append("grade_mismatch")
    elif kind == "recent_avg":
        recent = _sorted_asc([e for e in cited if e.get("event_type") == "grade"])
        if len(recent) != len(cited) or not recent:
            problems.append("non_grade_citation")
        else:
            gs = [_grade_of(e) for e in recent]
            avg = round(sum(gs) / len(gs), 2)
            if abs(avg - float(value.get("avg", -1))) > 1e-6:
                problems.append("avg_mismatch")
            if len(recent) != int(value.get("n", len(recent))):
                problems.append("count_mismatch")
    elif kind == "probe_rate":
        recent = _sorted_asc([e for e in cited if e.get("event_type") == "probe"])
        if len(recent) != len(cited) or not recent:
            problems.append("non_probe_citation")
        else:
            hit = sum(int((e.get("payload") or {}).get("h") or 0) for e in recent)
            total = sum(int((e.get("payload") or {}).get("n") or 0) for e in recent)
            if hit != int(value.get("hit", -1)) or total != int(value.get("total", -1)):
                problems.append("probe_count_mismatch")
            if total <= 0 or abs(round(hit / total, 3) - float(value.get("rate", -1))) > 1e-6:
                problems.append("rate_mismatch")
    else:
        problems.append("unknown_kind")
    return {"ok": not problems, "problems": problems}


def build_ledger_by_id(events: list[dict]) -> dict[int, dict]:
    return {int(e["id"]): e for e in events if e.get("id") is not None}


def explain_item(item_id: int, user_id: str = "default",
                 now_ms: int | None = None, limit: int = 1000) -> dict:
    events = eb.list_events(item_id, user_id, limit)
    claims = build_claims(events, now_ms)
    ledger = build_ledger_by_id(events)
    for claim in claims:
        result = verify_claim(claim, ledger, item_id)
        claim["verified"] = result["ok"]
        claim["problems"] = result["problems"]
    return {
        "item_id": int(item_id),
        "user_id": user_id,
        "claims": claims,
        "verified_count": sum(1 for c in claims if c.get("verified")),
        "total": len(claims),
    }


def wilson(k: int, n: int, z: float = 1.959964) -> list[float] | None:
    """Wilson 95% interval for a proportion (helper shared with audit scripts)."""
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]
