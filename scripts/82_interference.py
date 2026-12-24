"""82 干扰感知排程准实验：前 24h 复习过高混淆邻居是否降低本次回忆成功率。

协议（阈值/窗口/结局/判定全部事前冻结）：docs/interference_protocol_v1.json
用法：
    python scripts/82_interference.py
    python scripts/82_interference.py --db server/evidence.sqlite3 --out results/interference.json

只在检出（p<0.05 且 diff 的 95% CI 上界 < 0）时才进入下一步队列顺序实验；
否则报告写「未检出稳定干扰，沿用 FSRS 默认排程」。本脚本不改排程、不改账本。
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROTOCOL = ROOT / "docs" / "interference_protocol_v1.json"
SEED = 2026
BOOT = 400
PERMS = 1000
MIN_PER_GROUP = 30
STOP = set("a an the to of and or in on at for with is are was were be been it this that as by from not but".split())


def load_protocol() -> dict:
    try:
        return json.loads(PROTOCOL.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load_items() -> list[dict]:
    text = (ROOT / "assets" / "app.js").read_text(encoding="utf-8")
    key = "var BANK="
    start = text.index(key) + len(key)
    bank, _ = json.JSONDecoder().raw_decode(text[start:])
    return [{"i": idx, "t": it.get("t", ""), "g": it.get("g") or it.get("b") or ""}
            for idx, it in enumerate(bank)]


def tokens(sentence: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", sentence.lower()) if w not in STOP and len(w) > 1}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def build_graph(items: list[dict], same_j: float = 0.25, cross_j: float = 0.50) -> set[tuple[int, int]]:
    toks = {it["i"]: tokens(it["g"]) for it in items}
    edges: set[tuple[int, int]] = set()
    for a, b in itertools.combinations(items, 2):
        j = jaccard(toks[a["i"]], toks[b["i"]])
        if (a["t"] == b["t"] and j >= same_j) or j >= cross_j:
            edges.add((min(a["i"], b["i"]), max(a["i"], b["i"])))
    return edges


def load_grade_events(db: Path) -> list[dict]:
    connection = sqlite3.connect(str(db), timeout=10.0)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            "SELECT id, user_id, item_id, grade, ts FROM events "
            "WHERE event_type='grade' AND feeds_fsrs=1 ORDER BY user_id, ts, id"
        ).fetchall()
    finally:
        connection.close()
    return [dict(r) for r in rows]


def annotate(events: list[dict], edges: set[tuple[int, int]], window_ms: int) -> list[dict]:
    recent: dict[str, list[dict]] = {}
    out = []
    for e in events:
        prev = recent.setdefault(e["user_id"], [])
        exposed = any(
            (min(e["item_id"], p["item_id"]), max(e["item_id"], p["item_id"])) in edges
            for p in prev if 0 <= e["ts"] - p["ts"] <= window_ms
        )
        out.append({**e, "exposed": exposed, "recall": 1 if int(e["grade"]) >= 2 else 0})
        prev.append(e)
        recent[e["user_id"]] = [p for p in prev if e["ts"] - p["ts"] <= window_ms]
    return out


def _quartile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    pos = (len(ys) - 1) * q
    lo = int(pos)
    hi = min(len(ys) - 1, lo + 1)
    frac = pos - lo
    return ys[lo] * (1 - frac) + ys[hi] * frac


def summarize(rows: list[dict]) -> dict:
    exp = [r for r in rows if r["exposed"]]
    un = [r for r in rows if not r["exposed"]]
    base = {
        "n_events": len(rows), "n_exposed": len(exp), "n_unexposed": len(un),
    }
    if len(exp) < MIN_PER_GROUP or len(un) < MIN_PER_GROUP:
        return {**base, "status": "insufficient_data", "decision": "insufficient_data"}

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    r_exp = mean([r["recall"] for r in exp])
    r_un = mean([r["recall"] for r in un])
    diff = r_exp - r_un
    rng = random.Random(SEED)
    boots = []
    for _ in range(BOOT):
        se = mean([exp[rng.randrange(len(exp))]["recall"] for _ in range(len(exp))])
        su = mean([un[rng.randrange(len(un))]["recall"] for _ in range(len(un))])
        boots.append(se - su)
    ci = [round(_quartile(boots, 0.025), 4), round(_quartile(boots, 0.975), 4)]
    flags = [r["exposed"] for r in rows]
    recalls = [r["recall"] for r in rows]
    hits = 0
    for _ in range(PERMS):
        rng.shuffle(flags)
        e = [recalls[i] for i in range(len(rows)) if flags[i]]
        u = [recalls[i] for i in range(len(rows)) if not flags[i]]
        if len(e) < 2 or len(u) < 2:
            continue
        if abs(mean(e) - mean(u)) >= abs(diff) - 1e-12:
            hits += 1
    p_value = round((hits + 1) / (PERMS + 1), 4)
    detected = p_value < 0.05 and ci[1] < 0
    return {
        **base,
        "status": "ok",
        "recall_exposed": round(r_exp, 4),
        "recall_unexposed": round(r_un, 4),
        "diff": round(diff, 4),
        "diff_ci95": ci,
        "p_value": p_value,
        "decision": "detected" if detected else "not_detected",
    }


def run(db: Path) -> dict:
    protocol = load_protocol()
    if not db.exists():
        return {"status": "insufficient_data", "reason": "db_missing", "protocol": protocol.get("protocol")}
    items = load_items()
    edges = build_graph(items)
    window_ms = int(protocol.get("exposure", {}).get("window_hours", 24)) * 3600 * 1000
    events = load_grade_events(db)
    rows = annotate(events, edges, window_ms)
    result = summarize(rows)
    result.update({
        "protocol": protocol.get("protocol"),
        "graph": {"items": len(items), "edges": len(edges)},
        "window_hours": window_ms // 3_600_000,
        "note": protocol.get("boundary", ""),
    })
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="82 干扰感知排程准实验")
    ap.add_argument("--db", default=str(ROOT / "server" / "evidence.sqlite3"))
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    rep = run(Path(args.db))
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
