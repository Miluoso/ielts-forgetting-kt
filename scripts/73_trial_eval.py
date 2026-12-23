"""73 排期对照试验评估：固定间隔臂 vs 当前队列臂的 7 天抽查记忆率。

用法：
    python scripts/73_trial_eval.py
    python scripts/73_trial_eval.py --db data/evidence.sqlite3 --user default
    python scripts/73_trial_eval.py --perm 10000 --out results/trial_eval.json

数据来源：events 表
    - trial 事件（state='on'）的最后一条时间戳 = 试验开始时间；
    - 试验开始后首次被复习的条目为合格条目；
    - 合格条目的 probe 事件（距上次复习 6.5–7.5 天）为目标结果；
    - 臂别由 user_id|item_id|seed 的 FNV-1a 32 位哈希决定，与前端 trialArm 一致。

输出：results/trial_eval.json
    两臂 n / 回忆率 / Wilson 95% CI / 差值 / 置换检验 p 值 / 决策标签。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / ".pydeps", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SEED = "policy-trial-v1-2026"
DAY_MS = 86_400_000
Z = 1.959963984540054


def fnv1a32(text: str) -> int:
    """FNV-1a 32-bit over UTF-16 code units, identical to the browser trialHash."""
    h = 2166136261
    raw = text.encode("utf-16-le", "surrogatepass")
    for k in range(0, len(raw), 2):
        unit = raw[k] | (raw[k + 1] << 8)
        h ^= unit
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def arm_of(user_id: str, item_id: int, seed: str = SEED) -> str:
    return "fixed" if fnv1a32(f"{user_id}|{item_id}|{seed}") % 2 == 0 else "fsrs"


def wilson(successes: int, n: int, z: float = Z) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def load_rows(db_path: Path, user_id: str) -> list[sqlite3.Row]:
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


def trial_start(rows) -> int | None:
    start = None
    for r in rows:
        if r["event_type"] != "trial":
            continue
        try:
            payload = json.loads(r["payload"] or "{}")
        except (TypeError, ValueError):
            continue
        if payload.get("state") == "on":
            start = int(r["ts"])
    return start


def eligible_items(rows, start: int) -> set[int]:
    first: dict[int, int] = {}
    for r in rows:
        if int(r["feeds_fsrs"]) != 1:
            continue
        i = int(r["item_id"])
        if i not in first or r["ts"] < first[i]:
            first[i] = int(r["ts"])
    return {i for i, ts in first.items() if ts >= start}


def collect_probes(rows, items: set[int]) -> list[dict]:
    out = []
    for r in rows:
        if r["event_type"] != "probe":
            continue
        i = int(r["item_id"])
        if i not in items:
            continue
        try:
            payload = json.loads(r["payload"] or "{}")
        except (TypeError, ValueError):
            payload = {}
        hits = payload.get("h") if isinstance(payload.get("h"), int) else None
        total = payload.get("n") if isinstance(payload.get("n"), int) else None
        out.append({"item_id": i, "ts": int(r["ts"]),
                    "y": 1 if int(r["grade"]) == 1 else 0,
                    "arm": payload.get("a"), "key": payload.get("k"),
                    "hits": hits, "total": total})
    return out


def probe_arm(sample: dict, user_id: str) -> str:
    """Payload arm written at probe time wins; legacy probes fall back to the index hash."""
    code = sample.get("arm")
    if code == "f":
        return "fixed"
    if code == "s":
        return "fsrs"
    return arm_of(user_id, sample["item_id"])


def arm_stats(samples: list[dict]) -> dict:
    n = len(samples)
    k = sum(s["y"] for s in samples)
    return {"n": n, "recalled": k, "rate": k / n if n else None,
            "ci95": wilson(k, n) if n else [0.0, 0.0]}


def permutation_p(fixed: list[int], fsrs: list[int], resamples: int = 10000,
                  seed: int = 20261223) -> float:
    if not fixed or not fsrs:
        return 1.0
    observed = sum(fixed) / len(fixed) - sum(fsrs) / len(fsrs)
    pooled = fixed + fsrs
    n_f = len(fixed)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(resamples):
        rng.shuffle(pooled)
        diff = sum(pooled[:n_f]) / n_f - sum(pooled[n_f:]) / (len(pooled) - n_f)
        if abs(diff) >= abs(observed) - 1e-12:
            extreme += 1
    return (extreme + 1) / (resamples + 1)


def mde_pp(n_per_arm: int, baseline: float, alpha: float = 0.05, power: float = 0.80) -> float | None:
    """Minimum detectable difference (two-sided) for two equal arms, in percentage points."""
    if n_per_arm <= 0 or not 0 < baseline < 1:
        return None
    z = 1.959963984540054 + 0.8416212335729143
    p = baseline
    se = math.sqrt(2 * p * (1 - p) / n_per_arm)
    return z * se * 100


def decide(a: dict, b: dict, diff: float, p_value: float, diff_ci: list[float],
           mde: float | None = None) -> str:
    if a["n"] < 30 or b["n"] < 30:
        return "insufficient"
    if diff >= 0.05 and diff_ci[0] > 0:
        return "benefit"
    if diff <= -0.05 and diff_ci[1] < 0:
        return "harm"
    if p_value < 0.05 and abs(diff) >= 0.05:
        return "benefit" if diff > 0 else "harm"
    if mde is not None and mde > 5.0:
        return "underpowered"
    return "no_difference_detected"


def diff_ci_boot(fixed: list[int], fsrs: list[int], resamples: int = 2000,
                 seed: int = 20261224) -> list[float]:
    if not fixed or not fsrs:
        return [0.0, 0.0]
    rng = random.Random(seed)
    diffs = []
    for _ in range(resamples):
        f = [rng.choice(fixed) for _ in fixed]
        g = [rng.choice(fsrs) for _ in fsrs]
        diffs.append(sum(f) / len(f) - sum(g) / len(g))
    diffs.sort()
    return [diffs[int(0.025 * (len(diffs) - 1))], diffs[int(0.975 * (len(diffs) - 1))]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.environ.get("EVIDENCE_DB_PATH", ""))
    parser.add_argument("--user", default="default")
    parser.add_argument("--perm", type=int, default=10000)
    parser.add_argument("--out", default=str(ROOT / "results" / "trial_eval.json"))
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    db_path = Path(args.db).expanduser() if args.db else ROOT / "server" / "evidence.sqlite3"

    if not db_path.is_file():
        _write(out_path, {"status": "no_database"})
        print(f"[skip] 账本不存在：{db_path}")
        return 0

    rows = load_rows(db_path, args.user)
    start = trial_start(rows)
    if start is None:
        _write(out_path, {"status": "no_trial", "user": args.user})
        print("账本里没有 trial 事件（试验开关从未打开或未上报）。")
        return 0

    items = eligible_items(rows, start)
    probes = collect_probes(rows, items)
    fixed_probes = [s for s in probes if probe_arm(s, args.user) == "fixed"]
    fsrs_probes = [s for s in probes if probe_arm(s, args.user) == "fsrs"]
    fixed = [s["y"] for s in fixed_probes]
    fsrs = [s["y"] for s in fsrs_probes]

    a, b = arm_stats([{"y": y} for y in fixed]), arm_stats([{"y": y} for y in fsrs])
    diff = (a["rate"] - b["rate"]) if (a["n"] and b["n"]) else 0.0
    diff_ci = diff_ci_boot(fixed, fsrs)
    p_value = permutation_p(fixed, fsrs, resamples=args.perm)
    observed = [y for y in fixed + fsrs]
    baseline = (sum(observed) / len(observed)) if observed else 0.8
    mde = mde_pp(min(a["n"], b["n"]) or 1, baseline) if (a["n"] and b["n"]) else None

    def word_rate(samples):
        rows_ = [s for s in samples if s.get("hits") is not None and s.get("total")]
        if not rows_:
            return None
        return sum(s["hits"] for s in rows_) / sum(s["total"] for s in rows_)

    def distinct_items(samples):
        return len({s["key"] or str(s["item_id"]) for s in samples})

    report = {
        "status": "ok",
        "user": args.user,
        "trial_start": start,
        "eligible_items": len(items),
        "items_fixed": distinct_items(fixed_probes),
        "items_fsrs": distinct_items(fsrs_probes),
        "fixed": a,
        "fsrs": b,
        "fixed_word_hit_rate": word_rate(fixed_probes),
        "fsrs_word_hit_rate": word_rate(fsrs_probes),
        "diff_fixed_minus_fsrs": diff,
        "diff_ci95": diff_ci,
        "permutation_p": p_value,
        "mde_pp": mde,
        "decision": decide(a, b, diff, p_value, diff_ci, mde),
    }
    _write(out_path, report)
    print(f"fixed n={a['n']} rate={a['rate']} | fsrs n={b['n']} rate={b['rate']} | "
          f"diff={diff:+.3f} p={p_value:.3f} "
          f"MDE={mde:.1f}pp decision={report['decision']}"
          if mde is not None else
          f"fixed n={a['n']} | fsrs n={b['n']} | decision={report['decision']}")
    return 0


def _write(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
