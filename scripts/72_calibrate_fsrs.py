"""72 FSRS-5 校准评估与参数拟合：用自己的账本判断默认参数是否需要调整。

用法：
    python scripts/72_calibrate_fsrs.py
    python scripts/72_calibrate_fsrs.py --db data/evidence.sqlite3 --user default
    python scripts/72_calibrate_fsrs.py --min-reviews 300 --min-probes 100

数据：
    events.feeds_fsrs=1 的复习事件用于拟合与留出评估；
    event_type='probe' 的抽查事件只用于外部验证（不参与拟合）。

输出：results/calibration_report.json
    默认权重与候选权重在同一留出段上的 Brier / log-loss / ECE / AUC；
    候选只接受「留出段 log-loss 的聚类 bootstrap 95% CI 上界 < 0」的改变；
    候选权重只写入 JSON（applied=false），不改 server/fsrs.py。

门槛（不到就只出诊断，不拟合）：
    复习事件（除首次）>= 300，抽查事件 >= 100。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / ".pydeps", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from server.fsrs import R, W, step  # noqa: E402

DAY_MS = 86_400_000
EPS = 1e-6


def _payload(raw: str) -> dict:
    try:
        value = json.loads(raw or "{}")
        return value if isinstance(value, dict) else {}
    except (TypeError, ValueError):
        return {}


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


def build_samples(rows, w=None) -> tuple[list[dict], list[dict]]:
    """Return (review_samples, probe_samples); each has item_id, ts, p, y."""
    by_item: dict[int, list] = defaultdict(list)
    for row in rows:
        by_item[int(row["item_id"])].append(row)

    reviews: list[dict] = []
    probes: list[dict] = []
    for item_id, events in by_item.items():
        seed = 0.0
        for e in events:
            payload = _payload(e["payload"])
            if "cat_seed" in payload:
                try:
                    seed = float(payload["cat_seed"])
                except (TypeError, ValueError):
                    seed = 0.0
                break
        state = None
        last_ts = None
        for e in events:
            if e["event_type"] == "probe":
                if state is not None:
                    p = R(max(0.0, (e["ts"] - last_ts) / DAY_MS), state["s"])
                    probes.append({"item_id": item_id, "ts": int(e["ts"]),
                                   "p": p, "y": 1 if int(e["grade"]) == 1 else 0})
                continue
            if int(e["feeds_fsrs"]) != 1:
                continue
            rating = int(e["grade"]) + 1
            if state is None:
                state = step(None, rating, 0.0, seed, w)
                last_ts = e["ts"]
                continue
            t_days = max(0.0, (e["ts"] - last_ts) / DAY_MS)
            p = R(t_days, state["s"])
            reviews.append({"item_id": item_id, "ts": int(e["ts"]),
                            "p": p, "y": 1 if rating >= 2 else 0})
            state = step(state, rating, t_days, seed, w)
            last_ts = e["ts"]
    return reviews, probes


def metrics(samples: list[dict]) -> dict:
    n = len(samples)
    if not n:
        return {"n": 0}
    ys = [s["y"] for s in samples]
    ps = [min(1 - EPS, max(EPS, s["p"])) for s in samples]
    brier = sum((p - y) ** 2 for p, y in zip(ps, ys)) / n
    logloss = -sum(y * math.log(p) + (1 - y) * math.log(1 - p) for p, y in zip(ps, ys)) / n
    bins: list[list[tuple[float, int]]] = [[] for _ in range(10)]
    for p, y in zip(ps, ys):
        bins[min(9, int(p * 10))].append((p, y))
    ece = 0.0
    for bucket in bins:
        if bucket:
            mean_p = sum(p for p, _ in bucket) / len(bucket)
            mean_y = sum(y for _, y in bucket) / len(bucket)
            ece += len(bucket) / n * abs(mean_p - mean_y)
    pos = sum(1 for y in ys if y == 1)
    neg = n - pos
    auc = None
    if pos and neg:
        order = sorted(range(n), key=lambda i: ps[i])
        rank_sum = 0.0
        i = 0
        while i < n:
            j = i
            while j + 1 < n and ps[order[j + 1]] == ps[order[i]]:
                j += 1
            avg_rank = (i + j) / 2 + 1
            for k in range(i, j + 1):
                if ys[order[k]] == 1:
                    rank_sum += avg_rank
            i = j + 1
        auc = (rank_sum - pos * (pos + 1) / 2) / (pos * neg)
    return {"n": n, "brier": brier, "logloss": logloss, "ece": ece,
            "auc": auc, "base_rate": pos / n}


def _logloss(p: float, y: int) -> float:
    p = min(1 - EPS, max(EPS, p))
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def delta_ci(paired: list[dict], resamples: int = 400, seed: int = 20261223) -> tuple[float, list[float]]:
    """Cluster bootstrap by item over (candidate − default) log-loss."""
    if not paired:
        return 0.0, [0.0, 0.0]
    items: dict[int, list[dict]] = defaultdict(list)
    for s in paired:
        items[s["item_id"]].append(s)
    item_ids = sorted(items)
    rng = random.Random(seed)
    deltas = []
    for _ in range(resamples):
        chosen = [rng.choice(item_ids) for _ in item_ids]
        total = 0.0
        n = 0
        for it in chosen:
            for s in items[it]:
                total += _logloss(s["p_candidate"], s["y"]) - _logloss(s["p"], s["y"])
                n += 1
        if n:
            deltas.append(total / n)
    if not deltas:
        return 0.0, [0.0, 0.0]
    deltas.sort()
    lo = deltas[int(0.025 * (len(deltas) - 1))]
    hi = deltas[int(0.975 * (len(deltas) - 1))]
    return sum(deltas) / len(deltas), [lo, hi]


def fit_weights(train_rows, lam: float = 0.1) -> tuple[list[float], dict]:
    """Fit log-multipliers on W[0..3] by L2-regularised log-loss."""
    try:
        from scipy.optimize import minimize
    except ImportError:
        return list(W), {"status": "scipy_missing"}

    def builder(theta):
        w = list(W)
        for k in range(4):
            w[k] = W[k] * math.exp(theta[k])
        samples, _ = build_samples(train_rows, w)
        return samples

    def objective(theta):
        samples = builder(theta)
        if not samples:
            return 1e9
        return sum(_logloss(s["p"], s["y"]) for s in samples) / len(samples) \
            + lam * sum(x * x for x in theta)

    result = minimize(objective, [0.0, 0.0, 0.0, 0.0], method="L-BFGS-B",
                      bounds=[(-1.5, 1.5)] * 4, options={"maxiter": 80})
    theta = [float(x) for x in result.x]
    w = list(W)
    for k in range(4):
        w[k] = W[k] * math.exp(theta[k])
    return w, {"status": "ok", "theta": theta, "nfev": int(result.nfev),
               "train_loss": float(result.fun)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.environ.get("EVIDENCE_DB_PATH", ""))
    parser.add_argument("--user", default="default")
    parser.add_argument("--min-reviews", type=int, default=300)
    parser.add_argument("--min-probes", type=int, default=100)
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--out", default=str(ROOT / "results" / "calibration_report.json"))
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    db_path = Path(args.db).expanduser() if args.db else ROOT / "server" / "evidence.sqlite3"
    if not db_path.is_file():
        _write(out_path, {"status": "no_database", "n_reviews": 0, "n_probes": 0})
        print(f"[skip] 账本不存在：{db_path}")
        return 0

    rows = load_rows(db_path, args.user)
    reviews, probes = build_samples(rows)
    report = {"n_reviews": len(reviews), "n_probes": len(probes),
              "default_reviews": metrics(reviews), "default_probes": metrics(probes)}

    if len(reviews) < args.min_reviews:
        report["status"] = "insufficient_reviews"
        _write(out_path, report)
        print(f"复习事件 {len(reviews)} < {args.min_reviews}：不拟合，只输出默认参数诊断。")
        return 0
    if len(probes) < args.min_probes:
        report["status"] = "insufficient_probes"
        _write(out_path, report)
        print(f"抽查事件 {len(probes)} < {args.min_probes}：不拟合，只输出默认参数诊断。")
        return 0

    ordered = sorted(reviews, key=lambda s: s["ts"])
    cutoff = ordered[int(0.8 * (len(ordered) - 1))]["ts"]
    train_rows = [r for r in rows if r["ts"] <= cutoff]
    eval_rows = [r for r in rows if r["ts"] > cutoff]

    eval_reviews, _ = build_samples(eval_rows)
    w_candidate, info = fit_weights(train_rows, lam=args.lam)
    cand_eval, _ = build_samples(eval_rows, w_candidate)

    paired = []
    for a, b in zip(eval_reviews, cand_eval):
        if a["ts"] == b["ts"] and a["item_id"] == b["item_id"]:
            paired.append({**a, "p_candidate": b["p"]})

    delta, ci = delta_ci(paired)
    accepted = bool(info.get("status") == "ok" and ci[1] < 0)

    report.update({
        "status": info.get("status", "ok"),
        "fit": info,
        "default_eval_reviews": metrics(eval_reviews),
        "candidate_eval_reviews": metrics(cand_eval),
        "eval_logloss_delta": delta,
        "eval_logloss_delta_ci95": ci,
        "accepted": accepted,
        "candidate_weights": [round(x, 6) for x in w_candidate] if info.get("status") == "ok" else None,
        "applied": False,
    })
    _write(out_path, report)
    if info.get("status") == "ok":
        print(f"候选 log-loss 差值 {delta:+.4f}，95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]，accepted={accepted}")
    else:
        print(f"拟合不可用：{info}")
    return 0


def _write(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
