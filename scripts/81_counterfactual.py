"""81 反事实策略沙盘：同一批历史复习日志，固定预算下并排回放 4 种策略。

策略（对事件打分，高分优先占用预算）：
    A 按时序（先到先复习）        score = -全局顺序
    B 间隔优先（gap_days 大优先） score = gap_days
    C 优先顽固（历史错误率）      score = 该用户该词既往错误率（只使用前序事件，先验收缩）
    D 交错分配（同类不连排）      按 C 的分数取，但相邻两次不选同一 item
    E 基线：随机（固定种子）

指标（预算 = 日志总事件数的 10% / 25% / 40%）：
    hit_rate   选中的事件里「本来会忘（outcome=0）」的比例（precision@K）
    retention  1 - 未被选中的遗忘数 / 总数（假设被选中的遗忘会被挽救，是上界口径）
    recall     抓到的遗忘 / 全部遗忘
置信区间：按用户整群 bootstrap（400 次，seed=2026）。

边界：固定日志回放只估计同一批日志上的策略差异；策略若改变学习者行为，
回放会高估或低估；retention 是上界代理，不是随机对照的因果效应。
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(__import__("sys").stdout, "reconfigure"):
    __import__("sys").stdout.reconfigure(encoding="utf-8", errors="replace")

BUDGETS = (0.10, 0.25, 0.40)
BOOT = 400
SEED = 2026
STRATEGY_KEYS = ("A 按时序", "B 间隔优先", "C 优先顽固", "D 交错分配", "E 随机")
BOUNDARY = ("固定历史日志回放只估计同一批日志上的策略差异，不等同于随机对照的因果效应；"
            "若策略改变学习者行为，回放会有偏。retention 为『被选中的遗忘会被挽救』的上界代理，"
            "且样本对低熟练度层做了补抽，绝对水平不代表总体，只比较策略差异。")


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8", newline="") as fh:
        for idx, rec in enumerate(csv.DictReader(fh)):
            try:
                rows.append({
                    "order": idx,
                    "user": str(rec["user_id"]),
                    "item": str(rec["item_id"]),
                    "gap": float(rec.get("gap_days") or 0.0),
                    "outcome": int(float(rec.get("outcome") or 0)),
                })
            except (KeyError, ValueError):
                continue
    return rows


def score_rows(rows: list[dict], seed: int = SEED) -> dict[str, list[float]]:
    """Return score per row (higher = picked earlier) for each strategy."""
    n = len(rows)
    rng = random.Random(seed)
    rand_scores = [rng.random() for _ in range(n)]
    seen: dict[tuple[str, str], list[int]] = {}
    prior_w = 2.0
    total_bad = sum(1 - r["outcome"] for r in rows)
    global_err = (total_bad / n) if n else 0.0
    c_scores = [0.0] * n
    for idx, r in enumerate(rows):
        key = (r["user"], r["item"])
        hist = seen.setdefault(key, [0, 0])  # [seen, bad]
        c_scores[idx] = ((hist[1] + prior_w * global_err) / (hist[0] + prior_w))
        hist[0] += 1
        hist[1] += 1 - r["outcome"]
    a_scores = [-float(r["order"]) for r in rows]
    b_scores = [r["gap"] for r in rows]
    order = sorted(range(n), key=lambda i: (-c_scores[i], rows[i]["order"]))
    d_pick: list[int] = []
    picked: set[int] = set()
    last_item = None
    for i in order:
        if rows[i]["item"] == last_item:
            continue
        d_pick.append(i)
        picked.add(i)
        last_item = rows[i]["item"]
    for i in order:
        if i not in picked:
            d_pick.append(i)
    rank = {i: n - pos for pos, i in enumerate(d_pick)}
    d_scores = [float(rank[i]) for i in range(n)]
    return {
        "A 按时序": a_scores,
        "B 间隔优先": b_scores,
        "C 优先顽固": c_scores,
        "D 交错分配": d_scores,
        "E 随机": rand_scores,
    }


def select_top(scores: list[float], k: int) -> set[int]:
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return set(order[:k])


def metrics(rows: list[dict], selected: set[int]) -> dict:
    n = len(rows)
    k = len(selected)
    forgot = sum(1 - r["outcome"] for r in rows)
    caught = sum(1 - rows[i]["outcome"] for i in selected)
    return {
        "k": k,
        "caught": caught,
        "forgot": forgot,
        "hit_rate": round(caught / k, 4) if k else None,
        "recall": round(caught / forgot, 4) if forgot else None,
        "retention": round(1 - (forgot - caught) / n, 4) if n else None,
    }


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    pos = (len(ys) - 1) * p
    lo = int(pos)
    hi = min(len(ys) - 1, lo + 1)
    frac = pos - lo
    return ys[lo] * (1 - frac) + ys[hi] * frac


def bootstrap(rows: list[dict], selected: dict[str, set[int]], budget: float,
              boot: int = BOOT, seed: int = SEED) -> dict[str, dict]:
    """Cluster bootstrap by user for hit_rate and retention."""
    users: dict[str, dict] = {}
    for idx, r in enumerate(rows):
        u = users.setdefault(r["user"], {"n": 0, "forgot": 0, "k": {}, "caught": {}})
        u["n"] += 1
        bad = 1 - r["outcome"]
        u["forgot"] += bad
        for name, sel in selected.items():
            if idx in sel:
                u["k"][name] = u["k"].get(name, 0) + 1
                u["caught"][name] = u["caught"].get(name, 0) + bad
    ids = list(users)
    rng = random.Random(seed)
    samples = {name: {"hit": [], "ret": []} for name in selected}
    for _ in range(boot):
        draw = [users[rng.choice(ids)] for _ in range(len(ids))] if ids else []
        n = sum(u["n"] for u in draw)
        forgot = sum(u["forgot"] for u in draw)
        if not n:
            continue
        for name in selected:
            k = sum(u["k"].get(name, 0) for u in draw)
            caught = sum(u["caught"].get(name, 0) for u in draw)
            if k:
                samples[name]["hit"].append(caught / k)
                samples[name]["ret"].append(1 - (forgot - caught) / n)
    out = {}
    for name, vals in samples.items():
        out[name] = {
            "hit_rate_ci95": [round(_pct(vals["hit"], 0.025), 4), round(_pct(vals["hit"], 0.975), 4)] if vals["hit"] else None,
            "retention_ci95": [round(_pct(vals["ret"], 0.025), 4), round(_pct(vals["ret"], 0.975), 4)] if vals["ret"] else None,
        }
    return out


def simulate(rows: list[dict], boot: int = BOOT) -> dict:
    if not rows:
        return {"status": "insufficient_data", "note": BOUNDARY}
    scores = score_rows(rows)
    n = len(rows)
    result = {
        "status": "ok",
        "data_rows": n,
        "users": len({r["user"] for r in rows}),
        "items": len({r["item"] for r in rows}),
        "forget_rate": round(sum(1 - r["outcome"] for r in rows) / n, 4),
        "budgets": {},
        "note": BOUNDARY,
    }
    for frac in BUDGETS:
        k = max(1, round(n * frac))
        selected = {name: select_top(scores[name], k) for name in STRATEGY_KEYS}
        cis = bootstrap(rows, selected, frac, boot=boot)
        slot = {"budget_fraction": frac, "k": k, "strategies": {}}
        for name in STRATEGY_KEYS:
            m = metrics(rows, selected[name])
            m.update(cis.get(name, {}))
            slot["strategies"][name] = m
        result["budgets"][str(frac)] = slot
    return result


def render_md(rep: dict) -> str:
    if rep.get("status") != "ok":
        return "# 反事实策略沙盘\n\n数据不足，无法生成。\n"
    lines = ["# 反事实策略沙盘（固定预算回放）", "",
             f"数据：`{rep.get('source', 'assets/sample_revlog.csv')}` · {rep['data_rows']} 行 · "
             f"{rep['users']} 用户 · {rep['items']} 条目 · 整体遗忘率 {rep['forget_rate']}", ""]
    for frac, slot in rep["budgets"].items():
        lines += [f"## 预算 {int(float(frac) * 100)}%（K = {slot['k']} 次复习）", "",
                  "| 策略 | 命中率 | 95% CI | 保留率(上界) | 95% CI | 抓到遗忘占比 |",
                  "|---|---|---|---|---|---|"]
        for name, m in slot["strategies"].items():
            hit_ci = m.get("hit_rate_ci95") or ["—", "—"]
            ret_ci = m.get("retention_ci95") or ["—", "—"]
            lines.append(f"| {name} | {m['hit_rate']} | [{hit_ci[0]}, {hit_ci[1]}] | "
                         f"{m['retention']} | [{ret_ci[0]}, {ret_ci[1]}] | {m['recall']} |")
        lines.append("")
    lines += ["> " + rep["note"], ""]
    return "\n".join(lines)


def write_js(rep: dict, path: Path) -> None:
    path.write_text("window.CF_DATA = " + json.dumps(rep, ensure_ascii=False) + ";\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="81 反事实策略沙盘")
    ap.add_argument("--csv", default=str(ROOT / "assets" / "sample_revlog.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "counterfactual.json"))
    ap.add_argument("--md", default=str(ROOT / "results" / "counterfactual_report.md"))
    ap.add_argument("--js", default=str(ROOT / "assets" / "counterfactual_data.js"))
    ap.add_argument("--boot", type=int, default=BOOT)
    args = ap.parse_args(argv)
    rows = load_rows(Path(args.csv))
    rep = simulate(rows, boot=args.boot)
    rep["source"] = str(Path(args.csv).relative_to(ROOT)) if Path(args.csv).is_relative_to(ROOT) else args.csv
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_md(rep)
    Path(args.md).write_text(md, encoding="utf-8")
    write_js(rep, Path(args.js))
    print(md)
    print(f"[saved] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
