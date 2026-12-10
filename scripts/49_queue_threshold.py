"""扫描「新内容基准风险」的最优取值。

背景：
    buildQueue 给没练过的句子一个固定风险值，用来和练过的句子一起排序。
    这个值取多少，决定了产品在「铺开覆盖面」和「及时复习旧内容」之间怎么取舍。

    取 0.5（原值）：老内容几乎总排在前面，新内容轮不到 —— 模拟显示比随机还差
    取 1.0：新内容永远优先，旧的拖到快忘光才复习 —— 违背 FSRS 的 0.9 目标
    最优值在中间，具体多少取决于学习者有多少内容要学、每天能练几条。

这个脚本就是对 0.4 到 1.0 逐档扫描，在每个规模下找最好的那个点。

判据不是「平均 R 最高」——那只奖励铺量。真正该看的是：
    已学过内容的平均 R（复习是否及时）
    和 全部内容的平均 R（覆盖是否够广）
两个都列出来，再给一个加权分。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))

import numpy as np

OUT = ROOT / "results" / "queue_threshold.json"

W = [0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604, 0.0046, 1.54575,
     0.1192, 1.01925, 1.9395, 0.11, 0.29605, 2.2698, 0.2315, 2.9898, 0.51655, 0.6621]
F, C = 19 / 81, -0.5
TARGET = 0.90
DAYS = 30
REPEATS = 4


def clamp_d(d):
    return float(np.clip(d, 1, 10))


def d0(g):
    return clamp_d(W[4] - np.exp(W[5] * (g - 1)) + 1)


def s0(g):
    return min(100.0, W[g - 1])


def r_of(t, s):
    if s is None or s <= 0:
        return 0.0
    b = 1 + F * (t / s)
    return float(min(1.0, b ** C)) if b > 0 else 0.0


def next_d(d, g):
    de = -W[6] * (g - 3)
    return clamp_d(W[7] * d0(4) + (1 - W[7]) * (d + de * ((10 - d) / 9)))


def next_s(d, s, r, g):
    h = W[15] if g == 2 else 1
    b = W[16] if g == 4 else 1
    return max(0.01, s * (1 + (11 - d) * s ** (-W[9]) *
                          (np.exp(W[10] * (1 - r)) - 1) * h * b * np.exp(W[8])))


def forget_s(d, s, r):
    return max(0.01, min(s, W[11] * d ** (-W[12]) *
                          ((s + 1) ** W[13] - 1) * np.exp(W[14] * (1 - r))))


class Item:
    __slots__ = ("s", "d", "last")

    def __init__(self):
        self.s = self.d = self.last = None

    def r(self, day):
        return 0.0 if self.s is None else r_of(day - self.last, self.s)

    def review(self, day, g):
        if self.s is None:
            self.s, self.d = s0(g), d0(g)
        else:
            r = r_of(day - self.last, self.s)
            self.s = forget_s(self.d, self.s, r) if g == 1 else next_s(self.d, self.s, r, g)
            self.d = next_d(self.d, g)
        self.last = day


def run(n_items: int, per_day: int, fresh_base: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    items = [Item() for _ in range(n_items)]

    for day in range(1, DAYS + 1):
        risk = np.array([fresh_base if it.s is None else 1.0 - it.r(day) for it in items])
        idx = np.argsort(-risk)[:per_day]
        for i in idx:
            it = items[i]
            if it.s is None:
                it.review(day, 2)
            else:
                ok = rng.random() < max(0.05, it.r(day))
                it.review(day, 3 if ok else 1)

    all_r = float(np.mean([it.r(DAYS + 1) for it in items]))
    seen = [it for it in items if it.s is not None]
    seen_r = float(np.mean([it.r(DAYS + 1) for it in seen])) if seen else 0.0
    return {
        "all_r": round(all_r, 4),
        "seen_r": round(seen_r, 4),
        "coverage": round(len(seen) / n_items, 4),
    }


def main() -> None:
    bases = [0.40, 0.50, 0.60, 0.70, 0.72, 0.80, 0.90, 1.00]
    sizes = [(170, 10), (170, 20), (500, 10), (500, 20), (1000, 20)]

    print("=" * 78)
    print("  新内容基准风险扫描 · 30 天后")
    print("  all_r = 全部内容平均可提取性（覆盖+复习综合）")
    print("  seen_r = 已学内容平均可提取性（只看复习是否及时）")
    print("=" * 78)

    rows = []
    for n, k in sizes:
        print(f"\n  N={n} 条 · 每天 {k} 条（覆盖一轮需 {n / k:.0f} 天）")
        print(f"    {'基准':>6} {'all_r':>8} {'seen_r':>8} {'覆盖':>7}")
        best = None
        for b in bases:
            vals = [run(n, k, b, 1000 + i) for i in range(REPEATS)]
            a = float(np.mean([v["all_r"] for v in vals]))
            s = float(np.mean([v["seen_r"] for v in vals]))
            c = float(np.mean([v["coverage"] for v in vals]))
            row = {"n_items": n, "per_day": k, "fresh_base": b,
                   "all_r": round(a, 4), "seen_r": round(s, 4), "coverage": round(c, 4)}
            rows.append(row)
            mark = ""
            # 综合分：覆盖率与及时性各半，避免只奖励铺量
            score = a * 0.5 + s * 0.5
            if best is None or score > best[0]:
                best = (score, b, row)
            print(f"    {b:>6.2f} {a:>8.4f} {s:>8.4f} {c:>7.3f}")
        print(f"    → 最佳基准 {best[1]:.2f}"
              f"（all_r {best[2]['all_r']:.4f} / seen_r {best[2]['seen_r']:.4f}）")

    # 各规模的最佳值汇总
    print("\n" + "=" * 78)
    print("  各规模的最佳基准值")
    summary = {}
    for n, k in sizes:
        sub = [r for r in rows if r["n_items"] == n and r["per_day"] == k]
        b = max(sub, key=lambda r: r["all_r"] * 0.5 + r["seen_r"] * 0.5)
        summary[f"{n}x{k}"] = {"fresh_base": b["fresh_base"], "all_r": b["all_r"],
                               "seen_r": b["seen_r"], "coverage": b["coverage"]}
        print(f"    N={n:>4} 每天 {k:>2} 条 → 基准 {b['fresh_base']:.2f}"
              f"  all_r {b['all_r']:.4f}  seen_r {b['seen_r']:.4f}")

    vals = [v["fresh_base"] for v in summary.values()]
    overall = round(float(np.median(vals)), 2)
    print(f"\n  中位数：{overall:.2f}")

    OUT.write_text(json.dumps({
        "days": DAYS, "rows": rows, "best_per_scale": summary,
        "recommended": overall,
        "note": ("基准值是「没练过的句子在队列排序里拿到的风险分」。"
                 "分数越高，新内容越容易插到前面。0.5 会让练过的旧内容几乎永远优先，"
                 "1.0 会让旧内容拖到快忘光。中位数作为统一默认值，"
                 "各规模的最佳值也一并列出，改动规模时可以重取。"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
