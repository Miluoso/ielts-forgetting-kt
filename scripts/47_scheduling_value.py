"""重算「智能排期到底值多少」——用产品真正的指标。

上一版算的是「固定 20 次预算内的命中率」，两个毛病：
    1. 命中率被条目总数压住，学习者有几百条、只有 20 次机会，天花板本来就很低
    2. 命中率不是学习者在意的东西，学习者在意的是「一个月后还记得多少」

这一版换成：
    学习者有 N 条内容，每天复习 K 条，连续 D 天。
    衡量：D 天结束时，全部 N 条的平均可提取性 R。
    比较：随机选 / 按 R 最低选 / 按 FSRS 到期选 / 只练从没练过的。

另外分不同 N 与 K 来测，回答一个产品问题：
    什么规模下排期才有意义，什么规模下不必纠结。

用产品里同一套 FSRS-5 参数，保证和页面上算的是同一个模型。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".pydeps"))

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "scheduling_value.json"

# 与页面完全一致的 FSRS-5 权重（19 个）
W = [0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604, 0.0046, 1.54575,
     0.1192, 1.01925, 1.9395, 0.11, 0.29605, 2.2698, 0.2315, 2.9898, 0.51655, 0.6621]
F, C = 19 / 81, -0.5
TARGET = 0.90

SEED = 20261210
rng = np.random.default_rng(SEED)


def clamp_d(d):
    return float(np.clip(d, 1, 10))


def d0(g):
    return clamp_d(W[4] - np.exp(W[5] * (g - 1)) + 1)


def s0(g):
    return min(100.0, W[g - 1])


def retrievability(t, s):
    if s <= 0:
        return 0.0
    b = 1 + F * (t / s)
    if b <= 0:
        return 0.0
    return float(min(1.0, b ** C))


def next_d(d, g):
    de = -W[6] * (g - 3)
    dp = d + de * ((10 - d) / 9)
    return clamp_d(W[7] * d0(4) + (1 - W[7]) * dp)


def next_s(d, s, r, g):
    td = 11 - d
    ts = s ** (-W[9])
    tr = np.exp(W[10] * (1 - r)) - 1
    h = W[15] if g == 2 else 1
    b = W[16] if g == 4 else 1
    return max(0.01, s * (1 + td * ts * tr * h * b * np.exp(W[8])))


def forget_s(d, s, r):
    return max(0.01, min(s, W[11] * d ** (-W[12]) *
                          ((s + 1) ** W[13] - 1) * np.exp(W[14] * (1 - r))))


class Item:
    __slots__ = ("s", "d", "last", "reps")

    def __init__(self):
        self.s = None
        self.d = None
        self.last = None
        self.reps = 0

    def r(self, day):
        if self.s is None:
            return 0.0          # 从没练过 → 视为完全不会
        return retrievability(day - self.last, self.s)

    def review(self, day, grade):
        if self.s is None:
            self.s = s0(grade)
            self.d = d0(grade)
        else:
            r = retrievability(day - self.last, self.s)
            if grade == 1:
                self.s = forget_s(self.d, self.s, r)
            else:
                self.s = next_s(self.d, self.s, r, grade)
            self.d = next_d(self.d, grade)
        self.last = day
        self.reps += 1


def simulate(n_items: int, per_day: int, days: int, policy: str,
             grade_probs=(0.08, 0.18, 0.44, 0.30)) -> dict:
    """跑一次模拟，返回结束时平均 R 与复习分布。"""
    items = [Item() for _ in range(n_items)]
    reviews = 0

    for day in range(1, days + 1):
        # ---- 选哪 K 条 ----
        if policy == "random":
            idx = rng.choice(n_items, size=min(per_day, n_items), replace=False)
        elif policy == "lowest_r":
            rs = np.array([it.r(day) for it in items])
            idx = np.argsort(rs)[:per_day]
        elif policy == "due":
            # FSRS 到期：按 R 已跌到 0.9 以下的程度排，练过的优先，
            # 没练过的按「新内容」插队（模拟真实产品的混合队列）
            cand = []
            for i, it in enumerate(items):
                if it.s is None:
                    cand.append((0.0, i))       # 新内容，优先级等同于刚到期
                else:
                    cand.append((it.r(day) - TARGET, i))
            cand.sort()
            idx = [i for _, i in cand[:per_day]]
        elif policy == "new_first":
            new = [i for i, it in enumerate(items) if it.s is None]
            if len(new) >= per_day:
                idx = new[:per_day]
            else:
                rs = np.array([it.r(day) for it in items])
                old = np.argsort(rs)[:per_day - len(new)]
                idx = new + [i for i in old if i not in new]
        else:
            raise ValueError(policy)

        # ---- 复习，答对率由当前 R 决定（FSRS 的基本假设） ----
        for i in idx:
            it = items[i]
            p_correct = it.r(day) if it.s is not None else 0.0
            ok = rng.random() < max(0.05, p_correct) if it.s is not None else False
            if it.s is None:
                grade = 2                     # 新内容第一次学，按「困难」算
            else:
                grade = 3 if ok else 1
            it.review(day, grade)
            reviews += 1

    final = float(np.mean([it.r(days + 1) for it in items]))
    seen = sum(1 for it in items if it.s is not None)
    return {
        "mean_r": round(final, 4),
        "coverage": round(seen / n_items, 4),
        "reviews": reviews,
        "mean_s": round(float(np.mean([it.s or 0 for it in items])), 2),
    }


def main() -> None:
    print("=" * 72)
    print("  排期价值：每天练 K 条，30 天后平均可提取性 R")
    print("=" * 72)

    POLICIES = [
        ("random", "随机选"),
        ("new_first", "新内容优先"),
        ("due", "按 FSRS 到期"),
        ("lowest_r", "按 R 最低"),
    ]

    days = 30
    grid = []
    sizes = [50, 170, 500, 1000]
    budgets = [5, 10, 20]

    for n in sizes:
        for k in budgets:
            row = {"n_items": n, "per_day": k, "days": days, "policies": {}}
            base = None
            for pid, pname in POLICIES:
                # 每个配置跑 5 次取均值，压随机波动
                runs = [simulate(n, k, days, pid)["mean_r"] for _ in range(5)]
                m = float(np.mean(runs))
                row["policies"][pid] = round(m, 4)
                if pid == "random":
                    base = m
            for pid, _ in POLICIES:
                row["policies"][pid + "_vs_random"] = round(
                    row["policies"][pid] - base, 4)
            grid.append(row)
            print(f"\n  N={n:>4} 条 · 每天 {k:>2} 条 · {days} 天"
                  f"（覆盖一轮需 {n / k:.0f} 天）")
            for pid, pname in POLICIES:
                v = row["policies"][pid]
                d = row["policies"][pid + "_vs_random"]
                mark = "" if pid == "random" else f"  ({d:+.4f})"
                print(f"      {pname:<8} R={v:.4f}{mark}")

    # 找出「排期最有价值」的配置
    best = max(grid, key=lambda r: r["policies"]["lowest_r_vs_random"])
    worst = min(grid, key=lambda r: r["policies"]["lowest_r_vs_random"])

    print("\n" + "=" * 72)
    print(f"  排期收益最大：N={best['n_items']} 每天 {best['per_day']} 条，"
          f"比随机高 {best['policies']['lowest_r_vs_random']:+.4f}")
    print(f"  排期收益最小：N={worst['n_items']} 每天 {worst['per_day']} 条，"
          f"比随机高 {worst['policies']['lowest_r_vs_random']:+.4f}")

    out = {
        "days": days,
        "fsrs_weights": W,
        "note": ("按 R 最低选的策略是理论最优上界（它假设模型完全知道每条的记忆状态），"
                 "真实产品只能逼近它。random 是下界。两者之差就是「排期这件事」的全部空间。"),
        "grid": grid,
        "best": {"n_items": best["n_items"], "per_day": best["per_day"],
                 "gain": best["policies"]["lowest_r_vs_random"]},
        "worst": {"n_items": worst["n_items"], "per_day": worst["per_day"],
                  "gain": worst["policies"]["lowest_r_vs_random"]},
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
