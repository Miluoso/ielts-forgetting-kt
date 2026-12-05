"""05 知识点异质性：不同知识点的遗忘速度到底差多少。

这是 Q2 的可行版本。原计划想直接观测"11 类中式错误哪类忘得更快"，
但存在一个硬约束：**中式表达库有标签、没有复习时序；Duolingo 有时序、没有中式标签。**
两者不能直接拼接。所以这里退一步，回答一个可验证的前置问题：

    同一份复习日志里，不同知识点的遗忘曲线斜率是否显著不同？

如果答案是"显著不同"，就证明"统一间隔"本身就是错的——
复习时间应该按知识点分配，而不是平均分配。这为后续把 11 类错误
接到动力学模型上提供了依据（而不是凭直觉赋值）。

用法：
    python scripts/05_heterogeneity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / ".pydeps", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd

MIN_EVENTS = 200  # 单个知识点至少这么多条可建模事件才参与估计


def main() -> None:
    df = pd.read_parquet(ROOT / "data/processed/train_duolingo.parquet")
    df = df[(df["n_reviews_before"] > 0) & (df["elapsed_days"] >= 0)]
    print(f"[data] {len(df):,} 行 / {df['item_id'].nunique():,} 个知识点")

    # 每个知识点的遗忘率 + 长间隔相对短间隔的遗忘增幅（斜率的稳健代理）
    g = df.groupby("item_id")
    stat = g.agg(n=("outcome", "size"),
                 forget=("outcome", lambda s: 1 - s.mean()),
                 med_gap=("gap_days", "median"))
    stat = stat[stat["n"] >= MIN_EVENTS].copy()
    print(f"[filter] {len(stat):,} 个知识点样本量 >= {MIN_EVENTS}")

    # 斜率：对每个知识点，用"短间隔组 vs 长间隔组"的遗忘率差除以间隔差
    short = df[df["gap_days"] < 3].groupby("item_id")["outcome"].agg(["mean", "size"])
    long_ = df[(df["gap_days"] >= 14) & (df["gap_days"] < 365)].groupby("item_id")["outcome"].agg(["mean", "size"])
    both = short.join(long_, how="inner", lsuffix="_s", rsuffix="_l")
    both = both[(both["size_s"] >= 50) & (both["size_l"] >= 30)]
    both["delta_forget"] = (1 - both["mean_l"]) - (1 - both["mean_s"])
    both = both.join(stat[["n"]], how="inner").dropna()

    print(f"[slope] 可用知识点 {len(both):,} 个（短间隔>=50 且 长间隔>=30 条事件）")
    d = both["delta_forget"]
    qs = {q: float(d.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    print("=== 长间隔相对短间隔的遗忘率增幅（知识点间分布）===")
    for q, v in qs.items():
        print(f"  P{int(q*100):>2}: {v:+.4f}")
    print(f"  均值: {d.mean():+.4f}   标准差: {d.std():.4f}")
    print(f"  为正的知识点占比: {(d > 0).mean()*100:.1f}%")

    spread = qs[0.95] - qs[0.05]
    print(f"\n  P95-P05 跨度: {spread:.4f}")
    print(f"  解读：同样从 '3 天内' 拉到 '14 天以上'，最容易忘的知识点比最抗忘的多掉 "
          f"{spread*100:.1f} 个百分点。统一间隔等于忽略这段差异。")

    # 与知识点整体难度的关系（是否"难的知识点忘得更快"）
    corr = both[["delta_forget"]].join(stat[["forget"]], how="inner").corr().iloc[0, 1]
    print(f"\n  斜率 vs 知识点基础遗忘率 相关性: {corr:+.4f}")
    print("  （接近 0 说明：'难'和'忘得快'是两件事，不能只按难度分配复习）")

    out = {
        "min_events": MIN_EVENTS,
        "items_total": int(df["item_id"].nunique()),
        "items_estimated": int(len(both)),
        "delta_forget_quantiles": qs,
        "delta_forget_mean": float(d.mean()),
        "delta_forget_std": float(d.std()),
        "share_positive": float((d > 0).mean()),
        "p95_minus_p05": float(spread),
        "corr_slope_vs_base_forget": float(corr),
    }
    (ROOT / "results/heterogeneity.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    both.to_csv(ROOT / "results/heterogeneity_by_item.csv")
    print(f"\n[saved] results/heterogeneity.json, results/heterogeneity_by_item.csv")


if __name__ == "__main__":
    main()
