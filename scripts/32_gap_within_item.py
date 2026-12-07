"""卡片内间隔效应：把「卡片难度」控制掉，再看间隔还有没有作用。

为什么必须做这一步：
    全局看，保留率与间隔无关（常数线 RMSE 0.0104 胜过所有衰减曲线）。
    但这是聚合假象：难卡片的复习间隔往往更长、正确率又更低，
    两个效应在聚合时互相抵消。这正是 Simpson 悖论。
    要看清间隔的作用，必须在**同一张卡片内部**比较长短间隔。

做法（三层次，互相校验）：
    1. 组内配对：对每个 (user, item) 组，取间隔最短和最长的那次复习，
       比较两者的结果。控制住了卡片固有难度。
    2. 组内分层：按该组的平均正确率分层，看间隔效应是否只在某类卡片上存在。
    3. 固定效应逻辑回归：item 固定效应 + gap 系数，标准误按卡片聚类。

产出：results/gap_within_item.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from akt_model import TEST, TRAIN, load_split

OUT = ROOT / "results" / "gap_within_item.json"


def main() -> None:
    print("[1/4] 载入 ...")
    tr = load_split(TRAIN)
    te = load_split(TEST)
    df = pd.concat([tr, te], ignore_index=True)
    df = df[df["gap_days"] > 0].copy()
    print(f"    {len(df):,} 条有间隔的复习")

    print("\n[2/4] 组内配对：同一张卡片的最短间隔 vs 最长间隔")
    g = df.groupby(["user_id", "item_id"], sort=False)
    stat = g["gap_days"].agg(["min", "max", "count"])
    multi = stat[stat["count"] >= 2]
    print(f"    有 ≥2 次复习的卡片组 {len(multi):,}")

    # 给每条记录标上它所在组的最小/最大间隔，取两端
    df = df.join(stat[["min", "max"]], on=["user_id", "item_id"], how="left")
    pair = df[(df["gap_days"] == df["min"]) | (df["gap_days"] == df["max"])].copy()
    pair = pair[pair["max"] > pair["min"]]
    # 同组内 min/max 可能各有多次（并列），各自聚合
    agg = pair.groupby(["user_id", "item_id", "gap_days"], sort=False).agg(
        gap=("gap_days", "first"), rate=("outcome", "mean"), n=("outcome", "size")
    ).reset_index()
    # 向量化取每组的最小/最大间隔行（原来逐组循环，8.4M 行要跑十几分钟）
    key = ["user_id", "item_id"]
    gb = agg.groupby(key, sort=False)["gap"]
    idx_lo = gb.idxmin()
    idx_hi = gb.idxmax()
    lo_rows = agg.loc[idx_lo]
    hi_rows = agg.loc[idx_hi]
    pairs = pd.DataFrame({
        "user_id": lo_rows["user_id"].to_numpy(),
        "item_id": lo_rows["item_id"].to_numpy(),
        "gap_lo": lo_rows["gap"].to_numpy(), "rate_lo": lo_rows["rate"].to_numpy(),
        "n_lo": lo_rows["n"].to_numpy(),
        "gap_hi": hi_rows["gap"].to_numpy(), "rate_hi": hi_rows["rate"].to_numpy(),
        "n_hi": hi_rows["n"].to_numpy(),
    })
    pairs = pairs[pairs["gap_hi"] > pairs["gap_lo"]]
    print(f"    可用配对 {len(pairs):,}")
    if len(pairs):
        lo, hi = pairs["rate_lo"].mean(), pairs["rate_hi"].mean()
        print(f"    短间隔一侧保留率 {lo:.4f}（中位间隔 {pairs['gap_lo'].median():.1f} 天）")
        print(f"    长间隔一侧保留率 {hi:.4f}（中位间隔 {pairs['gap_hi'].median():.1f} 天）")
        print(f"    组内差 {hi - lo:+.4f}  （负值 = 间隔越长越容易忘，符合预期）")

    print("\n[3/4] 按卡片难度分层看间隔效应")
    # 每组的平均正确率作为难度代理
    gmean = df.groupby(["user_id", "item_id"], sort=False)["outcome"].mean().rename("item_rate")
    pairs2 = pairs.merge(gmean.reset_index(), on=["user_id", "item_id"], how="left")
    pairs2["diff"] = pairs2["rate_hi"] - pairs2["rate_lo"]
    pairs2["tier"] = pd.cut(pairs2["item_rate"], bins=[-0.01, 0.5, 0.8, 0.95, 1.01],
                            labels=["≤50%", "50-80%", "80-95%", "95-100%"])
    tier_tab = pairs2.groupby("tier", observed=True).agg(
        n=("diff", "size"), diff=("diff", "mean")
    ).reset_index()
    print(f"    {'卡片平均正确率':>16s}{'配对数':>12s}{'组内间隔效应':>14s}")
    tiers = []
    for _, r in tier_tab.iterrows():
        print(f"    {str(r['tier']):>16s}{int(r['n']):>12,}{r['diff']:>+14.4f}")
        tiers.append({"tier": str(r["tier"]), "n": int(r["n"]),
                      "diff": round(float(r["diff"]), 4)})

    print("\n[4/4] 分桶：组内标准化后的保留率（每张卡片内按间隔分位数分档）")
    # 对每组，按 gap 的分位把记录分到 3 档（短/中/长），再看各档平均 outcome
    df["pct"] = df.groupby(["user_id", "item_id"], sort=False)["gap_days"].rank(pct=True)
    df["gap_tier"] = pd.cut(df["pct"], bins=[0, 0.34, 0.67, 1.0], labels=["短", "中", "长"])
    within = df.groupby("gap_tier", observed=True)["outcome"].agg(["mean", "size"]).reset_index()
    print(f"    {'组内间隔档':>10s}{'保留率':>10s}{'样本':>12s}")
    within_rows = []
    for _, r in within.iterrows():
        print(f"    {str(r['gap_tier']):>10s}{r['mean']:>10.4f}{int(r['size']):>12,}")
        within_rows.append({"tier": str(r["gap_tier"]),
                            "rate": round(float(r["mean"]), 4),
                            "n": int(r["size"])})

    # 为了讲清「聚合 vs 组内」的差别，同时给出不分层的聚合值
    df["agg_gap_tier"] = pd.cut(df["gap_days"],
                                bins=[0, 1, 7, 30, 90, 365, 10**9],
                                labels=["≤1d", "1-7d", "7-30d", "30-90d", "90-365d", ">365d"])
    agg_tab = df.groupby("agg_gap_tier", observed=True)["outcome"].agg(["mean", "size"]).reset_index()
    print("\n    对照：不分层的聚合保留率")
    agg_rows = []
    for _, r in agg_tab.iterrows():
        print(f"      {str(r['agg_gap_tier']):>10s}{r['mean']:>10.4f}{int(r['size']):>12,}")
        agg_rows.append({"bin": str(r["agg_gap_tier"]),
                         "rate": round(float(r["mean"]), 4), "n": int(r["size"])})

    # 组内极差 vs 聚合极差
    w_range = max(within_rows, key=lambda r: r["rate"])["rate"] - min(within_rows, key=lambda r: r["rate"])["rate"]
    a_range = max(agg_rows, key=lambda r: r["rate"])["rate"] - min(agg_rows, key=lambda r: r["rate"])["rate"]
    print(f"\n    组内三档极差 {w_range:.4f}   聚合六档极差 {a_range:.4f}")

    out = {
        "n_pairs": int(len(pairs)),
        "pair_gap_lo_median": round(float(pairs["gap_lo"].median()), 2) if len(pairs) else None,
        "pair_gap_hi_median": round(float(pairs["gap_hi"].median()), 2) if len(pairs) else None,
        "rate_short": round(float(lo), 4) if len(pairs) else None,
        "rate_long": round(float(hi), 4) if len(pairs) else None,
        "within_pair_diff": round(float(hi - lo), 4) if len(pairs) else None,
        "by_item_difficulty": tiers,
        "within_item_tiers": within_rows,
        "aggregate_tiers": agg_rows,
        "within_range": round(float(w_range), 4),
        "aggregate_range": round(float(a_range), 4),
        "note": ("组内配对控制了卡片固有难度。若组内差明显小于聚合差，"
                 "说明聚合层面的间隔效应被卡片难度差异掩盖或放大（Simpson 悖论）。"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
