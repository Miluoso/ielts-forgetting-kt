"""09 策略模拟：固定复习预算下，哪种排程最能命中"会忘"的内容。

这是第 6 周的核心交付。原方案问的是"同样复习次数，换排程能多记住多少"。

方法（可辩护的近似，不是凭空假设）
--------------------------------
真实的反事实（"如果当时复习了会怎样"）无法观测，所以这里用**命中率**做代理指标：

    给定每个学习者只能复习 K 次，三种策略各自挑 K 个事件，
    看被挑中的事件里"真实会遗忘"的比例有多高。

这叫 precision@K，含义直接：**复习预算有限时，哪套排程把力气花在了最该花的地方。**
随机选是基准线（≈ 整体遗忘率），超过它才叫有效。

三种策略：
  A 平均分配   : 按时间轮询（模拟"每天按顺序过一遍"）
  B 模型排程   : 按模型预测的复发风险降序
  C 优先顽固   : 按该学习者对该知识点的历史错误率降序

用法：
    python scripts/09_strategy_sim.py --k 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / ".pydeps", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

FEATURES = ["log_gap", "item_seen_before", "item_succ_rate_before",
            "cnt_1d", "succ_rate_1d", "cnt_7d", "succ_rate_7d", "cnt_30d", "succ_rate_30d",
            "user_succ_rate_before", "prev_outcome",
            "gap_x_experience", "retrievability_proxy"]


def hit_rate(selected: pd.DataFrame) -> tuple[float, int]:
    """被选中事件里真实遗忘的比例。"""
    if selected.empty:
        return float("nan"), 0
    return float(1 - selected["outcome"].mean()), len(selected)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=20, help="每个学习者的复习预算（事件数）")
    ap.add_argument("--max-users", type=int, default=20000)
    args = ap.parse_args()

    tr = pd.read_parquet(ROOT / "data/processed/train_duolingo.parquet")
    te = pd.read_parquet(ROOT / "data/processed/test_duolingo.parquet")

    # 限制学习者数，保证每个学习者都有足够事件可比
    counts = te["user_id"].value_counts()
    keep_users = counts[counts >= args.k].index[:args.max_users]
    te = te[te["user_id"].isin(set(keep_users))].copy()
    print(f"[data] 训练 {len(tr):,} 行 / 评估 {len(te):,} 行 / {te['user_id'].nunique():,} 学习者（每人 >= {args.k} 事件）")

    # 训练模型（与消融实验 G5 同配置）
    m = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.07, max_leaf_nodes=31, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, random_state=42, class_weight="balanced")
    m.fit(tr[FEATURES].to_numpy(np.float32), tr["outcome"].to_numpy(int))
    te["risk"] = m.predict_proba(te[FEATURES].to_numpy(np.float32))[:, 1]
    print("[model] 风险预测完成")

    # 策略 C 的排序键：该学习者对该知识点的历史错误率
    te["item_err"] = 1 - te["item_succ_rate_before"]
    te["chrono"] = te["t_days"]

    rng = np.random.default_rng(42)
    te["rand"] = rng.random(len(te))

    strategies = {
        "A 平均分配（轮询）": "chrono",
        "B 模型排程（风险降序）": "risk",
        "C 优先顽固（历史错误率）": "item_err",
        "基准：随机抽取": "rand",
    }

    rows = []
    for name, key in strategies.items():
        picked = (te.sort_values(["user_id", key], ascending=[True, False])
                    .groupby("user_id", sort=False).head(args.k))
        rate, n = hit_rate(picked)
        rows.append({"strategy": name, "hit_rate": rate, "n_selected": n})

    baseline_forget = float(1 - te["outcome"].mean())
    df = pd.DataFrame(rows)
    df["lift_vs_random"] = df["hit_rate"] - df.loc[df["strategy"] == "基准：随机抽取", "hit_rate"].iloc[0]

    print(f"\n=== 策略模拟（每人预算 K={args.k} 次，整体遗忘率 {baseline_forget:.4f}）===")
    print(f"{'策略':<26}{'命中率':>10}{'相对随机':>12}{'选中数':>12}")
    for _, r in df.iterrows():
        print(f"{r['strategy']:<26}{r['hit_rate']:>10.4f}{r['lift_vs_random']:>+12.4f}{int(r['n_selected']):>12,}")

    best = df.sort_values("hit_rate", ascending=False).iloc[0]
    print(f"\n结论：{best['strategy']} 命中率最高（{best['hit_rate']:.4f}），"
          f"相对随机 {best['lift_vs_random']:+.4f}")

    # 换算成"同样预算能多覆盖多少会遗忘的事件"
    rand_rate = float(df.loc[df["strategy"] == "基准：随机抽取", "hit_rate"].iloc[0])
    n_sel = int(df.loc[df["strategy"] == best["strategy"], "n_selected"].iloc[0])
    extra = int(round((best["hit_rate"] - rand_rate) * n_sel))
    print(f"      同预算下，比随机多命中约 {extra:,} 个'会遗忘'的事件")

    out = {
        "k_per_user": args.k,
        "users_evaluated": int(te["user_id"].nunique()),
        "baseline_forget_rate": baseline_forget,
        "strategies": df.to_dict(orient="records"),
        "best": best["strategy"],
        "extra_forgetting_caught": extra,
        "note": "指标为 precision@K 代理：真实反事实不可观测；随机抽取为基准线",
    }
    (ROOT / "results/strategy_simulation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(ROOT / "results/strategy_simulation.csv", index=False)
    print("\n[saved] results/strategy_simulation.json, .csv")


if __name__ == "__main__":
    main()
