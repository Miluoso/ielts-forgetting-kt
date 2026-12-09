"""诊断：0.69 的 AUC 到底来自哪里？

矛盾点：
    脚本 14 说熟练度组剔除后 AUC 掉 0.1410，是唯一重要的组。
    脚本 15 说多练一次只换来约 1 个百分点的保留率。
    两者如果都成立，说明"熟练度"这个词被混淆了两件事：
        (a) 这条错句练过几次        —— 知识点级
        (b) 这个学习者整体正确率如何 —— 学习者级

假设：(b) 才是 AUC 的主要来源。它不是在"预测这条错句会不会忘"，
      而是在"认出这个人整体水平高低"。这是 AUC 的经典陷阱：
      学习者级特征携带了标签基线比例的个体差异，模型学到的不是遗忘机制。

检验：
    1. 只用 user_succ_rate_before 一个特征，AUC 是多少？
    2. 只用 item 级特征（复习次数、该知识点历史正确率），AUC 是多少？
    3. 在学习者内部做比较（同一学习者内，正确率高于/低于其自身基线的知识点），
       还有多少可预测性？—— 这是"去学习者基线"后的真实遗忘信号。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

TRAIN = ROOT / "data" / "processed" / "train_duolingo.parquet"
OUT = ROOT / "results" / "auc_decomposition.json"
N = 1_500_000
SEED = 42


def main() -> None:
    print("[1/3] 载入 ...")
    df = pd.read_parquet(
        TRAIN,
        columns=["user_id", "item_id", "gap_days", "outcome", "history_seen",
                 "item_succ_rate_before", "user_succ_rate_before", "user_seen_before"],
    )
    df = df[(df["gap_days"] > 0) & (df["gap_days"] < 400)]
    if len(df) > N:
        df = df.sample(N, random_state=SEED)
    print(f"    {len(df):,} 条 / {df['user_id'].nunique():,} 学习者")

    y = df["outcome"].to_numpy(np.int8)
    rng = np.random.default_rng(SEED)
    mask = rng.random(len(y)) < 0.8

    def auc_of(cols: list[str], label: str) -> float:
        x = df[cols].fillna(0.5).to_numpy(np.float64)
        if x.shape[1] == 0:
            return float("nan")
        mu, sd = x[mask].mean(0), x[mask].std(0)
        sd[sd == 0] = 1.0
        xs = (x - mu) / sd
        m = LogisticRegression(max_iter=400, solver="lbfgs")
        m.fit(xs[mask], y[mask])
        a = roc_auc_score(y[~mask], m.predict_proba(xs[~mask])[:, 1])
        print(f"    {label:38s} AUC={a:.4f}")
        return float(a)

    print("\n[2/3] 单组对照 ...")
    res = {}
    res["user_only"] = auc_of(["user_succ_rate_before"], "只用学习者整体正确率（1 个特征）")
    res["user_seen_only"] = auc_of(["user_seen_before"], "只用该学习者练过多少次（1 个特征）")
    res["item_only"] = auc_of(["history_seen", "item_succ_rate_before"], "只用知识点级特征（2 个）")
    res["gap_only"] = auc_of(["gap_days"], "只用间隔（1 个）")
    res["all"] = auc_of(
        ["user_succ_rate_before", "user_seen_before", "history_seen", "item_succ_rate_before", "gap_days"],
        "全部（5 个）",
    )

    print("\n[3/3] 去学习者基线后还剩多少信号 ...")
    # 在学习者内部标准化：每个学习者的特征减去该学习者自己的均值，保留"这条错句相对于此人其他错句"的差异
    g = df.groupby("user_id")
    for c in ["item_succ_rate_before", "history_seen", "gap_days"]:
        df[f"{c}_within"] = df[c].fillna(0.5) - g[c].transform("mean")
        df[f"{c}_within"] = df[f"{c}_within"].fillna(0.0)

    res["within_user"] = auc_of(
        ["item_succ_rate_before_within", "history_seen_within", "gap_days_within"],
        "学习者内去均值后的知识点信号（3 个）",
    )

    # 同一学习者内部的分辨力：只在该学习者自己的样本对里比较。
    # 用 Mann-Whitney 秩和精确计算，不需要抽样：
    #   组内 AUC = (R_pos - n_pos(n_pos+1)/2) / (n_pos * n_neg)
    # 整体按 n_pos*n_neg 加权池化，等价于"随机取同学习者的两条，特征高的那条是否也更容易答对"。
    print("\n    学习者内配对一致性（同一学习者内，特征更高的那条是否更容易答对）：")
    pair = {}
    sub = df[df["user_seen_before"] >= 10].copy()
    print(f"    参与检验的事件：{len(sub):,} / 学习者 {sub['user_id'].nunique():,}")
    for c in ["item_succ_rate_before", "history_seen", "gap_days"]:
        s = sub[[c, "outcome", "user_id"]].dropna()
        s = s.assign(_r=s.groupby("user_id")[c].rank(method="average"))
        agg = s.groupby("user_id").apply(
            lambda g: pd.Series({
                "n1": float((g["outcome"] == 1).sum()),
                "n0": float((g["outcome"] == 0).sum()),
                "r1": float(g.loc[g["outcome"] == 1, "_r"].sum()),
            }),
            include_groups=False,
        )
        agg = agg[(agg["n1"] > 0) & (agg["n0"] > 0)]
        u = agg["r1"] - agg["n1"] * (agg["n1"] + 1) / 2.0
        w = agg["n1"] * agg["n0"]
        auc_within = float((u / (agg["n1"] * agg["n0"]) * w).sum() / w.sum())
        pair[c] = {
            "auc_within_user": round(auc_within, 4),
            "n_users": int(len(agg)),
            "n_pairs": int(w.sum()),
        }
        print(f"      {c:26s} 学习者内 AUC={auc_within:.4f}  "
              f"({len(agg):,} 学习者，{int(w.sum()):,} 个可比对)")

    gap_gain = res["all"] - res["user_only"]
    out = {
        "question": "0.69 的 AUC 来自预测遗忘，还是来自认出学习者水平？",
        "n_events": int(len(y)),
        "single_group_auc": {k: round(v, 4) for k, v in res.items()},
        "within_user_pairwise": pair,
        "auc_gain_over_user_baseline": round(gap_gain, 5),
        "interpretation": (
            "若 user_only 已接近 all，说明模型主要在识别学习者整体水平，"
            "而不是预测单个知识点的遗忘。这类 AUC 不能当成遗忘建模的成绩。"
        ),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}")
    print(f"\n    只用学习者特征 AUC={res['user_only']:.4f}；全部特征 {res['all']:.4f}；"
          f"多出来的部分只有 {gap_gain:+.4f}")


if __name__ == "__main__":
    main()
