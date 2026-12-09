"""02 EDA：出图。每张图都对应 README 里的一句结论。

图 1 gap_forget_curve.png    间隔 -> 遗忘率（含按熟练度分层的分面）
图 2 user_forget_dist.png    学习者级遗忘率分布（说明"平均分配"为什么不合理）
图 3 gap_hist.png            间隔分布（长尾，说明为什么用 log 变换）

用法：python scripts/02_eda.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / ".pydeps", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

GAP_BINS = [0, 0.25, 1, 2, 3, 7, 14, 30, 60, 90, 180, 365, 3650]


def main() -> None:
    df = pd.read_parquet(ROOT / "data/interim/events_duolingo.parquet")
    df = df[(df["n_reviews_before"] > 0) & (df["elapsed_days"] >= 0)].copy()
    print(f"[load] modelable={len(df):,} users={df['user_id'].nunique():,}")

    # ---- 图 1：间隔 -> 遗忘率，按熟练度分层
    df["exp_bucket"] = pd.cut(df["n_reviews_before"], bins=[0, 5, 20, 50, 200, 10**9],
                              labels=["1-5", "6-20", "21-50", "51-200", "200+"])
    df["gap_bin"] = pd.cut(df["gap_days"], bins=GAP_BINS, right=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    overall = df.groupby("gap_bin", observed=True).agg(forget=("outcome", lambda s: 1 - s.mean()),
                                                       n=("outcome", "size"))
    overall = overall[overall["n"] >= 200]
    x = np.arange(len(overall))
    axes[0].plot(x, overall["forget"], marker="o", color="#1f3a5f")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(i) for i in overall.index], rotation=45, ha="right", fontsize=8)
    axes[0].set_xlabel("复习间隔（天）")
    axes[0].set_ylabel("遗忘率")
    axes[0].set_title("图1a 间隔 → 遗忘率（全样本，n≥200 的桶）")
    axes[0].grid(alpha=0.3)

    for label, sub in df.groupby("exp_bucket", observed=True):
        g = sub.groupby("gap_bin", observed=True).agg(forget=("outcome", lambda s: 1 - s.mean()),
                                                      n=("outcome", "size"))
        g = g[g["n"] >= 100]
        if len(g) >= 3:
            axes[1].plot(np.arange(len(g)), g["forget"], marker="o", label=f"历史次数 {label}")
    axes[1].set_xlabel("间隔桶（序号，从短到长）")
    axes[1].set_ylabel("遗忘率")
    axes[1].set_title("图1b 分层后：熟练度相近时，间隔越长遗忘越多")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "gap_forget_curve.png", dpi=150)
    plt.close(fig)

    # ---- 图 2：学习者级遗忘率分布
    u = df.groupby("user_id")["outcome"].agg(["mean", "size"])
    u = u[u["size"] >= 20]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.hist(1 - u["mean"], bins=40, color="#2f6f8f", alpha=0.85)
    ax.axvline(1 - u["mean"].mean(), color="#c0392b", linestyle="--",
               label=f"全样本均值 {1-u['mean'].mean():.3f}")
    ax.set_xlabel("学习者遗忘率")
    ax.set_ylabel("学习者数")
    ax.set_title(f"图2 学习者间遗忘率差异（{len(u):,} 位学习者，≥20 次事件）")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "user_forget_dist.png", dpi=150)
    plt.close(fig)

    # ---- 图 3：间隔分布
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.hist(np.log1p(df["gap_days"]), bins=60, color="#4a7c59", alpha=0.85)
    ax.set_xlabel("log(1 + 间隔天数)")
    ax.set_ylabel("事件数")
    ax.set_title("图3 间隔分布（长尾 → 建模用 log 变换）")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "gap_hist.png", dpi=150)
    plt.close(fig)

    print("[done] 已生成 figures/gap_forget_curve.png, user_forget_dist.png, gap_hist.png")


if __name__ == "__main__":
    main()
