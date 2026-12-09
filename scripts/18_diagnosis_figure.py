"""把 AUC 归因结果画成诊断图（README 主图）。

读两个已经算好的 JSON，不重跑模型：
    results/auc_decomposition_cv.json   跨学习者切分的逐组减法
    results/auc_decomposition.json      随机切分 + 学习者内 AUC
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CV = json.loads((ROOT / "results" / "auc_decomposition_cv.json").read_text(encoding="utf-8"))
RS = json.loads((ROOT / "results" / "auc_decomposition.json").read_text(encoding="utf-8"))
OUT = ROOT / "figures" / "auc_decomposition.png"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig = plt.figure(figsize=(13.5, 5.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1.0, 0.95], wspace=0.34)

# ---- 左：逐组减法
ax = fig.add_subplot(gs[0, 0])
order = [
    ("A_all12", "全部\n特征", 13),
    ("B_user_only", "仅学习者\n水平", 1),
    ("C_no_user", "去学习者级\n（不掉）", 12),
    ("D_no_user_window", "再去\n时间窗", 8),
    ("E_no_user_window_itemdiff", "再去\n条目难度", 7),
    ("G_timing_only", "仅间隔\n类特征", 4),
]
labels, aucs, ns = [], [], []
for key, lab, n in order:
    if key in CV["auc"]:
        labels.append(lab)
        aucs.append(CV["auc"][key]["auc"])
        ns.append(n)
colors = ["#2f5d8a", "#b4472e", "#2f5d8a", "#4a7fa5", "#6b9ac0", "#8fb4d0"]
bars = ax.bar(range(len(aucs)), aucs, color=colors, width=0.62)
for i, (b, v, n) in enumerate(zip(bars, aucs, ns)):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", fontsize=9.5)
    ax.text(b.get_x() + b.get_width() / 2, 0.505, f"{n} 特征", ha="center", fontsize=7.5, color="white")
ax.axhline(0.5, color="#888", ls="--", lw=1.2)
ax.text(len(aucs) - 0.45, 0.512, "随机 = 0.5", fontsize=7.5, color="#666", ha="right")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylim(0.48, 0.80)
ax.set_ylabel("AUC（未见过的学习者）")
ax.set_title("跨学习者切分：逐组做减法\n13 个特征里，1 个就够", fontsize=10.5)
ax.grid(axis="y", alpha=0.25)

# 标注 94.7%
if "B_user_only" in CV["auc"]:
    ratio = CV["auc"]["B_user_only"]["auc"] / CV["auc"]["A_all12"]["auc"]
    ax.annotate(f"单特征已达全部的 {ratio * 100:.1f}%",
                xy=(1, aucs[1]), xytext=(1.4, 0.775),
                fontsize=9, color="#b4472e",
                arrowprops=dict(arrowstyle="->", color="#b4472e", lw=1.2))

# ---- 中：学习者内 AUC
ax = fig.add_subplot(gs[0, 1])
pw = RS["within_user_pairwise"]
names = {"item_succ_rate_before": "该知识点\n历史正确率",
         "history_seen": "该知识点\n复习次数",
         "gap_days": "间隔\n天数"}
keys = [k for k in names if k in pw]
vals = [pw[k]["auc_within_user"] for k in keys]
bars = ax.bar(range(len(vals)), vals, color=["#8c6a4a", "#8c6a4a", "#8c6a4a"], width=0.55)
offsets = [(0, 9), (0, 9), (0, -14)]
for b, v, off in zip(bars, vals, offsets):
    ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                xytext=off, ha="center", va="bottom" if off[1] > 0 else "top", fontsize=9.5)
ax.axhline(0.5, color="#b4472e", ls="--", lw=1.4)
ax.text(len(vals) - 0.5, 0.5015, "抛硬币", fontsize=8, color="#b4472e", ha="right")
ax.set_xticks(range(len(keys)))
ax.set_xticklabels([names[k] for k in keys], fontsize=8)
ax.set_ylim(0.49, 0.525)
ax.set_ylabel("学习者内 AUC")
ax.set_title("同一学习者内部：能分辨\n哪条更容易忘吗？", fontsize=10.5)
ax.grid(axis="y", alpha=0.25)

# ---- 右：间隔分桶保留率
ax = fig.add_subplot(gs[0, 2])
gaps = [0.12, 8.4, 42.4, 256.3]
rets = [0.927, 0.912, 0.896, 0.880]
ax.plot(gaps, rets, marker="o", ms=5, lw=2, color="#4a7fa5")
ann_off = [(-4, 9), (0, 9), (0, 9), (0, 9)]
for g, r, off in zip(gaps, rets, ann_off):
    ax.annotate(f"{r:.3f}", (g, r), textcoords="offset points", xytext=off,
                ha="center", fontsize=8.5)
ax.set_xscale("log")
ax.set_ylim(0.86, 0.94)
ax.set_xlabel("距上次复习天数（对数）")
ax.set_ylabel("保留率")
ax.set_title("隔一年只掉 4.7 个百分点\n（间隔效应本身就很弱）", fontsize=10.5)
ax.grid(alpha=0.25)

fig.suptitle("一个 0.7212 的 AUC 是怎么被拆开的", fontsize=13, y=1.01)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=160, bbox_inches="tight", facecolor="white")
print(f"[saved] {OUT.relative_to(ROOT)}")
