"""把 AKT-inspired 变体的旧/新消融结果画成对照图（README 主图）。

重点不是画「谁最高」，而是让「全局 AUC 高但学习者内 AUC 低」这件事一眼可见：
静态特征那根柱子全局最高，学习者内那根几乎贴着 0.5。
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = ROOT / "figures" / "akt_duolingo_compare.png"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 手工挑选要展示的配置（按学习者内 AUC 从低到高）
SHOW = [
    ("nogap", "62 类 skill\n裸 AKT", "AKT-inspired"),
    ("cat_hist", "62 类 skill\n+技能历史+间隔", "AKT"),
    ("item_hist", "1.8 万 item\n+技能历史+间隔", "AKT"),
    ("final", "1.8 万 item（放大）\n+技能历史+间隔", "AKT"),
    ("item_hist_nogap", "1.8 万 item（放大）\n+技能历史·无间隔", "AKT"),
]

rows = []
for tag, label, family in SHOW:
    p = ROOT / "results" / f"akt_duolingo_{tag}.json"
    if not p.exists():
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    metrics = d.get("test")
    if not metrics:
        print(f"[skip legacy] {p.name}: no isolated held-out test metrics")
        continue
    rows.append({
        "label": label,
        "auc": metrics["auc"],
        "wauc": metrics["within_user_auc"],
        "family": family,
    })

# 静态特征基线（来自 auc_decomposition_cv.json / auc_decomposition.json）
cv = json.loads((ROOT / "results" / "auc_decomposition_cv.json").read_text(encoding="utf-8"))
rs = json.loads((ROOT / "results" / "auc_decomposition.json").read_text(encoding="utf-8"))
rows.insert(0, {
    "label": "静态特征\n13 特征·梯度提升树",
    "auc": cv["auc"]["A_all12"]["auc"],
    "wauc": rs["within_user_pairwise"]["item_succ_rate_before"]["auc_within_user"],
    "family": "静态",
})

rows.sort(key=lambda r: r["wauc"])

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.25, 1]})

# ---- 左：双指标条形
ax = axes[0]
x = range(len(rows))
w = 0.38
c_global = ["#e0a08c" if r["family"] == "静态" else "#8fb4d0" for r in rows]
c_within = ["#b4472e" if r["family"] == "静态" else "#2f5d8a" for r in rows]
bars1 = ax.bar([i - w / 2 for i in x], [r["auc"] for r in rows], w,
               color=c_global, edgecolor="#555", lw=0.5)
bars2 = ax.bar([i + w / 2 for i in x], [r["wauc"] for r in rows], w,
               color=c_within, edgecolor="#222", lw=0.5)
for b in list(bars1) + list(bars2):
    h = b.get_height()
    ax.text(b.get_x() + b.get_width() / 2, h + 0.006, f"{h:.3f}",
            ha="center", fontsize=7.8)
ax.axhline(0.5, color="#888", ls="--", lw=1.2)
ax.text(len(rows) - 0.55, 0.506, "随机 0.5", fontsize=7.5, color="#666", ha="right")
ax.set_xticks(list(x))
ax.set_xticklabels([r["label"] for r in rows], fontsize=7.2)
ax.set_ylim(0.45, 0.80)
ax.set_ylabel("AUC")
ax.set_title("全局 AUC vs 学习者内 AUC\n浅色=全局，深色=学习者内（真正关心的指标）", fontsize=10.5)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor="#8fb4d0", edgecolor="#555", label="全局 AUC"),
                   Patch(facecolor="#2f5d8a", edgecolor="#222", label="学习者内 AUC"),
                   Patch(facecolor="#b4472e", edgecolor="#222", label="静态特征（含学习者基线）")],
          fontsize=7.6, loc="upper left")
ax.grid(axis="y", alpha=0.25)

ax.annotate("全局最高，\n学习者内等于抛硬币",
            xy=(0 + w / 2, rows[0]["wauc"]), xytext=(0.55, 0.63),
            fontsize=8.5, color="#b4472e",
            arrowprops=dict(arrowstyle="->", color="#b4472e", lw=1.2))

# ---- 右：提升路径（瀑布：每段从上一状态起算，不夸大单步贡献）
ax = axes[1]
base_w = rows[0]["wauc"]
final_row = max(rows, key=lambda r: r["wauc"])
steps = [
    ("换序列单元\n1.66 → 82.6", 0.5555),
    ("skill 用 item\n62 → 1.8 万", 0.5983),
    ("放大规模\n2.4 万 → 4 万序列", final_row["wauc"]),
]
prev = base_w
for i, (name, val) in enumerate(steps):
    y = len(steps) - 1 - i
    ax.barh(y, val - prev, left=prev, height=0.52, color="#2f5d8a", alpha=0.85)
    ax.plot([val], [y], marker="o", ms=7, color="#b4472e", zorder=3)
    ax.text(val + 0.004, y, f"{val:.3f}", va="center", fontsize=9.5)
    ax.text(prev - 0.004, y, name, va="center", ha="right", fontsize=8.2)
    prev = val
ax.axvline(base_w, color="#888", ls="--", lw=1.2)
ax.set_yticks([])
ax.set_xlim(base_w - 0.075, final_row["wauc"] + 0.035)
ax.set_xlabel("学习者内 AUC")
ax.set_title(f"三步把学习者内 AUC 从 {base_w:.3f} 推到 {final_row['wauc']:.3f}（每段为增量）",
             fontsize=10.5)
ax.grid(axis="x", alpha=0.25)

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=160, bbox_inches="tight", facecolor="white")
print(f"[saved] {OUT.relative_to(ROOT)}")
print("\n数据：")
for r in rows:
    print(f"  {r['label'].replace(chr(10), ' '):40s} AUC={r['auc']:.4f}  学习者内={r['wauc']:.4f}")
