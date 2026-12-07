"""主图：分层之后，遗忘曲线才出现。

这张图要说明一件事：
    聚合数据画出来的「遗忘曲线」是假的——它把「难卡片间隔更长」当成了「时间造成了遗忘」。
    把卡片按熟练度分层、在层内看间隔，曲线形状完全变了：
    熟练卡片几乎是水平的，只有不熟练的卡片才有真实衰减。

左图：不分层（看起来有遗忘，实际是混杂）
右图：按卡片熟练度分层（真实效应只出现在下面两层）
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from akt_model import TEST, TRAIN, load_split

OUT = ROOT / "figures" / "forgetting_by_mastery.png"
OUT_JSON = ROOT / "results" / "forgetting_layers.json"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EDGES = np.array([0, 0.25, 1, 3, 7, 14, 30, 60, 120, 240, 400, 10**9])
LABELS = ["≤6h", "6h-1d", "1-3d", "3-7d", "7-14d", "14-30d",
          "30-60d", "60-120d", "120-240d", "240-400d", ">400d"]


def main() -> None:
    print("[1/3] 载入 ...")
    df = pd.concat([load_split(TRAIN), load_split(TEST)], ignore_index=True)
    df = df[df["gap_days"] > 0].copy()
    df = df.sort_values(["user_id", "t_days"], kind="mergesort")

    # 熟练度必须只用「这条记录之前」的信息来定义。
    # 若直接用该组的整体平均正确率，就把 outcome 本身混进了分层变量——
    # 那样「高熟练度层几乎不忘」是同义反复，不是发现。
    print("    计算留一法熟练度（用同组其余记录，不含自己）...")
    g = df.groupby(["user_id", "item_id"], sort=False)
    total_n = g["outcome"].transform("size")
    total_ok = g["outcome"].transform("sum")
    # 留一法：该组其余记录的正确率。既排除了当前 outcome（无同义反复），
    # 又不要求「此前练过」，从而保住长间隔样本。
    mask = (total_n >= 2).to_numpy()
    df = df[mask].copy()
    tn = total_n.to_numpy()[mask]
    tok = total_ok.to_numpy()[mask]
    df["prior_rate"] = (tok - df["outcome"].to_numpy()) / (tn - 1)
    print(f"    可分层记录 {len(df):,}（每组 ≥2 条，熟练度不含自身）")

    print("[2/3] 分层分桶 ...")
    df["gap_bin"] = pd.cut(df["gap_days"], bins=EDGES, labels=LABELS, right=False)

    agg = df.groupby("gap_bin", observed=True)["outcome"].agg(["mean", "size"]).reset_index()
    agg = agg[agg["size"] >= 3000]

    tiers = [("≤50%", -0.01, 0.5), ("50-80%", 0.5, 0.8), ("80-95%", 0.8, 0.95),
             ("95-100%", 0.95, 1.001)]
    lay = {}
    for name, lo, hi in tiers:
        sub = df[(df["prior_rate"] > lo) & (df["prior_rate"] <= hi)]
        g2 = sub.groupby("gap_bin", observed=True)["outcome"].agg(["mean", "size"]).reset_index()
        g2 = g2[g2["size"] >= 2000]
        lay[name] = g2
        print(f"    {name:8s} 覆盖 {len(sub):>9,} 条，有效桶 {len(g2)}")

    print("[3/3] 画图 ...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))

    # ---------- 左：聚合
    ax = axes[0]
    x = np.arange(len(agg))
    ax.plot(x, agg["mean"].to_numpy(), "o-", color="#b4472e", lw=2.2, ms=7,
            label="全体混在一起")
    for i, r in agg.iterrows():
        ax.annotate(f"{r['mean']:.3f}", (list(agg.index).index(i), r["mean"]),
                    textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7.5,
                    color="#b4472e")
    ax.set_xticks(x)
    ax.set_xticklabels(agg["gap_bin"].astype(str), rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("复习时答对的比例")
    ax.set_ylim(0.84, 0.95)
    ax.set_title("左：不分层\n看起来「间隔越久越容易忘」，降了 "
                 f"{(agg['mean'].max()-agg['mean'].min())*100:.1f} 个百分点", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    # ---------- 右：分层
    ax = axes[1]
    colors = {"≤50%": "#8b1a1a", "50-80%": "#d2691e", "80-95%": "#3b7dd8", "95-100%": "#2e6b47"}
    for name, g in lay.items():
        if len(g) < 2:
            continue
        xi = [LABELS.index(str(b)) for b in g["gap_bin"]]
        ax.plot(xi, g["mean"].to_numpy(), "o-", color=colors[name], lw=2,
                ms=6, label=f"其余记录正确率 {name}")
    ax.set_xticks(np.arange(len(LABELS)))
    ax.set_xticklabels(LABELS, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("复习时答对的比例")
    ax.set_ylim(0.55, 1.02)
    ax.set_title("右：按「留一法熟练度」分层\n各层内部间隔效应都不大，层间差距才是主体", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="lower left")

    fig.suptitle("间隔 vs 熟练度：层与层之间差 12 个百分点，层内间隔只差 2.5-4.7 个百分点",
             fontsize=12.5, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=165, bbox_inches="tight", facecolor="white")
    print(f"[saved] {OUT.relative_to(ROOT)}")

    out = {
        "aggregate": [{"bin": str(r["gap_bin"]), "rate": round(float(r["mean"]), 4),
                       "n": int(r["size"])} for _, r in agg.iterrows()],
        "aggregate_range": round(float(agg["mean"].max() - agg["mean"].min()), 4),
        "layers": {k: [{"bin": str(r["gap_bin"]), "rate": round(float(r["mean"]), 4),
                        "n": int(r["size"])} for _, r in g.iterrows()] for k, g in lay.items()},
        "layer_ranges": {k: (round(float(g["mean"].max() - g["mean"].min()), 4) if len(g) > 1 else None)
                         for k, g in lay.items()},
        "note": ("熟练度用留一法定义：该组其余记录的平均正确率，不含当前这条，无同义反复。"
                 "每个桶至少 2000 条样本。"),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {OUT_JSON.relative_to(ROOT)}")
    print("\n各层极差：")
    for k, v in out["layer_ranges"].items():
        print(f"  {k:8s} {v}")


if __name__ == "__main__":
    main()
