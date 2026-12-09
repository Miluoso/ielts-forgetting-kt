"""熟练度的边际收益：多练一次能换来多少保留率。

背景（脚本 14 的结论）：
    间隔的剔除损失 0.0010，类型的剔除损失 -0.0004（负贡献），
    熟练度的剔除损失 0.1410。三个因素里只有熟练度是杠杆。

那么下一个问题就必须是：熟练度的收益曲线长什么样？
    - 练到第几次开始收益递减？
    - 同一个间隔下，多练一次值多少个百分点？
    - 要到 90% 保留率，需要练几次？

做法：
    把间隔和复习次数同时分箱，算出 (间隔, 次数) → 保留率 的二维表。
    行是间隔档，列是复习次数，每格给出保留率与样本量。
    再沿次数方向做差分，得到"每多练一次的边际增益"。

    注意：这张表是描述性的，不是因果的。练得多的词本身可能是学习者觉得难、
    反复练的词，存在选择偏差。所以结论写成"同间隔条件下，练得多的词保留率更高"，
    不写成"多练就一定能提高保留率"。要接近因果需要随机对照实验，本数据做不到。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))

import numpy as np
import pandas as pd

TRAIN = ROOT / "data" / "processed" / "train_duolingo.parquet"
OUT_JSON = ROOT / "results" / "mastery_curve.json"
OUT_FIG = ROOT / "figures" / "mastery_marginal_gain.png"

# 间隔档：标签取区间代表值，方便前端插值
GAP_BINS = [
    ("1-3天", 1, 3),
    ("3-7天", 3, 7),
    ("7-14天", 7, 14),
    ("14-30天", 14, 30),
    ("30-90天", 30, 90),
    ("90-365天", 90, 365),
]
# 复习次数档：单值分箱，看清前几次的陡峭段
SEEN_BINS = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 7), (8, 10), (11, 15), (16, 25), (26, 60)]
MIN_N = 500


def main() -> None:
    print("[1/3] 载入 ...")
    df = pd.read_parquet(TRAIN, columns=["gap_days", "outcome", "history_seen", "learning_language"])
    df = df[(df["gap_days"] > 0) & (df["gap_days"] < 400)]
    print(f"    {len(df):,} 条")

    print("[2/3] 构造 间隔 × 复习次数 二维表 ...")
    grid = []
    for gname, glo, ghi in GAP_BINS:
        gmask = (df["gap_days"] >= glo) & (df["gap_days"] < ghi)
        row = {"gap_bin": gname, "gap_mid": round((glo * max(ghi, glo + 1)) ** 0.5, 1), "cells": []}
        prev_r = None
        for slo, shi in SEEN_BINS:
            m = gmask & (df["history_seen"] >= slo) & (df["history_seen"] <= shi)
            n = int(m.sum())
            if n < MIN_N:
                continue
            r = float(df.loc[m, "outcome"].mean())
            cell = {
                "seen_label": f"{slo}" if slo == shi else f"{slo}-{shi}",
                "seen_mid": (slo + shi) / 2,
                "n": n,
                "R": round(r, 4),
                "gain_vs_prev": round(r - prev_r, 4) if prev_r is not None else None,
            }
            row["cells"].append(cell)
            prev_r = r
        if row["cells"]:
            grid.append(row)
            cells = row["cells"]
            print(f"    {gname:9s} " + "  ".join(f"{c['seen_label']}:{c['R']:.3f}" for c in cells))

    # ---- 每个间隔档：达到 90% / 85% 需要多少次复习
    print("\n    达到目标保留率所需的复习次数（在给定间隔下）：")
    required = []
    for row in grid:
        entry = {"gap_bin": row["gap_bin"], "gap_mid": row["gap_mid"]}
        for target in (0.90, 0.85):
            hit = next((c["seen_label"] for c in row["cells"] if c["R"] >= target), None)
            entry[f"seen_for_{int(target * 100)}"] = hit
        required.append(entry)
        print(f"      {row['gap_bin']:9s} 到90%={entry['seen_for_90'] or '未达到':>6s}  "
              f"到85%={entry['seen_for_85'] or '未达到':>6s}")

    # ---- 边际增益：每多练一次换来多少个百分点
    print("\n    边际增益（同一间隔档，多练一档带来的保留率变化）：")
    gains = []
    for row in grid:
        for c in row["cells"]:
            if c["gain_vs_prev"] is not None:
                gains.append({
                    "gap_bin": row["gap_bin"],
                    "seen_label": c["seen_label"],
                    "gain_pp": round(c["gain_vs_prev"] * 100, 2),
                    "R": c["R"],
                })
    for g in gains:
        if float(g["seen_label"].split("-")[0]) <= 5:
            print(f"      {g['gap_bin']:9s} 练到 {g['seen_label']:>5s} 次  {g['gain_pp']:+.2f}pp  (R={g['R']:.3f})")

    # ---- 曲线形状：前 5 次累计增益 vs 之后
    early, late = [], []
    for row in grid:
        cells = [c for c in row["cells"] if c["gain_vs_prev"] is not None]
        for c in cells:
            (early if float(c["seen_label"].split("-")[0]) <= 5 else late).append(c["gain_vs_prev"])
    early_mean = float(np.mean(early)) * 100 if early else None
    late_mean = float(np.mean(late)) * 100 if late else None
    print(f"\n    前 5 次平均每次增益 {early_mean:+.2f}pp；第 6 次之后平均 {late_mean:+.2f}pp")
    if early_mean and late_mean is not None:
        print(f"    陡峭段是平缓段的 {abs(early_mean / late_mean):.1f} 倍")

    # ---- 作图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    cmap = plt.get_cmap("plasma")

    ax = axes[0]
    for i, row in enumerate(grid):
        xs = [c["seen_mid"] for c in row["cells"]]
        ys = [c["R"] for c in row["cells"]]
        ax.plot(xs, ys, marker="o", ms=3.4, lw=1.8, color=cmap(i / max(len(grid) - 1, 1)), label=row["gap_bin"])
    ax.set_xlabel("该知识点的累计复习次数（对数刻度）")
    ax.set_ylabel("保留率")
    ax.set_xscale("log")
    ax.set_title("复习次数 → 保留率\n每条线是一个间隔档（间隔固定时，练得越多保留率越高）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, title="距上次复习", title_fontsize=8)

    ax = axes[1]
    labels = []
    vals = []
    for g in gains:
        try:
            k = float(g["seen_label"].split("-")[0])
        except ValueError:
            continue
        if k <= 8:
            labels.append(f"{g['gap_bin']}\n第{k}次")
            vals.append(g["gain_pp"])
    colors = ["#b4472e" if v > 0 else "#2f5d8a" for v in vals]
    ax.bar(range(len(vals)), vals, color=colors, width=0.72)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=5.6, rotation=90)
    ax.axhline(0, color="#444", lw=1)
    ax.set_ylabel("多练这一次带来的保留率变化（百分点）")
    ax.set_title("边际增益：前几次最陡，之后迅速变平")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=160, bbox_inches="tight", facecolor="white")

    out = {
        "question": "多练一次值多少保留率？练到第几次开始不划算？",
        "caveat": "描述性关系，非因果。练得多的词本身可能是学习者觉得难、反复练的词，存在选择偏差。"
                  "要接近因果需要随机对照，本数据做不到。",
        "n_events": int(len(df)),
        "grid": grid,
        "required_reviews": required,
        "marginal_gains": gains,
        "early_gain_pp": round(early_mean, 3) if early_mean is not None else None,
        "late_gain_pp": round(late_mean, 3) if late_mean is not None else None,
        "steep_vs_flat_ratio": round(abs(early_mean / late_mean), 2) if early_mean and late_mean else None,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT_JSON.relative_to(ROOT)}  ({OUT_JSON.stat().st_size:,} 字节)")
    print(f"[saved] {OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
