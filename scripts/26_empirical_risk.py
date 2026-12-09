"""按语法类别统计「经验复发率」——不依赖模型，直接用真实数据算频率。

为什么需要这张表：
    模型对短序列会低估（长度 2 的构造序列输 0.59，长度 40 输 0.945），
    而真实台账往往只有几次记录。所以「复发概率」这个绝对值不能直接信模型。
    但真实数据里可以统计出：
        给定「这个技能练过几次」和「历史正确率多少」，下一次答错的频率是多少。
    这是条件频率，样本量大时可靠，且不需要任何模型假设。

用法分工：
    经验表 → 给「风险有多高」的绝对值
    模型   → 给「同类之间谁更该先练」的排序（学习者内 AUC 0.6062）

产出：results/empirical_risk_by_type.json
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

from akt_model import TEST, TRAIN, attach_skill, build_skill_map, load_split

OUT = ROOT / "results" / "empirical_risk_by_type.json"
MIN_N = 300          # 单元格最少样本，低于此不报
CAT_ZH = {
    "noun": "名词", "verb_tense": "动词时态", "determiner": "冠词/限定词",
    "pronoun": "代词", "adjective": "形容词", "modal_aux": "情态助动词",
    "adverb": "副词", "preposition": "介词", "conjunction": "连接词",
    "verb_form": "非谓语", "prep_article_contract": "介词冠词缩合",
    "numeral": "数词", "multiword": "多词短语", "other": "其他",
}
CNT_BINS = [0, 2, 4, 6, 10, 20, 10**9]
CNT_LABELS = ["1-2", "3-4", "5-6", "7-10", "11-20", ">20"]
RATE_BINS = [-0.01, 0.2, 0.4, 0.6, 0.8, 1.0]
RATE_LABELS = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]


def main() -> None:
    print("[1/3] 载入（训练+测试都用上，只做描述统计，不做预测，因此不存在泄漏问题）...")
    tr = load_split(TRAIN)
    te = load_split(TEST)
    df = pd.concat([tr, te], ignore_index=True)
    df = df.sort_values(["user_id", "t_days"], kind="mergesort")
    print(f"    {len(df):,} 条事件 / {df['user_id'].nunique():,} 学习者")

    print("[2/3] 计算每个位置的历史状态 ...")
    g = df.groupby(["user_id", "item_id"], sort=False)
    df["seen_before"] = g.cumcount()
    df["ok_before"] = g["outcome"].cumsum() - df["outcome"]
    df["rate_before"] = np.where(df["seen_before"] > 0,
                                 df["ok_before"] / np.maximum(df["seen_before"], 1), np.nan)
    sub = df.dropna(subset=["rate_before"]).copy()
    sub["cnt_bin"] = pd.cut(sub["seen_before"], bins=CNT_BINS, labels=CNT_LABELS)
    sub["rate_bin"] = pd.cut(sub["rate_before"], bins=RATE_BINS, labels=RATE_LABELS)
    print(f"    有历史的位置 {len(sub):,}")

    print("[3/3] 按类别汇总 ...")
    out = {"cnt_bins": CNT_LABELS, "rate_bins": RATE_LABELS, "min_n": MIN_N, "types": {}}
    for cat, gc in sub.groupby("category"):
        if len(gc) < 20000:
            continue
        grid = []
        for c in CNT_LABELS:
            row = []
            for r in RATE_LABELS:
                m = (gc["cnt_bin"] == c) & (gc["rate_bin"] == r)
                n = int(m.sum())
                if n < MIN_N:
                    row.append(None)
                else:
                    row.append({
                        "forget": round(float(1 - gc.loc[m, "outcome"].mean()), 4),
                        "n": n,
                    })
            grid.append(row)
        if any(any(cell for cell in row) for row in grid):
            out["types"][str(cat)] = {"name_zh": CAT_ZH.get(str(cat), str(cat)), "risk": grid}

    # 打印主要类别的表，方便核对
    print(f"\n    经验遗忘率（横轴：历史正确率，纵轴：已练次数）")
    for cat in ["determiner", "verb_tense", "preposition", "conjunction", "adverb"]:
        if cat not in out["types"]:
            continue
        print(f"\n    {CAT_ZH.get(cat, cat)}")
        print(f"      {'次数':>6s}" + "".join(f"{r:>10s}" for r in RATE_LABELS))
        for i, c in enumerate(CNT_LABELS):
            cells = out["types"][cat]["risk"][i]
            line = f"      {c:>6s}"
            for cell in cells:
                line += f"{cell['forget']:>10.3f}" if cell else f"{'—':>10s}"
            print(line)

    out["note"] = ("每个格子是「在该类别、该练习次数、该历史正确率条件下，"
                   "下一次复习答错的频率」。只做描述统计，不涉及模型。"
                   "样本低于 min_n 的格子留空。")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}  ({OUT.stat().st_size:,} 字节)")


if __name__ == "__main__":
    main()
