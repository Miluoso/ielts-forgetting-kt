"""检查模型的概率校准：输出的 P(答对) 是否与实际正确率对得上。

为什么必须查：
    网格里算出来的复发风险是 0.6–0.8，但这份数据的真实遗忘率只有 8%。
    如果模型的平均输出远低于真实正例率，说明它「排序准但概率不能直接当概率用」——
    AUC 仍然有效，但「风险 0.71」这种话不能说。

检查方式：
    1. 整体：mean(pred) vs 实际正例率
    2. 分箱校准表：把预测值分 10 档，看每档的实际正确率
    3. 单条序列：拿网格里的构造序列，看模型输出，并和「该 skill 在真实数据里的正确率」比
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
import torch

from akt_model import (
    AKT, GAP_EDGES, TEST, TRAIN, attach_hist_rate, attach_skill,
    build_skill_map, load_split, predict, to_sequences,
)

OUT = ROOT / "results" / "calibration_check.json"
MODEL = ROOT / "models" / "akt_duolingo_final.pt"


def main() -> None:
    print("[1/3] 载入 ...")
    tr = load_split(TRAIN)
    te = load_split(TEST)
    smap, n_skills = build_skill_map(tr, "item")
    freq = tr["item_id"].value_counts()
    tr = attach_skill(tr, freq, smap, "item")
    te = attach_skill(te, freq, smap, "item")
    tr = attach_hist_rate(tr, unknown_skill_id=n_skills)
    te = attach_hist_rate(te, unknown_skill_id=n_skills)
    n_gap, n_hist = len(GAP_EDGES), 6

    te_seqs = to_sequences(te, 150, 75, 10)
    rng = np.random.default_rng(7)
    if len(te_seqs) > 8000:
        te_seqs = [te_seqs[i] for i in rng.choice(len(te_seqs), 8000, replace=False)]

    print("[2/3] 前向 ...")
    model = AKT(n_skills, n_gap, n_hist=n_hist, d=64, use_gap=True, use_hist=True)
    model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    model.eval()
    y, p, users, skills = predict(model, te_seqs, n_skills, n_gap,
                                  torch.device("cpu"), n_hist=n_hist)

    print(f"\n    实际正例率（答对占比）: {y.mean():.4f}")
    print(f"    模型平均输出 P(答对)   : {p.mean():.4f}")
    print(f"    差值                   : {p.mean() - y.mean():+.4f}")

    print("\n[3/3] 分箱校准表：")
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
    print(f"    {'预测区间':>12s}{'样本数':>10s}{'平均预测':>10s}{'实际正确率':>12s}")
    table = []
    for b in range(10):
        m = idx == b
        if m.sum() < 100:
            continue
        row = {"bin": f"{bins[b]:.1f}-{bins[b+1]:.1f}", "n": int(m.sum()),
               "pred": round(float(p[m].mean()), 4), "actual": round(float(y[m].mean()), 4)}
        table.append(row)
        print(f"    {row['bin']:>12s}{row['n']:>10,}{row['pred']:>10.4f}{row['actual']:>12.4f}")

    # 排序是否单调：校准好不好，看「预测高的档实际也高」
    monotone = all(table[i]["actual"] <= table[i + 1]["actual"] + 0.01
                   for i in range(len(table) - 1)) if len(table) > 1 else False
    print(f"\n    各档实际正确率是否随预测递增: {'是' if monotone else '否'}")

    out = {
        "actual_positive_rate": round(float(y.mean()), 4),
        "mean_prediction": round(float(p.mean()), 4),
        "bias": round(float(p.mean() - y.mean()), 4),
        "calibration_table": table,
        "monotone": bool(monotone),
        "n_samples": int(len(y)),
        "conclusion": (
            "若 mean_prediction 明显低于 actual_positive_rate，说明模型排序可用但概率偏低，"
            "对外不能直接把 1-p 当「复发概率」，需要先做校准（如 isotonic / Platt）。"
        ),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
