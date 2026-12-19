"""诊断：网格里的假想序列，会不会是分布外的垃圾输入。

线索：
    模型在真实测试集上校准良好（预测 0.9182 vs 实际 0.9144，各档单调），
    但用「构造序列」算出来的复发风险是 0.6–0.8，与真实遗忘率 8% 差了一个数量级。
    说明模型对构造输入的反应和真实输入不一样。

三个可疑点：
    1. 长度：训练时 min_len=10，构造序列最短只有 2
    2. 同质：构造序列里 skill 全相同，真实序列里 skill 是混合的
    3. 间隔：构造序列 gap 全固定 6 天

本脚本逐个拆开测，看哪个是主因。同时给出「经验风险」作为对照基准——
直接从真实测试集统计「给定次数和正确率，下一次真的会答错多少」，不依赖模型。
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
    build_skill_map, gap_bucket, load_split, make_batch, to_sequences,
)

OUT = ROOT / "results" / "grid_diagnosis.json"
MODEL = ROOT / "models" / "akt_duolingo_final.pt"


def predict_one(model, seq, n_skills, n_gap, n_hist, device):
    skill, prev, gap, hist, cat, correct, mask = make_batch([seq], n_skills, n_gap, device, n_hist)
    with torch.no_grad():
        p = torch.sigmoid(model(skill, prev, gap, hist))[0, -1].item()
    return float(p)


def main() -> None:
    tr = load_split(TRAIN)
    te = load_split(TEST)
    smap, n_skills = build_skill_map(tr, "item")
    freq = tr["item_id"].value_counts()
    tr = attach_skill(tr, freq, smap, "item")
    te = attach_skill(te, freq, smap, "item")
    tr = attach_hist_rate(tr, unknown_skill_id=n_skills)
    te = attach_hist_rate(te, unknown_skill_id=n_skills)
    n_gap, n_hist = len(GAP_EDGES), 6
    device = torch.device("cpu")

    model = AKT(n_skills, n_gap, n_hist=n_hist, d=64, use_gap=True, use_hist=True)
    model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    model.eval()

    # 找一个训练集里高频的 item 作为测试 skill
    top_item = tr["item_id"].value_counts().index[0]
    sid = smap[top_item]
    real_rate = float(tr.loc[tr["item_id"] == top_item, "outcome"].mean())
    print(f"[基准] skill={top_item[:12]}… 真实正确率 {real_rate:.4f}\n")

    def make(skill_ids, correct, gaps):
        n = len(skill_ids)
        correct = np.asarray(correct, dtype=np.int64)
        gaps = np.asarray(gaps, dtype=np.float64)
        hist = np.zeros(n, dtype=np.int64)
        seen = ok = 0
        for i in range(n):
            if seen > 0:
                hist[i] = min(int(np.floor((ok / seen) * 5)) + 1, 5)
            seen += 1
            ok += int(correct[i])
        return {"skill": np.asarray(skill_ids, dtype=np.int64), "correct": correct,
                "gap": gap_bucket(gaps), "hist": hist, "user": "probe"}

    print("[实验 1] 长度效应：全对、同质 skill")
    for n in [2, 4, 6, 10, 14, 20, 40]:
        seq = make([sid] * n, [1] * n, [0] + [6] * (n - 1))
        print(f"    n={n:>3d}  P(答对)={predict_one(model, seq, n_skills, n_gap, n_hist, device):.4f}")

    print("\n[实验 2] 同质性：长度固定 14，最后全对，但前面的 skill 混合")
    others = [smap[i] for i in tr["item_id"].value_counts().index[1:14]]
    mixed = [others[i % len(others)] for i in range(13)] + [sid]
    seq = make(mixed, [1] * 14, [0] + [6] * 13)
    print(f"    混合 skill     P(答对)={predict_one(model, seq, n_skills, n_gap, n_hist, device):.4f}")
    seq = make([sid] * 14, [1] * 14, [0] + [6] * 13)
    print(f"    全同 skill     P(答对)={predict_one(model, seq, n_skills, n_gap, n_hist, device):.4f}")

    print("\n[实验 3] 间隔效应：长度 14，全同 skill，全对")
    for g in [1, 3, 7, 30, 180]:
        seq = make([sid] * 14, [1] * 14, [0] + [g] * 13)
        print(f"    gap={g:>4d}天     P(答对)={predict_one(model, seq, n_skills, n_gap, n_hist, device):.4f}")

    print("\n[实验 4] 真实序列对照：从测试集抽真实序列，看平均预测")
    te_seqs = to_sequences(te, 150, 75, 10)
    rng = np.random.default_rng(7)
    sample = [te_seqs[i] for i in rng.choice(len(te_seqs), min(3000, len(te_seqs)), replace=False)]
    from akt_model import predict as batch_predict
    y, p, users, skills = batch_predict(model, sample, n_skills, n_gap, device, n_hist=n_hist)
    print(f"    真实序列平均预测 {p.mean():.4f}  实际 {y.mean():.4f}")

    print("\n[实验 5] 经验风险基准：直接从真实数据统计「下次会不会错」")
    # 用测试集：按 (skill 已练次数档, 历史正确率档) 分组，看下一次的真实正确率
    te = te.sort_values(["user_id", "t_days"], kind="mergesort")
    g = te.groupby(["user_id", "skill_id"], sort=False)
    te["seen_before"] = g.cumcount()
    te["prev_ok"] = g["outcome"].cumsum() - te["outcome"]
    te["rate_before"] = np.where(te["seen_before"] > 0,
                                 te["prev_ok"] / np.maximum(te["seen_before"], 1), np.nan)
    sub = te.dropna(subset=["rate_before"])
    sub = sub[(sub["seen_before"] >= 1)]
    sub["cnt_bin"] = pd.cut(sub["seen_before"], bins=[0, 2, 4, 6, 8, 10, 20, 10**9],
                            labels=["1-2", "3-4", "5-6", "7-8", "9-10", "11-20", ">20"])
    sub["rate_bin"] = pd.cut(sub["rate_before"], bins=[-0.01, 0.2, 0.4, 0.6, 0.8, 1.0],
                             labels=["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"])
    tab = sub.groupby(["cnt_bin", "rate_bin"], observed=True)["outcome"].agg(["mean", "size"])
    tab = tab[tab["size"] >= 200]
    print(f"    {'已练次数':>10s}{'历史正确率':>12s}{'下次实际正确率':>14s}{'遗忘率':>9s}{'样本':>9s}")
    exp_rows = []
    for (c, r), row in tab.iterrows():
        exp_rows.append({"count_bin": str(c), "rate_bin": str(r),
                         "next_correct": round(float(row["mean"]), 4),
                         "forget": round(1 - float(row["mean"]), 4), "n": int(row["size"])})
        print(f"    {str(c):>10s}{str(r):>12s}{row['mean']:>14.4f}{1-row['mean']:>9.4f}{int(row['size']):>9,}")

    out = {
        "finding": "构造序列与真实序列的模型反应不同，需判断是长度、同质性还是间隔造成",
        "empirical_table": exp_rows,
        "note": "经验表不依赖模型，是真实数据里「给定历史状态，下一次答错的频率」",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
