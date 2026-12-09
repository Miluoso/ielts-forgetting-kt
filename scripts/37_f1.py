"""模型评估的补齐项：F1（设计表 5.6 要求 AUC + F1）。

为什么单独做：
    F1 依赖阈值，而这份数据正例率 91%，固定 0.5 阈值下 F1 会虚高（把所有样本判成正例就能拿 0.95）。
    所以这里做两件事：
        1. 报最优阈值下的 F1（阈值在验证集上选，不在测试集上调）
        2. 同时报「把全部判成正例」这条基线的 F1，让读者看清这个指标在这份数据上能说明什么

产出：results/akt_f1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, average_precision_score

from akt_model import (
    AKT, GAP_EDGES, TEST, TRAIN, attach_hist_rate, attach_skill,
    build_skill_map, load_split, predict, to_sequences,
)

OUT = ROOT / "results" / "akt_f1.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="models/akt_duolingo_final.pt")
    ap.add_argument("--max-len", type=int, default=150)
    args = ap.parse_args()

    print("[1/4] 载入 ...")
    tr = load_split(TRAIN)
    te = load_split(TEST)
    smap, n_skills = build_skill_map(tr, "item")
    freq = tr["item_id"].value_counts()
    tr = attach_skill(tr, freq, smap, "item")
    te = attach_skill(te, freq, smap, "item")
    tr = attach_hist_rate(tr)
    te = attach_hist_rate(te)
    n_gap, n_hist = len(GAP_EDGES), 6

    # 阈值必须在验证侧选：从训练集切一部分学习者出来，不碰测试集
    users = tr["user_id"].unique()
    rng = np.random.default_rng(5)
    val_users = set(rng.choice(users, int(len(users) * 0.15), replace=False))
    val = tr[tr["user_id"].isin(val_users)]
    test = te

    print("[2/4] 切序列 ...")
    val_seqs = to_sequences(val, args.max_len, args.max_len, 10)
    test_seqs = to_sequences(test, args.max_len, args.max_len, 10)
    if len(val_seqs) > 6000:
        val_seqs = [val_seqs[i] for i in rng.choice(len(val_seqs), 6000, replace=False)]
    if len(test_seqs) > 12000:
        test_seqs = [test_seqs[i] for i in rng.choice(len(test_seqs), 12000, replace=False)]
    print(f"    验证 {len(val_seqs):,} 条 / 测试 {len(test_seqs):,} 条")

    print("[3/4] 预测 ...")
    model = AKT(n_skills, n_gap, n_hist=n_hist, d=64, use_gap=True, use_hist=True,
                use_cat=False)
    model.load_state_dict(torch.load(ROOT / args.model, map_location="cpu", weights_only=True))
    model.eval()
    device = torch.device("cpu")
    yv, pv, _, _ = predict(model, val_seqs, n_skills, n_gap, device, n_hist=n_hist)
    yt, pt, _, _ = predict(model, test_seqs, n_skills, n_gap, device, n_hist=n_hist)

    # 在验证集上扫阈值，取 F1 最高
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.99, 95):
        f = f1_score(yv, (pv >= t).astype(int), zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, float(t)

    print("[4/4] 汇总 ...")
    pred = (pt >= best_t).astype(int)
    f1 = f1_score(yt, pred, zero_division=0)
    prec = precision_score(yt, pred, zero_division=0)
    rec = recall_score(yt, pred, zero_division=0)
    # 基线：全部判为正例
    base_f1 = f1_score(yt, np.ones_like(yt), zero_division=0)
    auc = roc_auc_score(yt, pt)
    ap_score = average_precision_score(yt, pt)

    print(f"    测试集正例率 {yt.mean():.4f}")
    print(f"    阈值（验证集选出）{best_t:.2f}")
    print(f"    F1 {f1:.4f}  Precision {prec:.4f}  Recall {rec:.4f}")
    print(f"    基线「全判正例」F1 {base_f1:.4f}")
    print(f"    AUC {auc:.4f}   PR-AUC {ap_score:.4f}")

    out = {
        "model": args.model,
        "threshold_from_val": round(best_t, 3),
        "test_positive_rate": round(float(yt.mean()), 4),
        "f1": round(float(f1), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "baseline_all_positive_f1": round(float(base_f1), 4),
        "auc": round(float(auc), 4),
        "pr_auc": round(float(ap_score), 4),
        "n_val": int(len(yv)), "n_test": int(len(yt)),
        "note": ("F1 在正例率 91% 的数据上参考价值有限：全部判成正例就能拿到 "
                 f"{base_f1:.3f}。因此主指标仍用 AUC 与学习者内 AUC，F1 只作为阈值层面的补充。"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
