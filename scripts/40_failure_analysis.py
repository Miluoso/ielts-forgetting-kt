"""三张失败分析表 —— 设计表 5.12.4「工业界的三记警钟」。

Khan Academy 用 50 万学生、1 亿+次交互评估 LSTM 与 SAKT，结论是：全局 AUC 漂亮，
但对新学生（冷启动）、识别答错、题目顺序扰动都明显失灵。
设计表要求作品①把这三种失灵单独列出来，而不是只报一个总 AUC。

三张表：
    ① 冷启动  按学习者在训练集里的历史长度分层，看各层 AUC 怎么掉
    ② 答错召回 在 y=0（真的忘了）这个少数类上的 precision / recall
    ③ 顺序扰动 打乱序列内部顺序后 AUC 掉多少——掉得多说明模型真的在用顺序信息

产出：results/failure_analysis.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, precision_score, recall_score

from akt_model import (
    AKT, GAP_EDGES, TEST, TRAIN, attach_hist_rate, attach_skill,
    build_skill_map, load_split, predict, to_sequences, within_user_auc,
)

OUT = ROOT / "results" / "failure_analysis.json"
MAX_LEN = 100


def main() -> None:
    print("[1/5] 载入 ...")
    tr = load_split(TRAIN)
    te = load_split(TEST)
    smap, n_skills = build_skill_map(tr, "item")
    freq = tr["item_id"].value_counts()
    tr = attach_skill(tr, freq, smap, "item")
    te = attach_skill(te, freq, smap, "item")
    tr = attach_hist_rate(tr, unknown_skill_id=n_skills)
    te = attach_hist_rate(te, unknown_skill_id=n_skills)
    n_gap, n_hist = len(GAP_EDGES), 6

    model = AKT(n_skills, n_gap, n_hist=n_hist, d=64, use_gap=True, use_hist=True,
                use_cat=False)
    model.load_state_dict(torch.load(ROOT / "models" / "akt_duolingo_final.pt",
                                     map_location="cpu", weights_only=True))
    model.eval()
    device = torch.device("cpu")

    print("[2/5] 切序列 ...")
    rng = np.random.default_rng(7)
    seqs = to_sequences(te, MAX_LEN, MAX_LEN, 10)
    if len(seqs) > 15000:
        seqs = [seqs[i] for i in rng.choice(len(seqs), 15000, replace=False)]
    y, p, uid, _ = predict(model, seqs, n_skills, n_gap, device, n_hist=n_hist)
    base_auc = float(roc_auc_score(y, p))
    print(f"    {len(seqs):,} 条序列，整体 AUC {base_auc:.4f}")

    out = {"model": "akt_duolingo_final.pt", "n_seqs": len(seqs),
           "overall": {"auc": round(base_auc, 4),
                       "within_user_auc": round(float(within_user_auc(y, p, uid)[0]), 4)}}

    # ---------- 表 ① 冷启动 ----------
    print("[3/5] 表 ① 冷启动 ...")
    # 注意：切分是按 user_id 做的，所以测试集的每一个学习者在训练集里都没有任何记录——
    # 整体 AUC 本身就已经是"全新学习者"上的成绩。这里再按活跃度细分，
    # 看低频学习者在多大程度上更差。若按"训练集历史次数"分层会全部落进 0 档，那是切分方式决定的，不是模型问题。
    te_counts = te.groupby("user_id").size().to_dict()
    act = np.array([te_counts.get(str(u), 0) for u in uid])
    tiers = [(0, 30, "低频（测试集内 <30 次）"),
             (30, 100, "中频（30–100 次）"),
             (100, 300, "高频（100–300 次）"),
             (300, 10**9, "超高频（>300 次）")]
    cold = []
    for lo, hi, label in tiers:
        m = (act >= lo) & (act < hi)
        if m.sum() < 30 or len(np.unique(y[m])) < 2:
            continue
        a = float(roc_auc_score(y[m], p[m]))
        cold.append({"tier": label, "n": int(m.sum()),
                     "auc": round(a, 4), "delta_vs_overall": round(a - base_auc, 4),
                     "within_user": round(float(within_user_auc(y[m], p[m], uid[m])[0]), 4),
                     "positive_rate": round(float(y[m].mean()), 4)})
        print(f"    {label:22s} n={m.sum():>7,}  AUC {a:.4f}  (Δ{a - base_auc:+.4f})")
    out["cold_start"] = cold

    # ---------- 表 ② 答错召回 ----------
    # 预算外生给定：按队列容量取前 5% / 10% / 20%，不依赖真实遗忘数。
    # 原实现取「预测最低的 n_neg 个」（n_neg 为真实遗忘数），
    # 选出数量恰等于正例总数，导致 recall 与 precision 恒等，属构造结果而非发现。
    print("[4/5] 表 ② 答错样本召回（固定预算分档）...")
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    forget_rate = n_neg / len(y)
    neg_true = (y == 0).astype(int)
    order = np.argsort(p)                      # 预测遗忘概率从高到低
    budgets = []
    for frac in (0.05, 0.10, 0.20):
        k = max(1, int(len(p) * frac))
        pred_neg = np.zeros(len(p), dtype=int)
        pred_neg[order[:k]] = 1
        rec = float(recall_score(neg_true, pred_neg, zero_division=0))
        prec = float(precision_score(neg_true, pred_neg, zero_division=0))
        budgets.append({
            "budget_pct": int(frac * 100),
            "n_selected": int(k),
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "random_recall": round(float(frac), 4),
            "random_precision": round(float(forget_rate), 4),
            "lift_recall": round(rec / frac, 2) if frac > 0 else None,
            "lift_precision": round(prec / forget_rate, 2) if forget_rate > 0 else None,
        })
        print(f"    预算 {int(frac*100):>2}%  n={k:>7,}  recall {rec:.4f} "
              f"(随机 {frac:.4f})  precision {prec:.4f} (随机 {forget_rate:.4f})")
    out["wrong_answer_recall"] = {
        "n_remember": n_pos,
        "n_forget": n_neg,
        "forget_rate": round(float(forget_rate), 4),
        "note": "预算按队列容量外生给定，不依赖真实遗忘数",
        "budgets": budgets,
    }

    # ---------- 表 ③ 顺序扰动 ----------
    print("[5/5] 表 ③ 顺序扰动 ...")
    perm = []
    for s in seqs:
        n = len(s["skill"])
        idx = np.random.default_rng(abs(hash((str(s["user"]), n))) % 2**31).permutation(n)
        perm.append({"skill": s["skill"][idx], "correct": s["correct"][idx],
                     "gap": s["gap"][idx], "hist": s["hist"][idx],
                     "cat": s["cat"][idx], "user": s["user"]})
    y2, p2, uid2, _ = predict(model, perm, n_skills, n_gap, device, n_hist=n_hist)
    auc2 = float(roc_auc_score(y2, p2))
    # 预测值的平均绝对变化，衡量模型对顺序的敏感度
    shift = float(np.mean(np.abs(p2 - p)))
    out["order_perturbation"] = {
        "auc_original": round(base_auc, 4),
        "auc_shuffled": round(auc2, 4),
        "auc_drop": round(base_auc - auc2, 4),
        "mean_abs_prediction_shift": round(shift, 4),
        "note": ("把每条序列内部的历史顺序随机打乱后重新预测。"
                 "AUC 掉得越多，说明模型越依赖时间顺序；"
                 "预测值平均绝对变化衡量它对输入顺序的敏感程度。"),
    }
    print(f"    原序 AUC {base_auc:.4f} → 打乱后 {auc2:.4f}  掉 {base_auc - auc2:+.4f}")
    print(f"    预测值平均绝对变化 {shift:.4f}")

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
