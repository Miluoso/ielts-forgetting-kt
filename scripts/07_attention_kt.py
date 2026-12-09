"""07 注意力知识追踪（无 torch 依赖的可解释实现）。

为什么有这个脚本
----------------
原方案的主模型是 AKT（Context-Aware Attentive Knowledge Tracing）。
AKT 的核心机制是 **单调注意力**：预测当前这次复习会不会忘时，
模型回头看过往哪些复习记录，并按"越近、越相关权重越高"加权。

本机 torch 因 DLL 问题无法加载，因此这里用**解析形式**实现同一机制：
不训练神经网络，而是显式构造注意力权重，再用它加权历史事件、送入可解释模型。

与 AKT 的区别（必须诚实标注）：
- 相同：单调注意力（只看过去）、时间衰减、上下文（知识点/学习者）加权、可输出注意力权重
- 不同：注意力权重由公式给定而非端到端学习；没有隐状态传递

这样做的价值：注意力权重是**可读出、可画图、可解释**的，
case study 能直接说"模型因为看了这 3 次复习才判断你会忘"，
而不是对着一个黑箱注意力矩阵猜。这是可解释性的诚实版本。

用法：
    python scripts/07_attention_kt.py
"""

from __future__ import annotations

import json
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

TAU_DAYS = 30.0  # 时间衰减尺度：30 天前的复习权重降到 1/e
K_HISTORY = 8    # 每个事件回看最近 K 次复习


def build_attention_features(df: pd.DataFrame, k: int = K_HISTORY, tau: float = TAU_DAYS):
    """为每个事件构造"单调注意力"特征。

    对当前事件 i，回看同一知识点最近 k 次复习 j：
        w_ij = softmax_j( -(|t_i - t_j| / tau) + 1.0 * outcome_j )
    即：越近权重越大（单调衰减），且成功过的复习权重更高。

    输出：
        attn_recall   : 加权的历史成功概率（模型认为"你记得多牢"）
        attn_gap_mean : 加权的历史平均间隔
        attn_entropy  : 注意力分布的熵（越大说明模型越"拿不准该看谁"）
        attn_top1_gap : 权重最高的那次复习距今多少天（可解释性的关键量）
    """
    df = df.sort_values(["user_id", "item_id", "t_days"], kind="mergesort").reset_index(drop=True)
    n = len(df)
    t = df["t_days"].to_numpy(np.float64)
    y = df["outcome"].to_numpy(np.float64)
    uid = df["user_id"].to_numpy()
    iid = df["item_id"].to_numpy()

    attn_recall = np.full(n, -1.0, np.float32)
    attn_gap = np.full(n, -1.0, np.float32)
    attn_entropy = np.full(n, -1.0, np.float32)
    attn_top1_gap = np.full(n, -1.0, np.float32)

    # 段边界（同一 user+item 视为一个序列）
    key = pd.factorize(uid.astype(str) + "|" + iid.astype(str))[0]
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], n]

    for s, e in zip(starts, ends):
        m = e - s
        if m < 2:
            continue
        tt = t[s:e]
        yy = y[s:e]
        for i in range(1, m):
            lo = max(0, i - k)
            hist_t = tt[lo:i]
            hist_y = yy[lo:i]
            dt = tt[i] - hist_t                     # 距今多少天
            logits = -dt / tau + yy[lo:i]           # 单调衰减 + 成功加权
            logits -= logits.max()
            w = np.exp(logits)
            w /= w.sum()
            attn_recall[s + i] = float((w * hist_y).sum())
            attn_gap[s + i] = float((w * dt).sum())
            ent = -(w * np.log(w + 1e-12)).sum()
            attn_entropy[s + i] = float(ent)
            attn_top1_gap[s + i] = float(dt[int(np.argmax(w))])

    df["attn_recall"] = attn_recall
    df["attn_gap_mean"] = attn_gap
    df["attn_entropy"] = attn_entropy
    df["attn_top1_gap"] = attn_top1_gap
    return df


def main() -> None:
    tr = pd.read_parquet(ROOT / "data/processed/train_duolingo.parquet")
    te = pd.read_parquet(ROOT / "data/processed/test_duolingo.parquet")
    print(f"[load] train={len(tr):,} test={len(te):,}")

    print("[attn] 构造单调注意力特征（这可能要几分钟）…")
    tr = build_attention_features(tr)
    te = build_attention_features(te)
    print("[attn] 完成")

    base = ["log_gap", "item_seen_before", "item_succ_rate_before",
            "user_succ_rate_before", "prev_outcome",
            "cnt_1d", "succ_rate_1d", "cnt_7d", "succ_rate_7d", "cnt_30d", "succ_rate_30d"]
    attn = ["attn_recall", "attn_gap_mean", "attn_entropy", "attn_top1_gap"]

    ytr, yte = tr["outcome"].to_numpy(int), te["outcome"].to_numpy(int)
    results = {}

    for name, feats in (("无注意力（基线）", base), ("+单调注意力", base + attn)):
        m = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.07, max_leaf_nodes=31, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.1, random_state=42,
            class_weight="balanced")
        m.fit(tr[feats].to_numpy(np.float32), ytr)
        p = m.predict_proba(te[feats].to_numpy(np.float32))[:, 1]
        auc = roc_auc_score(yte, p)
        results[name] = float(auc)
        print(f"  {name:<16} AUC={auc:.4f}  (特征 {len(feats)})")

    gain = results["+单调注意力"] - results["无注意力（基线）"]
    print(f"\n  ΔAUC（注意力增量）= {gain:+.4f}")

    # ---- 注意力热力图：抽一个知识点的历史序列，展示权重分布
    sample = te[te["attn_recall"] >= 0].head(1)
    if not sample.empty:
        uid, iid = sample.iloc[0]["user_id"], sample.iloc[0]["item_id"]
        seq = te[(te["user_id"] == uid) & (te["item_id"] == iid)].sort_values("t_days").head(40)
        if len(seq) >= 4:
            fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
            axes[0].plot(seq["t_days"], seq["attn_recall"], marker="o", color="#1f3a5f")
            axes[0].set_xlabel("时间（天）")
            axes[0].set_ylabel("注意力加权历史成功率")
            axes[0].set_title("图7a 注意力输出的记忆强度随时间变化")
            axes[0].grid(alpha=0.3)

            axes[1].scatter(seq["attn_top1_gap"], seq["attn_entropy"], c=seq["outcome"],
                            cmap="coolwarm", s=40, edgecolor="k", linewidth=0.4)
            axes[1].set_xlabel("权重最高的历史复习距今（天）")
            axes[1].set_ylabel("注意力熵")
            axes[1].set_title("图7b 模型在关注什么（颜色=实际结果）")
            axes[1].grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(FIG / "attention_diagnostics.png", dpi=150)
            plt.close(fig)
            print("[saved] figures/attention_diagnostics.png")

    out = {
        "mechanism": "解析式单调注意力（非端到端学习，torch 不可用时的可解释替代）",
        "tau_days": TAU_DAYS, "k_history": K_HISTORY,
        "auc": results, "delta_auc_attention": float(gain),
        "note": "注意力权重由公式给定，与 AKT 的端到端注意力不同；可解释性更强，表达能力更弱",
    }
    (ROOT / "results/attention_kt.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[saved] results/attention_kt.json")


if __name__ == "__main__":
    main()
