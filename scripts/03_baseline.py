"""03 基线：逻辑回归 + 梯度提升树对照。所有后续模型必须与它们比。

设计取舍：
- 基线（LR）只用少量弱特征，是"下限参照"。
- GBDT 用同一批特征但能自动学交互项，用来量化"非线性到底值多少"。
- item 全局难度必须在**训练集**上统计后映射到测试集，否则是标签泄漏。
- 必须按 user_id 切分（见 features.group_split_by_user），否则 AUC 是假的。
- 类别不平衡（遗忘仅 ~8%）：用 class_weight，并同时报告 AP，避免 AUC 掩盖问题。

用法：
    python scripts/03_baseline.py [source]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / ".pydeps", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metrics import classification_report, format_report

LR_FEATURES = ["log_gap", "item_seen_before", "item_succ_rate_before",
               "prev_outcome", "user_succ_rate_before"]

GBDT_FEATURES = LR_FEATURES + ["gap_x_experience", "prev_gap", "cnt_7d", "succ_rate_7d",
                               "cnt_30d", "succ_rate_30d", "retrievability_proxy", "item_difficulty"]


def add_item_difficulty(tr: pd.DataFrame, te: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """item 的全局遗忘率（仅用训练集统计），缺失回填全局遗忘率。"""
    global_rate = float(1 - tr["outcome"].mean())
    stat = tr.groupby("item_id")["outcome"].agg(["mean", "size"])
    stat = stat[stat["size"] >= 20]  # 样本太少的 item 不可信，回填全局值
    mapping = (1 - stat["mean"]).to_dict()
    for d in (tr, te):
        d["item_difficulty"] = d["item_id"].map(mapping).fillna(global_rate).astype(np.float32)
    return tr, te


def main() -> None:
    source = sys.argv[1] if len(sys.argv) > 1 else "duolingo"
    tr = pd.read_parquet(ROOT / f"data/processed/train_{source}.parquet")
    te = pd.read_parquet(ROOT / f"data/processed/test_{source}.parquet")
    tr, te = add_item_difficulty(tr, te)
    print(f"[data] train={len(tr):,} test={len(te):,} "
          f"users={tr['user_id'].nunique():,}/{te['user_id'].nunique():,}")

    ytr, yte = tr["outcome"].to_numpy(int), te["outcome"].to_numpy(int)

    # ---- 1) 逻辑回归（下限参照）
    lr = make_pipeline(StandardScaler(),
                       LogisticRegression(max_iter=1000, class_weight="balanced"))
    lr.fit(tr[LR_FEATURES].to_numpy(np.float32), ytr)
    r_lr = classification_report(yte, lr.predict_proba(te[LR_FEATURES].to_numpy(np.float32))[:, 1])

    # ---- 2) 梯度提升树（能学交互项）
    gb = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        random_state=42, class_weight="balanced",
    )
    gb.fit(tr[GBDT_FEATURES].to_numpy(np.float32), ytr)
    r_gb = classification_report(yte, gb.predict_proba(te[GBDT_FEATURES].to_numpy(np.float32))[:, 1])

    print("\n=== 基线对照（test = 21.5k 个未见过的学习者）===")
    print(format_report("LR (5 特征)", r_lr))
    print(format_report("GBDT (12 特征)", r_gb))
    print(f"\nΔAUC (GBDT - LR) = {r_gb['auc'] - r_lr['auc']:+.4f}")

    lr_coefs = lr.named_steps["logisticregression"].coef_[0]
    print("\n=== LR 系数（标准化后）===")
    for name, c in sorted(zip(LR_FEATURES, lr_coefs), key=lambda x: -abs(x[1])):
        print(f"  {name:<24} {c:+.4f}")

    out = ROOT / "data/processed/baseline_metrics.json"
    out.write_text(json.dumps({
        "lr": {"features": LR_FEATURES, "test": r_lr,
               "coefs": {k: float(v) for k, v in zip(LR_FEATURES, lr_coefs)}},
        "gbdt": {"features": GBDT_FEATURES, "test": r_gb},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
