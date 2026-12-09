"""04 消融实验：逐组加特征，量化每一组到底值多少 AUC。

这是整个项目里最容易被追问的部分——"你这套东西到底哪里有用"，
答案必须是一张能复现的 ΔAUC 表，而不是形容词。

特征组（严格递进，每组只加一类信息）：
  G1 只有间隔          -> 直接回答"光看隔了多久够不够"
  G2 +知识点历史       -> 加上"这个词你练过几次、成功率多少"
  G3 +时间窗           -> 加上"过去 1/7/30 天各复习了多少次"
  G4 +学习者水平         -> 加上"这个学习者本身有多稳"
  G5 +熟练度交互       -> 加上 gap×熟练度，针对 Simpson 悖论的建模出口

用法：
    python scripts/04_ablation.py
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

from metrics import classification_report

GROUPS = {
    "G1 仅间隔": ["log_gap"],
    "G2 +知识点历史": ["log_gap", "item_seen_before", "item_succ_rate_before"],
    "G3 +时间窗": ["log_gap", "item_seen_before", "item_succ_rate_before",
                  "cnt_1d", "succ_rate_1d", "cnt_7d", "succ_rate_7d", "cnt_30d", "succ_rate_30d"],
    "G4 +学习者水平": ["log_gap", "item_seen_before", "item_succ_rate_before",
                    "cnt_1d", "succ_rate_1d", "cnt_7d", "succ_rate_7d", "cnt_30d", "succ_rate_30d",
                    "user_succ_rate_before", "prev_outcome"],
    "G5 +熟练度交互": ["log_gap", "item_seen_before", "item_succ_rate_before",
                      "cnt_1d", "succ_rate_1d", "cnt_7d", "succ_rate_7d", "cnt_30d", "succ_rate_30d",
                      "user_succ_rate_before", "prev_outcome",
                      "gap_x_experience", "retrievability_proxy"],
}


def main() -> None:
    tr = pd.read_parquet(ROOT / "data/processed/train_duolingo.parquet")
    te = pd.read_parquet(ROOT / "data/processed/test_duolingo.parquet")
    ytr, yte = tr["outcome"].to_numpy(int), te["outcome"].to_numpy(int)
    print(f"[data] train={len(tr):,} test={len(te):,}")

    rows = []
    for name, feats in GROUPS.items():
        Xtr = tr[feats].to_numpy(np.float32)
        Xte = te[feats].to_numpy(np.float32)

        # 线性模型：看"只靠加权求和能到多少"
        lr = make_pipeline(StandardScaler(),
                           LogisticRegression(max_iter=500, class_weight="balanced"))
        lr.fit(Xtr, ytr)
        r_lr = classification_report(yte, lr.predict_proba(Xte)[:, 1])

        # 树模型：看"允许非线性交互能到多少"
        gb = HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.1, random_state=42,
            class_weight="balanced",
        )
        gb.fit(Xtr, ytr)
        r_gb = classification_report(yte, gb.predict_proba(Xte)[:, 1])

        rows.append({"group": name, "n_features": len(feats),
                     "lr_auc": r_lr["auc"], "gbdt_auc": r_gb["auc"],
                     "gbdt_ap": r_gb["ap"], "gbdt_f1": r_gb["f1"]})
        print(f"  {name:<18} f={len(feats):>2}  LR_AUC={r_lr['auc']:.4f}  GBDT_AUC={r_gb['auc']:.4f}")

    df = pd.DataFrame(rows)
    df["lr_delta"] = df["lr_auc"].diff().fillna(0)
    df["gbdt_delta"] = df["gbdt_auc"].diff().fillna(0)

    print("\n=== 消融表（ΔAUC 相对上一组）===")
    print(f"{'特征组':<18}{'特征数':>6}{'LR AUC':>10}{'ΔLR':>9}{'GBDT AUC':>11}{'ΔGBDT':>9}")
    for _, r in df.iterrows():
        print(f"{r['group']:<18}{r['n_features']:>6}{r['lr_auc']:>10.4f}"
              f"{r['lr_delta']:>+9.4f}{r['gbdt_auc']:>11.4f}{r['gbdt_delta']:>+9.4f}")

    out = ROOT / "data/processed/ablation.json"
    out.write_text(df.to_json(orient="records", force_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(ROOT / "data/processed/ablation.csv", index=False)
    print(f"\n[saved] {out.relative_to(ROOT)}")
    print(f"[saved] data/processed/ablation.csv")


if __name__ == "__main__":
    main()
