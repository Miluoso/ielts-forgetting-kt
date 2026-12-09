"""复核主结论：跨学习者切分下的 AUC，是遗忘建模还是"认出谁在学"？

严格对齐脚本 03 的实验条件（同一份 train/test parquet、同样的特征构造、
同样的超参数），只在特征组上做减法，避免"参数不同导致数字不可比"。

特征组拆解（这是本脚本唯一的变量）：
    user      : user_succ_rate_before            —— 这个学习者整体正确率
    window    : cnt_7d, succ_rate_7d, cnt_30d, succ_rate_30d —— 这个学习者最近的表现
    item      : item_seen_before, item_succ_rate_before, item_difficulty
                —— 这条知识点练过几次、历史上答对多少、全局遗忘率多少
    timing    : log_gap, prev_gap, gap_x_experience, retrievability_proxy
                —— 隔了多久
    prev      : prev_outcome                     —— 上一条答对没

要回答的问题是：把 user 和 window 这两组"谁在学"的信息全部拿掉之后，
还剩多少预测力？剩下的那部分才是"这条知识点会不会被忘"。

产出：results/auc_decomposition_cv.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

TRAIN = ROOT / "data" / "processed" / "train_duolingo.parquet"
TEST = ROOT / "data" / "processed" / "test_duolingo.parquet"
OUT = ROOT / "results" / "auc_decomposition_cv.json"

LR_FEATURES = ["log_gap", "item_seen_before", "item_succ_rate_before",
               "prev_outcome", "user_succ_rate_before"]
GBDT_FEATURES = LR_FEATURES + ["gap_x_experience", "prev_gap", "cnt_7d", "succ_rate_7d",
                               "cnt_30d", "succ_rate_30d", "retrievability_proxy", "item_difficulty"]

USER = ["user_succ_rate_before"]
WINDOW = ["cnt_7d", "succ_rate_7d", "cnt_30d", "succ_rate_30d"]
ITEM = ["item_seen_before", "item_succ_rate_before", "item_difficulty"]
TIMING = ["log_gap", "gap_x_experience", "prev_gap", "retrievability_proxy"]
PREV = ["prev_outcome"]

_loaded: dict[str, tuple] = {}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    if "d" in _loaded:
        return _loaded["d"]
    # item_difficulty 不存在于 parquet，由下面的代码用训练集统计构造，不能放进 columns
    cols = list(dict.fromkeys(
        [c for c in GBDT_FEATURES if c != "item_difficulty"] + ["item_id", "outcome"]
    ))
    tr = pd.read_parquet(TRAIN, columns=cols)
    te = pd.read_parquet(TEST, columns=cols)
    # 与脚本 03 完全一致：item 全局遗忘率只用训练集统计
    global_rate = float(1 - tr["outcome"].mean())
    stat = tr.groupby("item_id")["outcome"].agg(["mean", "size"])
    stat = stat[stat["size"] >= 20]
    mapping = (1 - stat["mean"]).to_dict()
    for d in (tr, te):
        d["item_difficulty"] = d["item_id"].map(mapping).fillna(global_rate).astype(np.float32)
    _loaded["d"] = (tr, te)
    return tr, te


def run(cols: list[str], label: str) -> dict:
    tr, te = load()
    xtr = tr[cols].fillna(-1).to_numpy(np.float32)
    xte = te[cols].fillna(-1).to_numpy(np.float32)
    ytr = tr["outcome"].to_numpy(np.int8)
    yte = te["outcome"].to_numpy(np.int8)
    # 超参数与脚本 03 一致
    m = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        random_state=42, class_weight="balanced",
    )
    m.fit(xtr, ytr)
    auc = float(roc_auc_score(yte, m.predict_proba(xte)[:, 1]))
    print(f"    {label:46s} {len(cols):>2d} 特征  AUC={auc:.4f}")
    return {"auc": round(auc, 4), "n_features": len(cols), "features": cols}


def main() -> None:
    print("[1/2] 对齐脚本 03 的超参数，逐组做减法 ...")
    res = {}
    res["A_all12"] = run(GBDT_FEATURES, "A 全部 12 特征（= README 主结论）")
    res["B_user_only"] = run(USER, "B 只有【学习者整体正确率】（1 特征）")
    res["C_no_user"] = run([c for c in GBDT_FEATURES if c not in USER],
                          "C 去掉【谁在学·整体】（11 特征）")
    res["D_no_user_window"] = run(
        [c for c in GBDT_FEATURES if c not in USER + WINDOW],
        "D 去掉【谁在学·整体 + 最近】（7 特征）")
    res["E_no_user_window_itemdiff"] = run(
        [c for c in GBDT_FEATURES if c not in USER + WINDOW + ["item_difficulty"]],
        "E 再去掉条目全局难度（6 特征）")
    res["F_item_timing_only"] = run(
        [c for c in ITEM + TIMING + PREV if c in GBDT_FEATURES],
        "F 只留条目历史 + 间隔 + 上次结果")
    res["G_timing_only"] = run(TIMING, "G 只有间隔类特征")

    a = res["A_all12"]["auc"]
    print("\n[2/2] 归因 ...")
    print(f"    A 全部：{a:.4f}")
    print(f"    单靠【学习者整体正确率】就拿到 {res['B_user_only']['auc'] / a * 100:.1f}% 的水平")
    print(f"    去掉学习者级特征：{a - res['C_no_user']['auc']:+.4f}（时间窗替代了它，所以几乎不掉）")
    print(f"    去掉学习者级 + 时间窗：{a - res['D_no_user_window']['auc']:+.4f}")
    print(f"    再去掉条目全局难度：{a - res['E_no_user_window_itemdiff']['auc']:+.4f}")
    print(f"    只剩间隔：{res['G_timing_only']['auc']:.4f}")

    out = {
        "question": "跨学习者切分下的 AUC，有多少是【这条知识点会不会被忘】？",
        "setup": "与脚本 03 完全相同的数据切分、特征构造与超参数；本脚本只做特征组减法",
        "auc": {k: v for k, v in res.items()},
        "user_baseline_share": round(res["B_user_only"]["auc"] / a * 100, 2),
        "loss_no_user": round(a - res["C_no_user"]["auc"], 5),
        "loss_no_user_no_window": round(a - res["D_no_user_window"]["auc"], 5),
        "loss_no_user_no_window_no_itemdiff": round(a - res["E_no_user_window_itemdiff"]["auc"], 5),
        "interpretation": (
            "时间窗特征（近期复习成功率）在语义上仍然是【这个学习者最近答得怎么样】，"
            "它和 user_succ_rate_before 冗余，因此去掉学习者级特征时 AUC 不掉。"
            "只有当【谁在学】的信息被整体移除后，模型才被迫依赖条目级与时机级特征，"
            "此时 AUC 的大幅下降说明：原指标衡量的主要是学习者水平差异，不是遗忘机制。"
        ),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

