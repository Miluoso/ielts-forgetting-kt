"""五层模型序列对照 —— 设计表 5.12.6。

设计表的核心判断是：主模型 AUC 只有 0.71 也没关系，只要
「平凡基线 → 简单基线 → 时间窗 → 主模型」这条阶梯是完整的，
就能讲出一个诚实的故事。反过来，如果简单基线已经追平主模型，
就必须承认复杂模型的增量不值那个代价。

五层：
    0  平凡基线      永远预测"会忘" / 永远"不会忘"
    1  逻辑回归      间隔 + 上次结果
    2  题目身份 + 近期性   不用序列模型能到多少（静态特征上限）
    3  时间窗       24h / 7d / 30d 内的复习次数与成功率
    4  AKT          单调注意力序列模型

评估口径：全部用清洗后的二值数据（outcome = p_recall==1），跨学习者切分。
HLR 走的是 p_recall 连续值口径，结果在 38 号脚本，不并入这张表。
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from akt_model import TEST, TRAIN, load_split
from metrics import within_user_auc_metrics
from features import add_item_target_encoding

OUT = ROOT / "results" / "model_ladder.json"
SEED = 42


def build_base(df: pd.DataFrame) -> pd.DataFrame:
    """基础特征：间隔 + 上次结果 + 次数。"""
    df = df.sort_values(["user_id", "item_id", "t_days"], kind="mergesort").copy()
    g = df.groupby(["user_id", "item_id"], sort=False)
    df["prev_outcome"] = g["outcome"].shift(1)
    df["prev_gap"] = g["gap_days"].shift(1)
    df["prev_gap2"] = g["gap_days"].shift(2)
    df["prev_gap3"] = g["gap_days"].shift(3)
    df["hist_ok"] = g["outcome"].cumsum() - df["outcome"]
    df["hist_n"] = g["outcome"].cumcount()
    df["hist_rate"] = df["hist_ok"] / df["hist_n"].clip(lower=1)
    df["log_gap"] = np.log1p(df["gap_days"])
    return df


def add_window(df: pd.DataFrame) -> pd.DataFrame:
    """时间窗特征：过去 24h / 7d / 30d 内同一 (user, item) 复习过几次。

    严格口径：按 t_days 做真实窗口计数，无回溯上限。
    早期实现只回溯 3 次相邻间隔，reps_30d 上限为 3；实测严格口径下最大 85，
    12.27% 的行超过该上限，对高频学习者系统性低估，故改用本实现。

    向量化：组内相对时间加组偏移使全局单调，再用一次 searchsorted 定位窗口下界。
    """
    d = df[["user_id", "item_id", "t_days"]].copy()
    d["_row"] = np.arange(len(d))
    d = d.sort_values(["user_id", "item_id", "t_days"], kind="mergesort")

    key = d["user_id"].to_numpy(dtype=object) + "|" + d["item_id"].to_numpy(dtype=object)
    cid = pd.factorize(key, sort=False)[0]
    _, first_idx = np.unique(cid, return_index=True)
    counts = np.diff(np.append(first_idx, len(cid)))
    grp_start = np.repeat(first_idx, counts)

    t = d["t_days"].to_numpy(dtype=np.float64)
    t_rel = t - t[grp_start]
    big = float(t_rel.max()) + 1.0
    t_glob = t_rel + grp_start * big
    pos = np.arange(len(cid), dtype=np.int64)

    for win, name in ((1.0, "1d"), (7.0, "7d"), (30.0, "30d")):
        target = (t_rel - win) + grp_start * big
        lb = np.searchsorted(t_glob, target, side="left")
        cnt = (pos - lb).astype(np.float32)
        col = np.empty(len(cid), dtype=np.float32)
        col[d["_row"].to_numpy()] = cnt
        df[f"reps_{name}"] = col
    return df


def prep(tr: pd.DataFrame, te: pd.DataFrame, use_window: bool, use_id: bool):
    cols = ["log_gap", "hist_n", "hist_rate"]
    if use_window:
        cols += ["reps_1d", "reps_7d", "reps_30d"]
    if use_id:
        cols += ["item_rate"]
    cols = [c for c in cols if c in tr.columns]
    tr = tr.dropna(subset=["hist_rate"])
    te = te.dropna(subset=["hist_rate"])
    return (tr[cols].to_numpy(np.float32), tr["outcome"].to_numpy(),
            te[cols].to_numpy(np.float32), te["outcome"].to_numpy(), cols)


def evaluate(y: np.ndarray, p: np.ndarray, uid: np.ndarray) -> dict:
    within = within_user_auc_metrics(y, p, uid)
    return {
        "auc": round(float(roc_auc_score(y, p)), 4),
        "within_user_auc": round(within["pair_weighted"], 4),
        "within_user_auc_pair_weighted": round(within["pair_weighted"], 4),
        "within_user_auc_macro": round(within["learner_macro"], 4),
        "within_user_n_learners": within["n_learners"],
        "within_user_n_pairs": within["n_pairs"],
    }


def main() -> None:
    print("[1/5] 载入 ...")
    tr = build_base(load_split(TRAIN))
    te = build_base(load_split(TEST))
    print(f"    训练 {len(tr):,} / 测试 {len(te):,}")

    tr = add_window(tr)
    te = add_window(te)
    tr, te = add_item_target_encoding(tr, te)

    results = {}

    # ---- 层 0：平凡基线
    print("[2/5] 层 0 平凡基线 ...")
    base_rate = float(tr["outcome"].mean())
    results["L0_always_forget"] = {
        "auc": 0.5, "within_user_auc": 0.5,
        "within_user_auc_pair_weighted": 0.5, "within_user_auc_macro": 0.5,
        "note": "永远预测会忘（p=0）"
    }
    results["L0_always_remember"] = {
        "auc": 0.5, "within_user_auc": 0.5,
        "within_user_auc_pair_weighted": 0.5, "within_user_auc_macro": 0.5,
        "note": f"永远预测不会忘（p=1），训练集正例率 {base_rate:.4f}"
    }
    print(f"    训练集正例率 {base_rate:.4f}（多数类占比决定了朴素准确率的上限意义）")

    # ---- 层 1：逻辑回归
    print("[3/5] 层 1 逻辑回归（间隔 + 上次结果）...")
    Xtr, ytr, Xte, yte, cols = prep(tr, te, use_window=False, use_id=False)
    lr1 = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr, ytr)
    p1 = lr1.predict_proba(Xte)[:, 1]
    results["L1_logistic"] = {**evaluate(yte, p1, te["user_id"].to_numpy()), "features": cols}
    print(f"    AUC {results['L1_logistic']['auc']:.4f}  "
          f"学习者内 {results['L1_logistic']['within_user_auc']:.4f}")

    # ---- 层 2：题目身份 + 近期性
    print("[4/5] 层 2 题目身份 + 近期性 ...")
    Xtr2, ytr2, Xte2, yte2, cols2 = prep(tr, te, use_window=False, use_id=True)
    gb2 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                         max_depth=6, random_state=SEED)
    gb2.fit(Xtr2, ytr2)
    p2 = gb2.predict_proba(Xte2)[:, 1]
    results["L2_item_id"] = {**evaluate(yte2, p2, te["user_id"].to_numpy()), "features": cols2}
    print(f"    AUC {results['L2_item_id']['auc']:.4f}  "
          f"学习者内 {results['L2_item_id']['within_user_auc']:.4f}")

    # ---- 层 3：加时间窗
    print("[5/5] 层 3 时间窗（24h/7d/30d）...")
    Xtr3, ytr3, Xte3, yte3, cols3 = prep(tr, te, use_window=True, use_id=True)
    gb3 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                         max_depth=6, random_state=SEED)
    gb3.fit(Xtr3, ytr3)
    p3 = gb3.predict_proba(Xte3)[:, 1]
    results["L3_time_window"] = {**evaluate(yte3, p3, te["user_id"].to_numpy()), "features": cols3}
    print(f"    AUC {results['L3_time_window']['auc']:.4f}  "
          f"学习者内 {results['L3_time_window']['within_user_auc']:.4f}")
    print(f"    时间窗带来的增量：AUC {results['L3_time_window']['auc'] - results['L2_item_id']['auc']:+.4f}"
          f"  学习者内 {results['L3_time_window']['within_user_auc'] - results['L2_item_id']['within_user_auc']:+.4f}")

    # ---- 层 4：AKT（已有结果）
    akt_path = ROOT / "results" / "akt_duolingo_final.json"
    if akt_path.exists():
        akt = json.loads(akt_path.read_text(encoding="utf-8"))
        test = akt.get("test", {})
        results["L4_akt"] = {
            "auc": test.get("auc"),
            "within_user_auc": test.get("within_user_auc_pair_weighted",
                                         test.get("within_user_auc")),
            "within_user_auc_pair_weighted": test.get("within_user_auc_pair_weighted",
                                                        test.get("within_user_auc")),
            "within_user_auc_macro": test.get("within_user_auc_macro"),
            "note": "AKT-inspired 变体在隔离测试学习者上的最终评估；checkpoint 仅由验证集选择",
        }
        if test.get("auc") is not None:
            print(f"    AKT-inspired held-out test AUC {test.get('auc')}  "
                  f"pair-weighted within-user={results['L4_akt']['within_user_auc_pair_weighted']}  "
                  f"learner-macro={results['L4_akt']['within_user_auc_macro']}")
            print(f"    相对层 3 的增量：AUC {test.get('auc', 0) - results['L3_time_window']['auc']:+.4f}")

    out = {
        "positive_rate": round(base_rate, 4),
        "ladder": results,
        "note": ("层 0–3 用 HistGradientBoosting / 逻辑回归，层 4 用 AKT。"
                 "item_rate 只使用训练集条目统计并向全局均值收缩；不使用按学习者全量结果计算的 user_rate，避免未来信息泄漏及训练/测试特征语义错配。"
                 "时间窗特征由相邻间隔反推（近似滚动窗口），见脚本注释。"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
