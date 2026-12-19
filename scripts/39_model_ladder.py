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
    4  AKT-inspired 单头因果注意力变体（非 canonical AKT）

评估口径：全部用清洗后的二值数据（outcome = 1 iff p_recall >= 0.999），跨学习者切分。
HLR 走的是 p_recall 连续值口径，结果在 38 号脚本，不并入这张表。
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from akt_model import TEST, TRAIN, load_split
from metrics import (
    learner_cluster_bootstrap_metrics,
    paired_learner_cluster_bootstrap_differences,
    within_user_auc_metrics,
  )
from features import add_item_target_encoding
from research_protocol import (
    file_manifest, git_revision, stable_id_manifest, validate_akt_artifact,
    verify_download_manifest, verify_preprocessed_source,
)

OUT = ROOT / "results" / "model_ladder.json"
AKT_RESULT = ROOT / "results" / "akt_duolingo_item_hist.json"
SEED = 42
INFERENCE_RESAMPLES = 1000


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
    test_row_ids = te.index.to_numpy(copy=True)
    return (
        tr[cols].to_numpy(np.float32),
        tr["outcome"].to_numpy(),
        te[cols].to_numpy(np.float32),
        te["outcome"].to_numpy(),
        cols,
        test_row_ids,
    )


def evaluate(y: np.ndarray, p: np.ndarray, uid: np.ndarray) -> dict:
    within = within_user_auc_metrics(y, p, uid)
    inference = learner_cluster_bootstrap_metrics(
        y,
        p,
        uid,
        n_resamples=INFERENCE_RESAMPLES,
        seed=SEED,
        confidence_level=0.95,
        ece_bins=10,
    )
    return {
        "auc": round(float(roc_auc_score(y, p)), 6),
        "within_user_auc": round(within["pair_weighted"], 6),
        "within_user_auc_pair_weighted": round(within["pair_weighted"], 6),
        "within_user_auc_macro": round(within["learner_macro"], 6),
        "within_user_n_learners": within["n_learners"],
        "within_user_n_pairs": within["n_pairs"],
        "inference": inference,
    }


def main() -> None:
    raw_csv_path = ROOT / "data" / "raw" / "learning_traces.13m.csv"
    download_manifest_path = ROOT / "data" / "raw" / "duolingo_download_manifest.json"
    verified_source = verify_download_manifest(
        raw_csv_path, download_manifest_path, ROOT
    )
    source_provenance = verify_preprocessed_source(
        ROOT / "data" / "processed" / "summary_duolingo.json",
        verified_source,
    )
    print("[1/5] 载入 ...")
    tr = build_base(load_split(TRAIN))
    te = build_base(load_split(TEST))
    print(f"    训练 {len(tr):,} / 测试 {len(te):,}")

    tr = add_window(tr)
    te = add_window(te)
    tr, te = add_item_target_encoding(tr, te, seed=SEED)

    results = {}

    # ---- 层 0：平凡基线
    print("[2/5] 层 0 平凡基线 ...")
    base_rate = float(tr["outcome"].mean())
    te_eval = te.dropna(subset=["hist_rate"])
    y0 = te_eval["outcome"].to_numpy()
    uid0 = te_eval["user_id"].to_numpy()
    p_forget = np.zeros(len(y0), dtype=np.float64)
    p_remember = np.ones(len(y0), dtype=np.float64)
    results["L0_always_forget"] = {
        **evaluate(y0, p_forget, uid0),
        "note": "永远预测会忘（p=0）",
    }
    results["L0_always_remember"] = {
        **evaluate(y0, p_remember, uid0),
        "note": f"永远预测不会忘（p=1），训练集正例率 {base_rate:.4f}",
    }
    print(f"    训练集正例率 {base_rate:.4f}（多数类占比决定了朴素准确率的上限意义）")

    # ---- 层 1：逻辑回归
    print("[3/5] 层 1 逻辑回归（间隔 + 上次结果）...")
    Xtr, ytr, Xte, yte, cols, test_rows1 = prep(tr, te, use_window=False, use_id=False)
    test_users1 = te.loc[test_rows1, "user_id"].to_numpy()
    lr1 = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr, ytr)
    p1 = lr1.predict_proba(Xte)[:, 1]
    results["L1_logistic"] = {**evaluate(yte, p1, test_users1), "features": cols}
    print(f"    AUC {results['L1_logistic']['auc']:.4f}  "
          f"学习者内 {results['L1_logistic']['within_user_auc']:.4f}")

    # ---- 层 2：题目身份 + 近期性
    print("[4/5] 层 2 题目身份 + 近期性 ...")
    Xtr2, ytr2, Xte2, yte2, cols2, test_rows2 = prep(tr, te, use_window=False, use_id=True)
    test_users2 = te.loc[test_rows2, "user_id"].to_numpy()
    gb2 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                         max_depth=6, random_state=SEED)
    gb2.fit(Xtr2, ytr2)
    p2 = gb2.predict_proba(Xte2)[:, 1]
    results["L2_item_id"] = {**evaluate(yte2, p2, test_users2), "features": cols2}
    print(f"    AUC {results['L2_item_id']['auc']:.4f}  "
          f"学习者内 {results['L2_item_id']['within_user_auc']:.4f}")

    # ---- 层 3：加时间窗
    print("[5/5] 层 3 时间窗（24h/7d/30d）...")
    Xtr3, ytr3, Xte3, yte3, cols3, test_rows3 = prep(tr, te, use_window=True, use_id=True)
    test_users3 = te.loc[test_rows3, "user_id"].to_numpy()
    gb3 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                         max_depth=6, random_state=SEED)
    gb3.fit(Xtr3, ytr3)
    p3 = gb3.predict_proba(Xte3)[:, 1]
    results["L3_time_window"] = {**evaluate(yte3, p3, test_users3), "features": cols3}
    print(f"    AUC {results['L3_time_window']['auc']:.4f}  "
          f"学习者内 {results['L3_time_window']['within_user_auc']:.4f}")
    print(f"    时间窗带来的增量：AUC {results['L3_time_window']['auc'] - results['L2_item_id']['auc']:+.4f}"
          f"  学习者内 {results['L3_time_window']['within_user_auc'] - results['L2_item_id']['within_user_auc']:+.4f}")

    # Paired contrasts are valid only when all model predictions refer to the
    # exact same held-out events in the same order.
    if not (
        np.array_equal(test_rows1, test_rows2)
        and np.array_equal(test_rows2, test_rows3)
        and np.array_equal(yte, yte2)
        and np.array_equal(yte2, yte3)
        and np.array_equal(test_users1, test_users2)
        and np.array_equal(test_users2, test_users3)
    ):
        raise ValueError(
            "L1/L2/L3 paired comparison requires identical test event rows, "
            "labels, and learner IDs"
        )

    comparison_diagnostics = {
        "L2_vs_L1": paired_learner_cluster_bootstrap_differences(
            yte, p1, p2, test_users1,
            reference_row_ids=test_rows1,
            candidate_row_ids=test_rows2,
            n_resamples=INFERENCE_RESAMPLES,
            seed=SEED + 101,
            confidence_level=0.95,
            ece_bins=10,
        ),
        "L3_vs_L2": paired_learner_cluster_bootstrap_differences(
            yte2, p2, p3, test_users2,
            reference_row_ids=test_rows2,
            candidate_row_ids=test_rows3,
            n_resamples=INFERENCE_RESAMPLES,
            seed=SEED + 101,
            confidence_level=0.95,
            ece_bins=10,
        ),
        "L3_vs_L1": paired_learner_cluster_bootstrap_differences(
            yte, p1, p3, test_users1,
            reference_row_ids=test_rows1,
            candidate_row_ids=test_rows3,
            n_resamples=INFERENCE_RESAMPLES,
            seed=SEED + 101,
            confidence_level=0.95,
            ece_bins=10,
        ),
    }
    for comparison_name in ("L2_vs_L1", "L3_vs_L2", "L3_vs_L1"):
        comparison = comparison_diagnostics[comparison_name]
        macro_delta = comparison["point_difference"]["within_user_auc_learner_macro"]
        macro_ci = comparison["confidence_intervals"]["within_user_auc_learner_macro"]
        print(
            f"    {comparison_name} paired learner-macro AUC delta "
            f"{macro_delta:+.4f} "
            f"(95% CI {macro_ci['lower']:+.4f} to {macro_ci['upper']:+.4f})"
        )

    # ---- 层 4：仅接纳明确标注为新协议产出的 AKT-inspired artifact
    akt_path = AKT_RESULT
    if akt_path.exists():
        akt = json.loads(akt_path.read_text(encoding="utf-8"))
        valid_artifact, reason = validate_akt_artifact(akt)
        if not valid_artifact:
            results["L4_akt"] = {
                "status": "not_comparable",
                "note": f"旧结果未纳入模型阶梯：{reason}",
            }
            print(f"    跳过 L4：{reason}")
        else:
            test = akt["test"]
            results["L4_akt"] = {
                "status": "evaluated",
                "auc": test["auc"],
                "within_user_auc": test["within_user_auc_pair_weighted"],
                "within_user_auc_pair_weighted": test["within_user_auc_pair_weighted"],
                "within_user_auc_macro": test["within_user_auc_macro"],
                "n_users_eval": test["n_users_eval"],
                "n_pairs": test["n_pairs"],
                "inference": test["inference"],
                "note": "AKT-inspired 变体；协议、复现元数据与学习者级推断诊断已验证，checkpoint 仅由 learner-disjoint validation 选择",
            }
            print(f"    AKT-inspired held-out test AUC {test['auc']}  "
                  f"pair-weighted within-user={test['within_user_auc_pair_weighted']}  "
                  f"learner-macro={test['within_user_auc_macro']}")
            print(f"    相对层 3 的增量：AUC {test['auc'] - results['L3_time_window']['auc']:+.4f}")
    else:
        results["L4_akt"] = {
            "status": "not_evaluated",
            "note": "未找到默认 tag=item_hist 的新协议 AKT-inspired 结果；请先运行 scripts/20_akt_duolingo.py --tag item_hist",
        }

    out = {
        "positive_rate": round(base_rate, 4),
        "ladder": results,
        "comparisons": comparison_diagnostics,
        "reproducibility": {
            "schema_version": 1,
            "git_revision": git_revision(ROOT),
            "run_command": [sys.executable, *sys.argv],
            "experiment_config": {
                "seed": SEED,
                "item_target_encoding": {"method": "user_group_k_fold_cross_fit", "n_splits": 5, "seed": SEED},
                "logistic_regression": {"max_iter": 1000, "C": 1.0},
                "hist_gradient_boosting": {"max_iter": 300, "learning_rate": 0.08, "max_depth": 6, "random_state": SEED},
                "test_evaluations_per_model": 1,
                "learner_cluster_bootstrap": {
                    "resamples": INFERENCE_RESAMPLES,
                    "seed": SEED,
                    "confidence_level": 0.95,
                    "ece_bins": 10,
                    "intervals": [
                        "within_user_auc_pair_weighted",
                        "within_user_auc_learner_macro",
                        "brier",
                        "log_loss",
                        "ece_equal_width",
                    ],
                },
                "test_evaluation_scope": "all rows after feature availability filtering",
                "hyperparameters_prespecified": True,
            },
            "data_manifest": {
                "raw": file_manifest(raw_csv_path, ROOT),
                "download_manifest": file_manifest(download_manifest_path, ROOT),
                "processed_summary": file_manifest(
                    ROOT / "data" / "processed" / "summary_duolingo.json", ROOT
                ),
                "train": file_manifest(TRAIN, ROOT),
                "test": file_manifest(TEST, ROOT),
                "typology": file_manifest(ROOT / "results" / "error_typology.csv", ROOT),
            },
            "source_provenance": source_provenance,
            "code_manifest": {
                "training_script": file_manifest(ROOT / "scripts" / "39_model_ladder.py", ROOT),
                "download_script": file_manifest(ROOT / "scripts" / "00_download.py", ROOT),
                "preprocess_script": file_manifest(ROOT / "scripts" / "01_preprocess.py", ROOT),
                "model_module": file_manifest(ROOT / "src" / "akt_model.py", ROOT),
                "features_module": file_manifest(ROOT / "src" / "features.py", ROOT),
                "metrics_module": file_manifest(ROOT / "src" / "metrics.py", ROOT),
                "protocol_module": file_manifest(ROOT / "src" / "research_protocol.py", ROOT),
                "requirements": file_manifest(ROOT / "requirements.txt", ROOT),
            },
            "split_manifest": {
                "train": stable_id_manifest(tr["user_id"].unique()),
                "test": stable_id_manifest(te["user_id"].unique()),
            },
            "inference": {
                "bootstrap_seed": SEED,
                "bootstrap_resamples": INFERENCE_RESAMPLES,
                "paired_model_comparisons": {
                    "method": "paired_percentile_cluster_bootstrap",
                    "unit": "user_id",
                    "resamples": INFERENCE_RESAMPLES,
                    "seed": SEED + 101,
                    "contrasts": ["L2_vs_L1", "L3_vs_L2", "L3_vs_L1"],
                },
                "confidence_level": 0.95,
                "ece_bins": 10,
            },
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "pytorch": str(torch.__version__),
                "device": "cpu",
            },
        },
        "note": ("层 0–3 用 HistGradientBoosting / 逻辑回归，层 4 仅在严格验证 protocol metadata 后接纳 AKT-inspired variant。"
                 "训练集 item_rate 使用按 user_id 分组的 cross-fitting；每个训练学习者的标签不参与自身 item_rate，测试 item_rate 只由完整训练集拟合。旧 AKT JSON 不符合新协议时会被显式跳过。"
                 "时间窗特征由相邻间隔反推（近似滚动窗口），见脚本注释。"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
