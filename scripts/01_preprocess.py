"""01 预处理：原始日志 -> 干净建模表 -> 按学习者切分。

用法：
    python scripts/01_preprocess.py --source duolingo --max-users 2000
    python scripts/01_preprocess.py --source duolingo            # 全量

产出：
    data/interim/events_<source>.parquet    标准事件表 + 派生特征（切分前）
    data/processed/{train,test}_<source>.parquet
    data/processed/summary_<source>.json    关键统计（README 的"数据"段素材）

三个必须做对的清洗决策（每一步都在 summary 里留痕）：
1. 剔除同会话内重复（delta < 10 分钟）：那不是间隔复习，是短时机械重复，
   混进来会把"间隔→遗忘"的曲线压平，得出"复习越频繁越好"的假结论。
2. 默认剔除部分正确（0 < p_recall < 1）：目标是"全对 session vs 全错 session"。
   --keep-partial 会把部分正确 session 保留为 outcome=0，形成不同的"全对 vs 非全对"目标，
   不是把它们变成单次回忆结果或连续敏感性分析。
3. 异常间隔（> 3650 天）视为录入错误。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / ".pydeps", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd

from features import add_sequence_features, group_split_by_user
from loaders import load_duolingo
from research_protocol import file_manifest, verify_download_manifest

GAP_BINS = [0, 0.25, 1, 2, 3, 7, 14, 30, 60, 90, 180, 365, 3650]


def gap_curve(df: pd.DataFrame, label: str = "") -> pd.Series:
    b = pd.cut(df["gap_days"], bins=GAP_BINS, right=False)
    g = df.groupby(b, observed=True)["outcome"].agg(mean="mean", n="size")
    g["forget_rate"] = 1 - g["mean"]
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["duolingo"], default="duolingo")
    ap.add_argument("--max-users", type=int, default=None)
    ap.add_argument("--nrows", type=int, default=None)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--allow-unverified-source",
        action="store_true",
        help="仅用于探索性旧数据；允许没有 Dataverse 下载 manifest 的原始 CSV（结果将明确标记未验证）",
    )
    ap.add_argument("--keep-short-gap", action="store_true",
                    help="保留同会话重复（默认剔除），用于敏感性对比")
    ap.add_argument("--keep-partial", action="store_true",
                    help="保留部分正确的 session；这些行仍标记 outcome=0（非全对），不是单次遗忘标签")
    args = ap.parse_args()

    for d in ("data/raw", "data/interim", "data/processed", "figures"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)

    raw_path = ROOT / "data" / "raw" / "learning_traces.13m.csv"
    download_manifest_path = ROOT / "data" / "raw" / "duolingo_download_manifest.json"
    try:
        verified_source = verify_download_manifest(
            raw_path, download_manifest_path, ROOT
        )
        source_provenance = {
            "verified": True,
            "persistent_id": verified_source["persistent_id"],
            "version_number": verified_source["version_number"],
            "raw_file_sha256": verified_source["raw_file"]["sha256"],
            "raw_file_size_bytes": verified_source["raw_file"]["size_bytes"],
            "download_manifest_sha256": verified_source["download_manifest"]["sha256"],
        }
    except (FileNotFoundError, ValueError) as exc:
        if not args.allow_unverified_source:
            raise SystemExit(
                f"原始数据 provenance 未通过验证：{exc}。"
                "请先运行 scripts/00_download.py，审阅 Dataverse Terms 后下载；"
                "旧数据如仅作探索，可显式传入 --allow-unverified-source。"
            )
        raw_manifest = file_manifest(raw_path, ROOT)
        source_provenance = {
            "verified": False,
            "reason": str(exc),
            "persistent_id": None,
            "version_number": None,
            "raw_file_sha256": raw_manifest["sha256"],
            "raw_file_size_bytes": raw_manifest["size_bytes"],
            "download_manifest_sha256": None,
        }

    t0 = time.time()
    df = load_duolingo(str(raw_path),
                       nrows=args.nrows, max_users=args.max_users, seed=args.seed)
    print(f"[load] {len(df):,} 行, {df['user_id'].nunique():,} 学习者, {time.time()-t0:.1f}s")

    n0 = len(df)
    df = df.drop_duplicates(subset=["user_id", "item_id", "t_days", "elapsed_days"], keep="first")
    n_dup = n0 - len(df)

    n_before_short = len(df)
    if not args.keep_short_gap:
        df = df[df["is_short_gap"] == 0]
    n_short = n_before_short - len(df)

    n_partial_total = int(df["is_partial"].sum())
    n_before_partial = len(df)
    if not args.keep_partial:
        df = df[df["is_partial"] == 0]
    n_partial = n_before_partial - len(df)
    n_partial_kept = n_partial_total - n_partial

    n_before_gap = len(df)
    df = df[~(df["elapsed_days"] > 3650)]
    n_badgap = n_before_gap - len(df)
    df = df.reset_index(drop=True)
    print(f"[clean] 去重 {n_dup:,} | 同会话重复 {n_short:,} | 部分正确 {n_partial:,} "
          f"| 异常间隔 {n_badgap:,} -> 剩余 {len(df):,}")

    t1 = time.time()
    df = add_sequence_features(df)
    print(f"[features] {time.time()-t1:.1f}s")

    modelable = (df["n_reviews_before"] > 0) & (df["elapsed_days"] >= 0)
    print(f"[filter] 可建模事件 {int(modelable.sum()):,} / {len(df):,} "
          f"({modelable.mean()*100:.1f}%)")

    train, test = group_split_by_user(df, test_size=args.test_size, seed=args.seed)
    mtr = (train["n_reviews_before"] > 0) & (train["elapsed_days"] >= 0)
    mte = (test["n_reviews_before"] > 0) & (test["elapsed_days"] >= 0)

    df.to_parquet(ROOT / f"data/interim/events_{args.source}.parquet", index=False)
    train[mtr].to_parquet(ROOT / f"data/processed/train_{args.source}.parquet", index=False)
    test[mte].to_parquet(ROOT / f"data/processed/test_{args.source}.parquet", index=False)

    dfm = df[modelable]
    curve = gap_curve(dfm)

    # 分层：按历史练习次数分组，剥离"熟练度"混杂后再看间隔效应
    dfm = dfm.copy()
    dfm["exp_bucket"] = pd.cut(dfm["n_reviews_before"], bins=[0, 5, 20, 50, 200, 10**9],
                               labels=["1-5", "6-20", "21-50", "51-200", "200+"])
    stratified = {}
    for b, sub in dfm.groupby("exp_bucket", observed=True):
        c = gap_curve(sub)
        stratified[str(b)] = {str(i): {"forget_rate": float(r["forget_rate"]), "n": int(r["n"])}
                              for i, r in c.iterrows()}

    event_time_utc = {
        "start": (
            pd.to_datetime(float(df["event_ts"].min()), unit="s", utc=True).isoformat()
            if len(df) else None
        ),
        "end": (
            pd.to_datetime(float(df["event_ts"].max()), unit="s", utc=True).isoformat()
            if len(df) else None
        ),
        "stored_field": "event_ts",
        "stored_unit": "Unix seconds (UTC)",
        "relative_feature_clock": "t_days is measured from each learner's first event",
    }

    summary = {
        "source": args.source,
        "source_provenance": source_provenance,
        "event_time_utc": event_time_utc,
        "config": {"keep_short_gap": args.keep_short_gap, "keep_partial": args.keep_partial,
                   "test_size": args.test_size, "seed": args.seed},
        "target_definition": (
            "perfect_lexeme_session_vs_incorrect_session"
            if not args.keep_partial
            else "perfect_lexeme_session_vs_not_perfect_session"
        ),
        "target_unit": "one learner-lexeme session aggregate (not one delayed recall attempt)",
        "partial_rows": {
            "input": int(n_partial_total),
            "kept": int(n_partial_kept),
            "removed": int(n_partial),
            "when_kept": "coded outcome=0 because the session was not perfectly correct",
        },
        "cleaning": {"dup_removed": int(n_dup), "short_gap_removed": int(n_short),
                     "partial_removed": int(n_partial), "bad_gap_removed": int(n_badgap)},
        "rows_total": int(len(df)),
        "rows_modelable": int(modelable.sum()),
        "users": int(df["user_id"].nunique()),
        "items": int(df["item_id"].nunique()),
        "forget_rate_overall": float(1 - dfm["outcome"].mean()),
        "median_gap_days": float(dfm["gap_days"].median()),
        "p90_gap_days": float(dfm["gap_days"].quantile(0.9)),
        "split": {"train_users": int(train["user_id"].nunique()),
                  "test_users": int(test["user_id"].nunique()),
                  "train_rows": int(mtr.sum()), "test_rows": int(mte.sum())},
        "gap_curve": {str(i): {"forget_rate": float(r["forget_rate"]), "n": int(r["n"])}
                      for i, r in curve.iterrows()},
        "gap_curve_by_experience": stratified,
    }
    (ROOT / f"data/processed/summary_{args.source}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Q1 间隔分桶 · 遗忘率（控制熟练度前，仅作参照）===")
    for idx, r in curve.iterrows():
        print(f"  {str(idx):<16} 遗忘率={r['forget_rate']:.4f}  n={int(r['n']):>10,}")

    print("\n=== Q1 分层后的间隔效应（按历史练习次数分层）===")
    hdr = "  {:<10}".format("间隔桶") + "".join(f"{b:>12}" for b in stratified)
    print(hdr)
    all_bins = list(curve.index)
    for b in all_bins:
        row = f"  {str(b):<10}"
        for k in stratified:
            v = stratified[k].get(str(b))
            row += f"{(v['forget_rate'] if v else float('nan')):>12.4f}"
        print(row)

    print(f"\n总体遗忘率: {summary['forget_rate_overall']:.4f}")
    print(f"训练学习者 {summary['split']['train_users']:,} / 测试学习者 {summary['split']['test_users']:,}")
    print(f"训练行 {summary['split']['train_rows']:,} / 测试行 {summary['split']['test_rows']:,}")
    print(f"总耗时 {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
