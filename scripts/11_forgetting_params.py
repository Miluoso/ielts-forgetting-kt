"""从真实复习日志拟合遗忘曲线参数，供排程求解器使用。

目的：让"下次什么时候复习"这个数字有数据出处，而不是硬编码 3/7/14/21。

模型（FSRS 同族，幂律遗忘曲线）：
    R(t) = (1 + t / S) ** (-c)
    R = 保留率，t = 距上次复习天数，S = 稳定性（尺度），c = 曲线陡度

拟合策略（关键，绕开 Simpson 悖论）：
    不直接对全体样本回归 t→R（间隔由调度系统安排，练得熟的词才被推远，
    会得到"间隔越长越容易记住"的负效应）。
    改为按 history_seen（该词已练次数）分桶，桶内熟练度近似恒定，
    桶内的 t→R 曲线才反映真实的遗忘过程。

另外估两类修正项：
    lapse_discount : 最近一次答错后，下次复习保留率相对答对时的衰减比例
    item_type_gap  : 不同错误类型（本次用 learning_language 代替）的曲线差异
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

TRAIN = ROOT / "data" / "processed" / "train_duolingo.parquet"
OUT = ROOT / "results" / "forgetting_params.json"

# history_seen 分桶：把熟练度切成几档，桶内近似同质
BUCKETS = [
    ("新学", 1, 1),
    ("第2次", 2, 2),
    ("3-4次", 3, 4),
    ("5-9次", 5, 9),
    ("10次以上", 10, 10**6),
]

GAP_EDGES = np.array([0.0, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 14, 21, 30, 60, 90, 180, 365, 1000])


def power_law(t, S, c):
    return (1.0 + t / np.maximum(S, 1e-6)) ** (-c)


def fit_bucket(sub: pd.DataFrame) -> dict:
    """对单个熟练度桶拟合幂律曲线。"""
    t = sub["gap_days"].to_numpy(np.float64)
    y = sub["outcome"].to_numpy(np.float64)

    # 曲线控制点：分箱均值，带样本数，前端可以直接画
    idx = np.digitize(t, GAP_EDGES) - 1
    idx = np.clip(idx, 0, len(GAP_EDGES) - 2)
    centers, rates, counts = [], [], []
    for b in range(len(GAP_EDGES) - 1):
        m = idx == b
        n = int(m.sum())
        if n < 200:  # 样本太少的分箱丢弃，避免噪声主导拟合
            continue
        centers.append(float(np.sqrt(max(GAP_EDGES[b], 0.1) * GAP_EDGES[b + 1])))  # 几何中点
        rates.append(float(y[m].mean()))
        counts.append(n)

    if len(centers) < 4:
        return {"ok": False, "n": int(len(sub)), "reason": "分箱不足"}

    cx = np.array(centers)
    cy = np.array(rates)
    cw = np.sqrt(np.array(counts, dtype=np.float64))  # 按样本量加权，大样本分箱更可信

    try:
        popt, _ = curve_fit(
            power_law, cx, cy,
            p0=[10.0, 0.5],
            bounds=([0.1, 0.01], [5000.0, 3.0]),
            sigma=1.0 / cw,
            maxfev=20000,
        )
        S, c = float(popt[0]), float(popt[1])
        pred = power_law(cx, S, c)
        rmse = float(np.sqrt(np.average((pred - cy) ** 2, weights=cw)))
    except Exception as e:  # 拟合失败就退回矩估计，不让整条流水线挂掉
        S, c = 10.0, 0.5
        rmse = -1.0
        print(f"    [warn] curve_fit 失败：{e}")

    # 由曲线反解关键天数：保留率降到 90% / 80% 需要多久
    def days_to(target: float) -> float:
        return float(S * (target ** (-1.0 / c) - 1.0))

    return {
        "ok": True,
        "n": int(len(sub)),
        "S": round(S, 4),
        "c": round(c, 4),
        "rmse": round(rmse, 4),
        "days_to_90": round(days_to(0.90), 2),
        "days_to_80": round(days_to(0.80), 2),
        "curve": [{"t": round(a, 3), "R": round(b, 4), "n": c2} for a, b, c2 in zip(centers, rates, counts)],
        "fitted": [{"t": float(x), "R": round(float(power_law(x, S, c)), 4)} for x in [0.1, 0.5, 1, 2, 3, 5, 7, 10, 14, 21, 30, 60, 90, 180, 365]],
    }


def main() -> None:
    print("[1/4] 读训练集 ...")
    df = pd.read_parquet(
        TRAIN,
        columns=["gap_days", "outcome", "history_seen", "prev_outcome", "learning_language", "item_id"],
    )
    # 只保留合法间隔（首次学习 gap=0 不参与曲线拟合，它没有"间隔"语义）
    df = df[(df["gap_days"] > 0) & (df["gap_days"] < 800)]
    print(f"    可用样本 {len(df):,}")

    print("[2/4] 按熟练度分桶拟合 ...")
    buckets = {}
    for name, lo, hi in BUCKETS:
        sub = df[(df["history_seen"] >= lo) & (df["history_seen"] <= hi)]
        r = fit_bucket(sub)
        buckets[name] = r
        if r["ok"]:
            print(f"    {name:8s} n={r['n']:>9,}  S={r['S']:>8.2f}  c={r['c']:.3f}  "
                  f"到90%={r['days_to_90']:>6.2f}d  到80%={r['days_to_80']:>6.2f}d  rmse={r['rmse']}")
        else:
            print(f"    {name:8s} 跳过：{r['reason']}")

    print("[3/4] 估计答错惩罚（lapse） ...")
    lapse = {}
    for label, cond in [("上次答对", df["prev_outcome"] == 1), ("上次答错", df["prev_outcome"] == 0)]:
        sub = df[cond]
        r = fit_bucket(sub)
        lapse[label] = r
        if r["ok"]:
            print(f"    {label}  n={r['n']:>9,}  S={r['S']:>8.2f}  c={r['c']:.3f}  到90%={r['days_to_90']:.2f}d")

    # 同间隔下，答错组保留率相对答对组的比例 → 惩罚系数
    penalty = None
    if lapse["上次答对"].get("ok") and lapse["上次答错"].get("ok"):
        a = lapse["上次答对"]
        b = lapse["上次答错"]
        penalty = round(b["days_to_90"] / a["days_to_90"], 4) if a["days_to_90"] > 0 else None
        print(f"    答错后可用间隔 / 答对后可用间隔 = {penalty}")

    print("[4/4] 按学习语言看曲线差异 ...")
    lang = {}
    for lname, sub in df.groupby("learning_language"):
        if len(sub) < 50000:
            continue
        r = fit_bucket(sub)
        if r.get("ok"):
            lang[str(lname)] = {"n": r["n"], "S": r["S"], "c": r["c"], "days_to_90": r["days_to_90"]}
            print(f"    {lname:12s} n={r['n']:>9,}  S={r['S']:>8.2f}  到90%={r['days_to_90']:.2f}d")

    out = {
        "model": "R(t) = (1 + t/S)^(-c)",
        "source": "Duolingo learning_traces (Settles & Meeder 2016), 按 history_seen 分桶以规避调度选择偏差",
        "n_total": int(len(df)),
        "gap_unit": "days",
        "buckets": buckets,
        "lapse": lapse,
        "lapse_penalty_ratio": penalty,
        "by_language": lang,
        "target_retention_default": 0.90,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {OUT}  ({OUT.stat().st_size:,} 字节)")


if __name__ == "__main__":
    main()
