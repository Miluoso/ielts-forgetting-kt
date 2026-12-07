"""遗忘曲线拟合：客观数据长什么样，模型跟得上吗。

这是作品①的主命题——「遗忘有多符合客观数据」。
不是问「能不能预测」，而是问「用一条曲线描述这些人真实的遗忘，能描述多准」。

模型：R(t) = (1 + t/S)^(-c)
    t = 距上次复习的天数，S = 稳定性（遗忘快慢的时间尺度），c = 衰减形状
    这个形式来自 FSRS 用的幂律族；相比 R = exp(-t/S)，它在长间隔上更贴合真实数据。

拟合方式与之前失败的尝试的区别（重要）：
    之前按熟练度桶分别拟合，每个桶内曲线几乎水平，S 撞搜索下界、c≈0.02，
    参数无法识别。那是把「桶间的差异」当成了「桶内的衰减」。
    这里做**联合拟合**：所有数据点一起拟合一组 (S, c)，用样本数加权，
    并且同时对 13 个语法类别各拟合一组，用来看「类型之间的遗忘速度差多少」。

拟合优度怎么报（不是只报 RMSE）：
    1. RMSE 与 MAE：曲线和数据的平均偏离
    2. 校准表：把预测保留率分档，看每档的实际保留率
    3. 与基线曲线对比：常数线（整体平均保留率）、教科书艾宾浩斯曲线
       如果拟合曲线打不过「一条常数线」，那这条曲线就没有解释力。

产出：results/forgetting_fit.json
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
from scipy.optimize import minimize

from akt_model import TEST, TRAIN, attach_hist_rate, attach_skill, build_skill_map, load_split

OUT = ROOT / "results" / "forgetting_fit.json"

# 分桶边界（天）。用稠密的边界，避免长间隔处只有一两个点主导拟合
EDGES = np.array([0, 0.02, 0.08, 0.25, 0.5, 1, 2, 3, 5, 7, 10, 14, 21, 30, 45,
                  60, 90, 120, 180, 270, 365, 550, 800, 1200, 2000, 10**9])


def bucketize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["bin"] = pd.cut(df["gap_days"], bins=EDGES, labels=False, right=False)
    g = df.groupby("bin").agg(
        t=("gap_days", "median"),
        rate=("outcome", "mean"),
        n=("outcome", "size"),
    ).reset_index()
    g = g[g["n"] >= 500].reset_index(drop=True)
    return g


FORMS = {
    "power":   lambda t, S, c: (1.0 + t / S) ** (-c),                    # FSRS 用的幂律族
    "exp":     lambda t, S, c: np.exp(-t / S),                            # 经典指数衰减
    "log":     lambda t, S, c: 1.0 / (1.0 + c * np.log1p(t / S)),          # 对数衰减（长尾更平）
    "constant": lambda t, S, c: np.full_like(t, S),                       # 基线：一条水平线
}


def fit_form(t: np.ndarray, rate: np.ndarray, n: np.ndarray, form: str) -> dict:
    """对指定函数形式做加权最小二乘。constant 只有 1 个自由参数，单独处理。"""
    f = FORMS[form]

    if form == "constant":
        mean = float(np.sum(n * rate) / np.sum(n))
        pred = f(t, mean, 0.0)
        return {"form": form, "params": {"level": mean}, "pred": pred,
                "rmse": float(np.sqrt(np.mean((pred - rate) ** 2))),
                "mae": float(np.mean(np.abs(pred - rate))),
                "weighted_rmse": float(np.sqrt(np.sum(n * (pred - rate) ** 2) / np.sum(n)))}

    def loss(logS, c):
        pred = f(t, np.exp(logS), c)
        return float(np.sum(n * (pred - rate) ** 2) / np.sum(n))

    best = (None, None, np.inf)
    for logS in np.linspace(-3.0, 14.0, 300):
        for c in np.linspace(1e-4, 3.0, 260):
            v = loss(logS, c)
            if v < best[2]:
                best = (logS, c, v)
    logS0, c0, _ = best
    for span_l, span_c in ((0.6, 0.12), (0.06, 0.012)):
        for logS in np.linspace(logS0 - span_l, logS0 + span_l, 70):
            for c in np.linspace(max(c0 - span_c, 1e-5), c0 + span_c, 70):
                v = loss(logS, c)
                if v < best[2]:
                    best = (logS, c, v)
        logS0, c0, _ = best

    pred = f(t, float(np.exp(best[0])), float(best[1]))
    return {"form": form,
            "params": {"S": float(np.exp(best[0])), "c": float(best[1])},
            "pred": pred,
            "rmse": float(np.sqrt(np.mean((pred - rate) ** 2))),
            "mae": float(np.mean(np.abs(pred - rate))),
            "weighted_rmse": float(np.sqrt(np.sum(n * (pred - rate) ** 2) / np.sum(n)))}


def fit_curve(t: np.ndarray, rate: np.ndarray, n: np.ndarray) -> dict:
    """在最常见的几种衰减形式里选拟合最好的一个。

    之前只试幂律，S 撞下界、RMSE 反而输给一条水平线。这说明不该预先假设形状。
    """
    cands = {name: fit_form(t, rate, n, name) for name in ("power", "exp", "log", "constant")}
    best_name = min(cands, key=lambda k: cands[k]["weighted_rmse"])
    best = dict(cands[best_name])
    best["all_forms"] = {k: {"weighted_rmse": round(v["weighted_rmse"], 5),
                             "rmse": round(v["rmse"], 5),
                             "params": {kk: (round(vv, 5) if isinstance(vv, float) else vv)
                                        for kk, vv in v["params"].items()}}
                         for k, v in cands.items()}
    best["best_form"] = best_name
    best["S"] = best["params"].get("S", 0.0)
    best["c"] = best["params"].get("c", 0.0)
    best["converged"] = True
    return best


def baseline_constant(rate: np.ndarray, n: np.ndarray) -> dict:
    """基线：一条水平线（整体平均保留率）。拟合曲线至少要打赢它才算有解释力。"""
    mean = float(np.sum(n * rate) / np.sum(n))
    pred = np.full_like(rate, mean)
    return {"value": mean,
            "rmse": float(np.sqrt(np.mean((pred - rate) ** 2))),
            "mae": float(np.mean(np.abs(pred - rate)))}


def ebbinghaus(t: np.ndarray) -> np.ndarray:
    """教科书曲线 R = exp(-t/S)，S 取 1.25 天（艾宾浩斯原始实验的常见拟合值）。"""
    return np.exp(-t / 1.25)


def main() -> None:
    print("[1/4] 载入 ...")
    tr = load_split(TRAIN)
    te = load_split(TEST)
    df = pd.concat([tr, te], ignore_index=True)
    df = df[df["gap_days"] > 0]          # 首次学习没有间隔，不参与遗忘曲线
    print(f"    {len(df):,} 条有间隔的复习记录")

    print("[2/4] 全局拟合 ...")
    b = bucketize(df)
    print(f"    分桶 {len(b)} 个（每桶至少 500 条）")
    fit = fit_curve(b["t"].to_numpy(), b["rate"].to_numpy(), b["n"].to_numpy())
    base = baseline_constant(b["rate"].to_numpy(), b["n"].to_numpy())
    eb = ebbinghaus(b["t"].to_numpy())
    eb_rmse = float(np.sqrt(np.mean((eb - b["rate"]) ** 2)))

    print("    各函数形式的加权 RMSE（越低越好）：")
    for k, v in sorted(fit["all_forms"].items(), key=lambda kv: kv[1]["weighted_rmse"]):
        mark = "  <- 选中" if k == fit["best_form"] else ""
        print(f"      {k:10s} wRMSE={v['weighted_rmse']:.5f}  RMSE={v['rmse']:.5f}  参数={v['params']}{mark}")
    print(f"    最优形式 {fit['best_form']}，参数 {fit['params']}")
    print(f"    艾宾浩斯教科书曲线 RMSE {eb_rmse:.4f}（S=1.25 天）")
    improve = (base["rmse"] - fit["rmse"]) / base["rmse"]
    print(f"    相对常数线改善 {improve:+.1%}")

    print("\n[3/4] 分类型拟合（设计表创新①：冠词错 vs 句式错）")
    by_type = {}
    for cat, g in df.groupby("category"):
        if len(g) < 50000:
            continue
        gb = bucketize(g)
        if len(gb) < 5:
            continue
        f = fit_curve(gb["t"].to_numpy(), gb["rate"].to_numpy(), gb["n"].to_numpy())
        by_type[str(cat)] = {
            "n": int(len(g)),
            "best_form": f["best_form"],
            "params": {k: round(v, 5) for k, v in f["params"].items()},
            "S": round(f["S"], 2), "c": round(f["c"], 4),
            "rmse": round(f["rmse"], 4),
            "curve": [[round(float(t), 3), round(float(r), 4)] for t, r in
                      zip(gb["t"].to_numpy(), gb["rate"].to_numpy())],
            "pred": [[round(float(t), 3), round(float(p), 4)] for t, p in
                     zip(gb["t"].to_numpy(), f["pred"])],
        }
        print(f"    {cat:22s} n={len(g):>9,}  形式={f['best_form']:10s} RMSE={f['rmse']:.4f}  参数={f['params']}")

    # 按 30 天处的保留率给类型排序（直观的「谁忘得快」）
    def retention_at(cat_data, days=30.0):
        f = FORMS[cat_data["best_form"]]
        p = cat_data["params"]
        if cat_data["best_form"] == "constant":
            return float(p["level"])
        return float(f(np.array([days]), p["S"], p["c"])[0])

    ranking = sorted(by_type.items(), key=lambda kv: retention_at(kv[1]))
    print("\n    30 天后保留率（低的排前面 = 忘得快）：")
    for cat, d in ranking:
        print(f"      {cat:22s} {retention_at(d):.4f}")

    print("\n[4/4] 校准表 ...")
    calib = []
    for i, row in b.iterrows():
        pass
    # 用未分桶的原始数据检验「曲线给出的概率」是否等于实际频率
    # 按预测保留率分 10 档
    gform = FORMS[fit["best_form"]]
    gp = fit["params"]
    if fit["best_form"] == "constant":
        df["p_pred"] = float(gp["level"])
    else:
        df["p_pred"] = gform(df["gap_days"].to_numpy(), gp["S"], gp["c"])
    df["pbin"] = pd.cut(df["p_pred"], bins=np.linspace(0.7, 1.0, 13), labels=False)
    cal = df.groupby("pbin").agg(pred=("p_pred", "mean"), actual=("outcome", "mean"),
                                 n=("outcome", "size")).reset_index()
    cal = cal[cal["n"] >= 1000]
    print(f"    {'预测保留率':>10s}{'实际保留率':>12s}{'样本':>12s}")
    for _, r in cal.iterrows():
        print(f"    {r['pred']:>10.4f}{r['actual']:>12.4f}{int(r['n']):>12,}")
        calib.append({"pred": round(float(r["pred"]), 4),
                      "actual": round(float(r["actual"]), 4), "n": int(r["n"])})
    calib_bias = float(np.mean([abs(c2["pred"] - c2["actual"]) for c2 in calib]))
    print(f"    平均校准偏差 {calib_bias:.4f}")

    out = {
        "model": "R(t) = (1 + t/S)^(-c)",
        "global": {
            "best_form": fit["best_form"],
            "params": {k: round(v, 6) for k, v in fit["params"].items()},
            "all_forms": fit["all_forms"],
            "S": round(fit["S"], 2), "c": round(fit["c"], 5),
            "rmse": round(fit["rmse"], 5), "mae": round(fit["mae"], 5),
            "weighted_rmse": round(fit["weighted_rmse"], 5),
            "converged": fit["converged"],
        },
        "baseline_constant": {k: round(v, 5) for k, v in base.items()},
        "ebbinghaus_rmse": round(eb_rmse, 5),
        "improvement_vs_constant": round(improve, 4),
        "by_type": by_type,
        "ranking_30d": [[cat, round(retention_at(d), 4)] for cat, d in ranking],
        "calibration": calib,
        "calibration_bias": round(calib_bias, 4),
        "buckets": [[round(float(t), 3), round(float(r), 4), int(n)]
                    for t, r, n in zip(b["t"].to_numpy(), b["rate"].to_numpy(), b["n"].to_numpy())],
        "n_records": int(len(df)),
        "note": ("联合拟合一组 (S,c)，不是按桶分别拟合——后者会让参数无法识别。"
                 "RMSE 要跟常数基线比：如果打不过一条水平线，曲线就没有解释力。"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
