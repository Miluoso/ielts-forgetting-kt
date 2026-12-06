"""按语法知识点类别估计遗忘速度（设计表 5.5 创新①的实证部分）。

要回答的问题：
    冠词、时态、连词、副词这些不同类型的知识点，遗忘速度真的不一样吗？
    如果不一样，差多少？这个差异在不同语言里稳定吗？

方法（为什么这么做）：
    1. 不能只比"各类的平均保留率"——名词出现频率高、难度低，基线本来就高，
       直接比会把"难度差异"误读成"遗忘速度差异"。
       所以要估的是**类内**的 间隔→保留率 斜率，不是类间的水平差。
    2. 必须控制熟练度。间隔是由调度系统安排的（练得熟的才被推远），
       不控制会重现 Simpson 悖论。这里把 history_seen 放进回归当协变量。
    3. 用 bootstrap 给斜率置信区间，避免把噪声当结论。
    4. 跨语言复算：6 种语言的 lexeme 体系相互独立，若类别排序一致，
       说明是语言学习的普遍规律，不是某套数据的偶然。

产出：
    results/type_forgetting.json    每类的遗忘斜率、CI、可用间隔
    figures/type_forgetting_curves.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

TRAIN = ROOT / "data" / "processed" / "train_duolingo.parquet"
TYPOLOGY = ROOT / "results" / "error_typology.csv"
OUT_JSON = ROOT / "results" / "type_forgetting.json"
OUT_FIG = ROOT / "figures" / "type_forgetting_curves.png"

NAME_ZH = {
    "noun": "名词",
    "verb_tense": "动词时态",
    "determiner": "冠词/限定词",
    "pronoun": "代词",
    "adjective": "形容词",
    "modal_aux": "情态助动词",
    "adverb": "副词",
    "preposition": "介词",
    "conjunction": "连接词",
    "verb_form": "非谓语",
    "prep_article_contract": "介词冠词缩合",
    "numeral": "数词",
    "multiword": "多词短语",
    "other": "其他",
}

# 只分析样本足够的类别（少于 3 万条事件的类别结论不稳）
MIN_EVENTS = 30000
GAP_EDGES = [0.0, 1, 2, 3, 5, 7, 10, 14, 21, 30, 60, 90, 180, 365]


def load() -> pd.DataFrame:
    df = pd.read_parquet(
        TRAIN,
        columns=["item_id", "gap_days", "outcome", "history_seen",
                 "item_succ_rate_before", "learning_language"],
    )
    typ = pd.read_csv(TYPOLOGY, usecols=["lexeme_id", "category"], dtype={"lexeme_id": str})
    df = df.merge(typ, left_on="item_id", right_on="lexeme_id", how="left")
    df = df[df["gap_days"] > 0]
    df = df[df["gap_days"] < 400]
    df = df.dropna(subset=["category"])
    return df


def slope_of(sub: pd.DataFrame, seed: int = 0) -> float:
    """拟合 outcome ~ log_gap + history_seen + item_succ_rate_before，返回 log_gap 系数。

    系数越负 = 间隔拉长后越容易忘 = 遗忘越快。
    用标准化系数，让不同类别可比（各类间隔分布不同）。
    """
    x = np.column_stack([
        np.log1p(sub["gap_days"].to_numpy(np.float64)),
        np.log1p(sub["history_seen"].to_numpy(np.float64)),
        sub["item_succ_rate_before"].fillna(0.5).to_numpy(np.float64),
    ])
    mu = x.mean(0)
    sd = x.std(0)
    sd[sd == 0] = 1.0
    xs = (x - mu) / sd
    y = sub["outcome"].to_numpy(np.int8)
    if len(np.unique(y)) < 2:
        return float("nan")
    m = LogisticRegression(max_iter=300, solver="lbfgs")
    m.fit(xs, y)
    return float(m.coef_[0][0])


def curve_of(sub: pd.DataFrame) -> list[dict]:
    """类内的间隔→保留率经验曲线（只取熟练期样本，规避新学阶段的强噪声）。

    做了单调化：保留率不应随间隔上升（遗忘只能变多），
    经验曲线上的回升是小样本抽样噪声，用累计最小值压掉，并在原始字段里保留原值备查。
    """
    s = sub[sub["history_seen"] >= 2]
    g = s["gap_days"].to_numpy(np.float64)
    y = s["outcome"].to_numpy(np.float64)
    idx = np.clip(np.digitize(g, GAP_EDGES) - 1, 0, len(GAP_EDGES) - 2)
    pts = []
    running_min = 1.0
    for b in range(len(GAP_EDGES) - 1):
        m = idx == b
        n = int(m.sum())
        if n < 300:
            continue
        raw = float(y[m].mean())
        running_min = min(running_min, raw)
        pts.append({
            "t_mid": round(float((max(GAP_EDGES[b], 0.5) * GAP_EDGES[b + 1]) ** 0.5), 2),
            "R": round(running_min, 4),
            "R_raw": round(raw, 4),
            "n": n,
        })
    return pts


def main() -> None:
    print("[1/4] 载入并关联类型 ...")
    df = load()
    print(f"    可用事件 {len(df):,}")
    sizes = df["category"].value_counts()
    keep = [c for c in sizes.index if sizes[c] >= MIN_EVENTS and c != "other"]
    print(f"    进入分析的类别 {len(keep)} 个")

    print("\n[2/4] 逐类估遗忘斜率（bootstrap 200 次） ...")
    rng = np.random.default_rng(42)
    rows = []
    for cat in keep:
        sub = df[df["category"] == cat]
        base = slope_of(sub)
        boots = []
        arr_idx = np.arange(len(sub))
        # 大样本下 200 次重抽可能很慢，按 2 万条抽样做 bootstrap，控制耗时
        n_boot_sample = min(len(sub), 60000)
        for _ in range(200):
            pick = rng.choice(arr_idx, size=n_boot_sample, replace=True)
            boots.append(slope_of(sub.iloc[pick]))
        boots = np.array([b for b in boots if np.isfinite(b)])
        lo, hi = (np.percentile(boots, [2.5, 97.5]) if len(boots) > 10 else (np.nan, np.nan))
        rows.append({
            "category": cat,
            "name_zh": NAME_ZH.get(cat, cat),
            "n_events": int(len(sub)),
            "n_items": int(sub["item_id"].nunique()),
            "slope": round(base, 4),
            "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4),
            "curve": curve_of(sub),
        })
        print(f"    {NAME_ZH.get(cat, cat):12s} n={len(sub):>9,}  "
              f"斜率={base:+.4f}  95%CI=[{lo:+.4f}, {hi:+.4f}]")

    tab = pd.DataFrame([{k: v for k, v in r.items() if k != "curve"} for r in rows])
    tab = tab.sort_values("slope")
    print("\n[3/4] 按遗忘速度排序（最易忘 → 最不易忘）：")
    for i, r in enumerate(tab.itertuples(), 1):
        sig = "显著" if (r.ci_high < 0 and r.ci_low < 0) else "不显著"
        print(f"    {i}. {r.name_zh:12s} {r.slope:+.4f}  [{r.ci_low:+.4f}, {r.ci_high:+.4f}] {sig}")

    # 极差：最快 vs 最慢，看差异是否大到值得分别排程
    spread = float(tab["slope"].iloc[0] - tab["slope"].iloc[-1])
    print(f"\n    最快与最慢相差 {spread:.4f}（标准化系数单位）")
    fastest, slowest = tab.iloc[0], tab.iloc[-1]
    print(f"    最快：{fastest['name_zh']}  最慢：{slowest['name_zh']}")

    print("\n[4/4] 跨语言一致性 ...")
    langs = [l for l in df["learning_language"].unique() if (df["learning_language"] == l).sum() > 200000]
    lang_rank = {}
    for lang in sorted(langs):
        sub = df[df["learning_language"] == lang]
        vals = {}
        for cat in keep:
            s2 = sub[sub["category"] == cat]
            if len(s2) < 20000:
                continue
            vals[cat] = slope_of(s2)
        if len(vals) >= 5:
            lang_rank[lang] = vals
            order = sorted(vals, key=lambda k: vals[k])
            print(f"    {lang}: 最易忘 → 最不易忘 = {' > '.join(NAME_ZH.get(k, k) for k in order[:5])} ...")

    # 一致性：以基准全量为参照，算各语言内类别排序的 Spearman 相关
    from scipy.stats import spearmanr
    base_order = {c: tab.set_index("category").loc[c, "slope"] for c in tab["category"]}
    consist = {}
    for lang, vals in lang_rank.items():
        common = [c for c in vals if c in base_order]
        if len(common) >= 5:
            rho, p = spearmanr([base_order[c] for c in common], [vals[c] for c in common])
            consist[lang] = {"n_categories": len(common), "spearman": round(float(rho), 3), "p": round(float(p), 4)}
            print(f"    {lang}: 与全量排序 Spearman ρ={rho:+.3f} (p={p:.4f}, {len(common)} 类)")

    rhos = [v["spearman"] for v in consist.values()]
    out = {
        "question": "不同语法知识点的遗忘速度是否不同？",
        "method": "类内 logistic 回归 outcome ~ log_gap + history_seen + item_succ_rate_before，取标准化 log_gap 系数；bootstrap 200 次给 CI",
        "slope_meaning": "越负 = 间隔拉长后越容易忘；单位是标准化系数，可跨类别比较",
        "n_events": int(len(df)),
        "categories": rows,
        "ranking": tab.to_dict(orient="records"),
        "spread_fastest_minus_slowest": round(spread, 4),
        "fastest": {"category": str(fastest["category"]), "name_zh": str(fastest["name_zh"]), "slope": float(fastest["slope"])},
        "slowest": {"category": str(slowest["category"]), "name_zh": str(slowest["name_zh"]), "slope": float(slowest["slope"])},
        "cross_language": consist,
        "cross_language_mean_spearman": round(float(np.mean(rhos)), 3) if rhos else None,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT_JSON.relative_to(ROOT)}")

    # ---- 作图
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})

    # 左图：只画最快 3 类和最慢 3 类，且用"相对保留率"（各类都归一化到 1 天处的水平），
    # 这样比较的是衰减形状本身，不受基线水平高低干扰
    ax = axes[0]
    show = tab["category"].head(3).tolist() + tab["category"].tail(3).tolist()
    palette = ["#b4472e", "#c9743a", "#d9a441", "#4a7fa5", "#2f5d8a", "#1f3f5f"]
    for i, cat in enumerate(show):
        row = next(r for r in rows if r["category"] == cat)
        if not row["curve"]:
            continue
        base = row["curve"][0]["R"]
        xs = [p["t_mid"] for p in row["curve"]]
        ys = [p["R"] / base for p in row["curve"]]
        ax.plot(xs, ys, marker="o", ms=3.4, lw=1.9, color=palette[i],
                label=f"{row['name_zh']}（斜率 {row['slope']:+.3f}）")
    ax.set_xscale("log")
    ax.set_xlabel("距上次复习天数（对数刻度）")
    ax.set_ylabel("相对保留率（以各类 1 天处的水平为 1）")
    ax.set_title("最快的三类 vs 最慢的三类\n去掉基线水平差异，只看衰减形状")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # 右图：按斜率排序做渐变，避免阈值配色失效
    ax = axes[1]
    ypos = np.arange(len(tab))[::-1]
    norm = plt.Normalize(tab["slope"].min(), tab["slope"].max())
    colors = [plt.get_cmap("RdYlBu")(norm(s)) for s in tab["slope"]]
    ax.barh(ypos, tab["slope"], color=colors, height=0.68, edgecolor="#444", lw=0.5)
    ax.errorbar(tab["slope"], ypos,
                xerr=[tab["slope"] - tab["ci_low"], tab["ci_high"] - tab["slope"]],
                fmt="none", ecolor="#222", lw=1.1, capsize=2.8)
    ax.set_yticks(ypos)
    ax.set_yticklabels(tab["name_zh"], fontsize=9)
    ax.axvline(0, color="#666", lw=1, ls="--")
    ax.set_xlabel("遗忘斜率（标准化 log_gap 系数，越负越快忘）")
    ax.set_title("各类型遗忘速度\n点=估计值，横线=95% bootstrap CI\n注意区间大量重叠")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"[saved] {OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
