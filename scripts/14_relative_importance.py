"""三个因素放在同一个模型里比重要性：间隔、熟练度、知识点类型。

为什么必须放一起比：
    分开算只能各自说"有效应"，说不出"哪个更要紧"。
    之前的消融（脚本 04）已经显示 user_succ_rate_before 的重要性是 log_gap 的 6.3 倍，
    但那是 GBDT 的分裂增益，不是同一尺度上的可比量。
    这里用标准化 logistic 系数 + 逐组剔除的 ΔAUC 两种口径交叉验证。

三组特征：
    gap      : log(间隔天数)            —— "隔了多久"
    prof     : log(复习次数), 知识点历史正确率, 学习者历史正确率 —— "练得多熟"
    type     : 知识点语法类别 one-hot    —— "错的是哪一类"

产出：
    results/relative_importance.json
    figures/relative_importance.png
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
from sklearn.metrics import roc_auc_score

TRAIN = ROOT / "data" / "processed" / "train_duolingo.parquet"
TYPOLOGY = ROOT / "results" / "error_typology.csv"
OUT_JSON = ROOT / "results" / "relative_importance.json"
OUT_FIG = ROOT / "figures" / "relative_importance.png"

N_SAMPLE = 1_500_000
SEED = 42

NAME_ZH = {
    "noun": "名词", "verb_tense": "动词时态", "determiner": "冠词/限定词",
    "pronoun": "代词", "adjective": "形容词", "modal_aux": "情态助动词",
    "adverb": "副词", "preposition": "介词", "conjunction": "连接词",
    "verb_form": "非谓语", "prep_article_contract": "介词冠词缩合",
    "numeral": "数词", "multiword": "多词短语", "other": "其他",
}


def build() -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    df = pd.read_parquet(
        TRAIN,
        columns=["item_id", "gap_days", "outcome", "history_seen",
                 "item_succ_rate_before", "user_succ_rate_before", "learning_language"],
    )
    typ = pd.read_csv(TYPOLOGY, usecols=["lexeme_id", "category"], dtype={"lexeme_id": str})
    df = df.merge(typ, left_on="item_id", right_on="lexeme_id", how="left")
    df = df[(df["gap_days"] > 0) & (df["gap_days"] < 400)].dropna(subset=["category"])
    if len(df) > N_SAMPLE:
        df = df.sample(N_SAMPLE, random_state=SEED)
    print(f"    建模样本 {len(df):,}")

    gap = np.log1p(df["gap_days"].to_numpy(np.float64)).reshape(-1, 1)
    prof = np.column_stack([
        np.log1p(df["history_seen"].to_numpy(np.float64)),
        df["item_succ_rate_before"].fillna(0.5).to_numpy(np.float64),
        df["user_succ_rate_before"].fillna(0.5).to_numpy(np.float64),
    ])
    cats = sorted(df["category"].unique())
    onehot = np.zeros((len(df), len(cats)), np.float64)
    ci = {c: i for i, c in enumerate(cats)}
    onehot[np.arange(len(df)), df["category"].map(ci).to_numpy()] = 1.0
    y = df["outcome"].to_numpy(np.int8)
    return gap, prof, onehot, y, cats


def fit_auc(parts: list[np.ndarray], y: np.ndarray, train_mask: np.ndarray):
    x = np.hstack(parts)
    mu, sd = x[train_mask].mean(0), x[train_mask].std(0)
    sd[sd == 0] = 1.0
    xs = (x - mu) / sd
    m = LogisticRegression(max_iter=400, solver="lbfgs")
    m.fit(xs[train_mask], y[train_mask])
    auc = roc_auc_score(y[~train_mask], m.predict_proba(xs[~train_mask])[:, 1])
    coefs = m.coef_[0] / sd  # 还原到原始单位，便于跨组比较
    return float(auc), coefs, m.coef_[0]


def main() -> None:
    print("[1/4] 构造特征 ...")
    gap, prof, onehot, y, cats = build()

    # 按学习者切分的近似：随机切行在这里只用于相对比较（不报绝对性能结论），
    # 绝对 AUC 结论以脚本 04 的跨学习者切分为准。
    rng = np.random.default_rng(SEED)
    mask = rng.random(len(y)) < 0.8

    print("[2/4] 逐组剔除 ΔAUC ...")
    combos = {
        "全部（间隔+熟练度+类型）": [gap, prof, onehot],
        "去掉类型": [gap, prof],
        "去掉熟练度": [gap, onehot],
        "去掉间隔": [prof, onehot],
        "只有间隔": [gap],
        "只有熟练度": [prof],
        "只有类型": [onehot],
    }
    res = {}
    for name, parts in combos.items():
        auc, _, std_coef = fit_auc(parts, y, mask)
        res[name] = {"auc": round(auc, 4), "n_features": int(sum(p.shape[1] for p in parts))}
        print(f"    {name:22s} AUC={auc:.4f}  ({res[name]['n_features']} 特征)")

    full = res["全部（间隔+熟练度+类型）"]["auc"]
    drop_type = full - res["去掉类型"]["auc"]
    drop_prof = full - res["去掉熟练度"]["auc"]
    drop_gap = full - res["去掉间隔"]["auc"]
    print(f"\n    剔除损失：类型 {drop_type:+.4f} / 熟练度 {drop_prof:+.4f} / 间隔 {drop_gap:+.4f}")

    print("\n[3/4] 标准化系数（同一尺度，可直接比大小）...")
    x = np.hstack([gap, prof, onehot])
    mu, sd = x[mask].mean(0), x[mask].std(0)
    sd[sd == 0] = 1.0
    xs = (x - mu) / sd
    m = LogisticRegression(max_iter=400, solver="lbfgs")
    m.fit(xs[mask], y[mask])
    names = ["log(间隔)", "log(复习次数)", "知识点历史正确率", "学习者历史正确率"] + [f"类型={NAME_ZH.get(c, c)}" for c in cats]
    coefs = m.coef_[0]
    order = np.argsort(np.abs(coefs))[::-1]
    print("    按 |标准化系数| 排序（前 12）：")
    for i in order[:12]:
        print(f"      {names[i]:20s} {coefs[i]:+.4f}")

    # 组级汇总：组内 |系数| 均值，反映该组整体说话的分量
    groups = {
        "间隔": [0],
        "熟练度": [1, 2, 3],
        "类型": list(range(4, 4 + len(cats))),
    }
    group_strength = {g: round(float(np.mean(np.abs(coefs[idx]))), 4) for g, idx in groups.items()}
    print(f"\n    组级平均 |系数|：{group_strength}")

    print("\n[4/4] 作图 ...")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1, 1.1]})

    ax = axes[0]
    labels = ["类型", "间隔", "熟练度"]
    vals = [drop_type, drop_gap, drop_prof]
    colors = ["#7a8fa6", "#c99a3d", "#b4472e"]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.0004 if v >= 0 else -0.0012),
                f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=10)
    ax.axhline(0, color="#444", lw=1)
    ax.set_ylabel("剔除该组后的 AUC 下降")
    ax.set_title("哪一组信息最不可替代\n（同一模型逐组剔除）")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    grp = ["间隔", "熟练度", "类型"]
    gv = [group_strength[g] for g in grp]
    bars = ax.barh(grp[::-1], gv[::-1], color=["#7a8fa6", "#c99a3d", "#b4472e"][::-1], height=0.5)
    for b, v in zip(bars, gv[::-1]):
        ax.text(v + 0.002, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=10)
    ax.set_xlabel("组内平均 |标准化系数|")
    ax.set_title("三组特征的系数强度")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=160, bbox_inches="tight", facecolor="white")

    out = {
        "question": "决定一个知识点会不会被忘记，间隔、熟练度、知识点类型各占多少？",
        "sample": int(len(y)),
        "note": "本脚本用随机切分做组间相对比较；绝对性能结论以脚本 04 的跨学习者切分为准",
        "models": res,
        "drop_auc": {"type": round(drop_type, 5), "gap": round(drop_gap, 5), "proficiency": round(drop_prof, 5)},
        "group_strength": group_strength,
        "top_coefficients": [
            {"name": names[i], "coef": round(float(coefs[i]), 4)} for i in order[:15]
        ],
        "conclusion_hint": "若熟练度组最强，则排程工具的价值上限有限，重心应放在练什么、练几次",
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {OUT_JSON.relative_to(ROOT)}")
    print(f"[saved] {OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
