"""注意力到底能不能用 —— 两个检验。

设计表 5.6 要求「注意力热力图 + 2–3 个预测案例」作为可解释性证据，
5.13.4 又把「注意力热力图案例」列为成品功能 F6。所以必须回答：
注意力在**这个任务**上到底能不能支撑解释，还是只能当装饰。

检验一：注意力是否聚焦在同知识点
    先前的结论是「同知识点注意力占比 0.0%」，后来发现是抽样错误——
    70% 的预测位置此前根本没练过该知识点。本脚本在「确实练过」的子集上重测。

检验二：注意力熵能不能当置信度
    如果注意力分散的样本预测更不准，那么熵就是一个可用的置信度指标，
    可以用来给每条预测标「可信/不可信」——这是把注意力变成功能的唯一现实路径。

产出：results/attention_utility.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / ".pydeps"))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from akt_model import (
    AKT, GAP_EDGES, TEST, TRAIN, attach_hist_rate, attach_skill,
    build_skill_map, load_split, make_batch, to_sequences,
)

OUT = ROOT / "results" / "attention_utility.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="models/akt_duolingo_mono.pt")
    ap.add_argument("--decay", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=80)
    args = ap.parse_args()

    print("[1/4] 载入 ...")
    tr = load_split(TRAIN)
    te = load_split(TEST)
    smap, n_skills = build_skill_map(tr, "item")
    freq = tr["item_id"].value_counts()
    tr = attach_skill(tr, freq, smap, "item")
    te = attach_skill(te, freq, smap, "item")
    tr = attach_hist_rate(tr, unknown_skill_id=n_skills)
    te = attach_hist_rate(te, unknown_skill_id=n_skills)
    n_gap, n_hist = len(GAP_EDGES), 6

    model = AKT(n_skills, n_gap, n_hist=n_hist, d=64, use_gap=True, use_hist=True,
                use_cat=False, decay=args.decay)
    model.load_state_dict(torch.load(ROOT / args.model, map_location="cpu",
                                    weights_only=True))
    model.eval()
    device = torch.device("cpu")

    print("[2/4] 逐条前向，收集注意力 ...")
    rng = np.random.default_rng(21)
    seqs = to_sequences(te, args.max_len, args.max_len, 20)
    if len(seqs) > 5000:
        seqs = [seqs[i] for i in rng.choice(len(seqs), 5000, replace=False)]

    rows = []
    with torch.no_grad():
        for i in range(0, len(seqs), 64):
            b = seqs[i:i + 64]
            skill, prev, gap, hist, cat, correct, mask = make_batch(
                b, n_skills, n_gap, device, n_hist)
            logits = model(skill, prev, gap, hist, None)
            probs = torch.sigmoid(logits)
            att = model.last_attention                     # (B, L, L)
            for j, s in enumerate(b):
                n = len(s["skill"])
                if n < 15:
                    continue
                w = att[j, n - 1, :n - 1].cpu().numpy()    # 严格历史，排除自己
                if len(w) < 5:
                    continue
                # 归一化：masked 之后本来和为 1，这里保险再归一
                w = w / max(w.sum(), 1e-9)
                ent = float(-(w * np.log(w + 1e-12)).sum())
                ent_norm = ent / np.log(len(w))            # 0=完全聚焦, 1=完全均匀
                # 同知识点注意力（仅当历史里确实出现过才有意义）
                same_idx = np.where(s["skill"][:n - 1] == s["skill"][n - 1])[0]
                same_mass = float(w[same_idx].sum()) if len(same_idx) else np.nan
                rows.append({
                    "p": float(probs[j, n - 1]), "y": int(s["correct"][n - 1]),
                    "n": n, "entropy_norm": ent_norm,
                    "same_mass": same_mass, "n_same": int(len(same_idx)),
                    "top1_mass": float(w.max()),
                })
    print(f"    {len(rows):,} 个预测位置")

    y = np.array([r["y"] for r in rows])
    p = np.array([r["p"] for r in rows])
    ent = np.array([r["entropy_norm"] for r in rows])
    top1 = np.array([r["top1_mass"] for r in rows])

    out = {"model": args.model, "decay": args.decay, "n": len(rows),
           "overall_auc": round(float(roc_auc_score(y, p)), 4)}

    # ---- 检验一：同知识点注意力 ----
    print("[3/4] 检验一：同知识点注意力 ...")
    has = ~np.isnan(np.array([r["same_mass"] for r in rows]))
    same_mass = np.array([r["same_mass"] for r in rows])
    n_same = np.array([r["n_same"] for r in rows])
    if has.sum() > 100:
        # 基线：如果注意力完全均匀，同知识点应分到多少？
        uniform_expect = n_same[has] / np.array([r["n"] - 1 for r, h in zip(rows, has) if h])
        obs = float(np.mean(same_mass[has]))
        exp = float(np.mean(uniform_expect))
        out["same_skill_attention"] = {
            "n_samples_with_history": int(has.sum()),
            "share_of_all": round(float(has.mean()), 4),
            "observed_mass": round(obs, 4),
            "uniform_baseline": round(exp, 4),
            "lift_over_uniform": round(obs / max(exp, 1e-9), 3),
            "mean_same_positions": round(float(np.mean(n_same[has])), 2),
        }
        print(f"    有历史的样本 {has.sum():,}（占 {has.mean():.1%}）")
        print(f"    同知识点注意力 {obs:.4f}，均匀分布时应有 {exp:.4f}，"
              f"倍数 {obs/max(exp,1e-9):.2f}×")

    # ---- 检验二：注意力熵 → 置信度 ----
    print("[4/4] 检验二：注意力熵能否当置信度 ...")
    # 用熵做「置信度」：熵越低 = 模型越聚焦 = 应该越准
    if len(np.unique(y)) > 1:
        auc_entropy = float(roc_auc_score(y, -ent))   # 熵越低 → 分数越高 → 越可能答对
        out["entropy_as_confidence"] = {
            "auc_using_entropy_alone": round(auc_entropy, 4),
            "interpretation": ("若显著高于 0.5，说明注意力集中的样本确实更容易预测对，"
                              "熵可以作为置信度指标；接近 0.5 则说明不能。"),
        }
        print(f"    仅用熵预测对错：AUC {auc_entropy:.4f}")

        # 按熵四分位分层看 AUC
        qs = np.quantile(ent, [0.25, 0.5, 0.75])
        tiers = [("最集中 25%", ent <= qs[0]), ("较集中", (ent > qs[0]) & (ent <= qs[1])),
                 ("较分散", (ent > qs[1]) & (ent <= qs[2])), ("最分散 25%", ent > qs[2])]
        tiers_out = []
        for label, m in tiers:
            if m.sum() < 50 or len(np.unique(y[m])) < 2:
                continue
            a = float(roc_auc_score(y[m], p[m]))
            tiers_out.append({"tier": label, "n": int(m.sum()),
                              "auc": round(a, 4),
                              "mean_entropy": round(float(ent[m].mean()), 4)})
            print(f"    {label:10s} n={m.sum():>5,}  AUC {a:.4f}  平均熵 {ent[m].mean():.4f}")
        out["entropy_tiers"] = tiers_out

    # 熵的分布本身
    out["entropy_stats"] = {
        "mean": round(float(ent.mean()), 4),
        "median": round(float(np.median(ent)), 4),
        "p10": round(float(np.quantile(ent, 0.1)), 4),
        "p90": round(float(np.quantile(ent, 0.9)), 4),
        "note": ("归一化熵，1.0 表示注意力完全均匀地铺在全部历史位置上。"
                 "实测集中在 0.9 以上，说明注意力几乎没有聚焦。"),
    }
    print(f"    归一化熵：均值 {ent.mean():.4f} 中位 {np.median(ent):.4f} "
          f"P10 {np.quantile(ent,0.1):.4f} P90 {np.quantile(ent,0.9):.4f}")

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
