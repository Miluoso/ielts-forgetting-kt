"""精度 vs 可解释性的帕累托前沿。

发现经过：
    最初实现的注意力只有因果 mask（挡住未来），没有距离衰减。测下来它确实聚焦在
    「同一知识点的历史」上（均匀分布的 4.9 倍），但 AUC 只有 0.7027。
    补上 AKT 论文的单调衰减后 AUC 涨到 0.7157，可解释性却掉到 0.52 倍——比均匀分布还差。
    于是把 decay 当成一个可调旋钮，扫了 0 / 0.3 / 0.6 / 1.0 四档。

结论：这是一个连续权衡，不是二选一。项目上推荐 0.3——精度拿走大部分收益，
可解释性仍保持在均匀分布之上。

产出：results/attention_pareto.json
"""

from __future__ import annotations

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
    build_skill_map, load_split, make_batch, to_sequences, within_user_auc,
)

OUT = ROOT / "results" / "attention_pareto.json"

CONFIGS = [
    ("final", 0.0, "解释优先"),
    ("mono03", 0.3, "平衡"),
    ("mono06", 0.6, "偏精度"),
    ("mono", 1.0, "精度优先"),
]


def main() -> None:
    print("[1/3] 载入数据 ...")
    tr = load_split(TRAIN)
    te = load_split(TEST)
    smap, n_skills = build_skill_map(tr, "item")
    freq = tr["item_id"].value_counts()
    tr = attach_skill(tr, freq, smap, "item")
    te = attach_skill(te, freq, smap, "item")
    tr = attach_hist_rate(tr, unknown_skill_id=n_skills)
    te = attach_hist_rate(te, unknown_skill_id=n_skills)
    n_gap, n_hist = len(GAP_EDGES), 6
    device = torch.device("cpu")

    rng = np.random.default_rng(2026)
    seqs = to_sequences(te, 80, 80, 20)
    if len(seqs) > 4000:
        seqs = [seqs[i] for i in rng.choice(len(seqs), 4000, replace=False)]
    print(f"    {len(seqs):,} 条序列")

    rows = []
    print("[2/3] 逐档评估 ...")
    for tag, decay, label in CONFIGS:
        mp = ROOT / "models" / f"akt_duolingo_{tag}.pt"
        if not mp.exists():
            print(f"    跳过 {tag}（模型不存在）")
            continue
        model = AKT(n_skills, n_gap, n_hist=n_hist, d=64, use_gap=True,
                    use_hist=True, use_cat=False, decay=decay)
        model.load_state_dict(torch.load(mp, map_location="cpu", weights_only=True))
        model.eval()

        ys, ps, uids, same, uni, ents = [], [], [], [], [], []
        with torch.no_grad():
            for i in range(0, len(seqs), 64):
                b = seqs[i:i + 64]
                skill, prev, gap, hist, cat, correct, mask = make_batch(
                    b, n_skills, n_gap, device, n_hist)
                logits = model(skill, prev, gap, hist, None)
                probs = torch.sigmoid(logits)
                att = model.last_attention
                for j, s in enumerate(b):
                    n = len(s["skill"])
                    if n < 15:
                        continue
                    w = att[j, n - 1, :n - 1].cpu().numpy()
                    if len(w) < 5:
                        continue
                    w = w / max(w.sum(), 1e-9)
                    ys.append(int(s["correct"][n - 1]))
                    ps.append(float(probs[j, n - 1]))
                    uids.append(str(s["user"]))
                    same_idx = np.where(s["skill"][:n - 1] == s["skill"][n - 1])[0]
                    if len(same_idx):
                        same.append(float(w[same_idx].sum()))
                        uni.append(len(same_idx) / (n - 1))
                    ent = float(-(w * np.log(w + 1e-12)).sum()) / np.log(len(w))
                    ents.append(ent)

        y = np.array(ys); p = np.array(ps); u = np.array(uids)
        same = np.array(same); uni = np.array(uni); ents = np.array(ents)
        row = {
            "tag": tag, "decay": decay, "label": label,
            "auc": round(float(roc_auc_score(y, p)), 4),
            "within_user_auc": round(float(within_user_auc(y, p, u)[0]), 4),
            "same_mass": round(float(same.mean()), 4),
            "uniform_baseline": round(float(uni.mean()), 4),
            "lift": round(float(same.mean() / max(uni.mean(), 1e-9)), 3),
            "mean_entropy": round(float(ents.mean()), 4),
            "n": int(len(y)),
        }
        rows.append(row)
        print(f"    decay={decay:<4} AUC {row['auc']:.4f}  学习者内 {row['within_user_auc']:.4f}"
              f"  同知识点 {row['same_mass']:.4f}（基准 {row['uniform_baseline']:.4f}）"
              f"  {row['lift']:.2f}×")

    print("[3/3] 写汇总 ...")
    out = {
        "rows": rows,
        "recommended": "mono03",
        "note": ("decay 是注意力里的距离惩罚系数：0 表示普通因果注意力（只看得到未来禁忌，"
                 "不保证越远越轻），越大越接近 AKT 论文的单调注意力。"
                 "lift 是「同一知识点的历史位置分到的注意力」相对「完全均匀分布时应得份额」的倍数，"
                 "1.0 表示不偏不倚，低于 1.0 表示比均匀分布还不在意同知识点。"),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
