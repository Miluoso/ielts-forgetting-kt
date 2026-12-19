"""可解释性 case study：模型凭什么判断这条会忘。

设计表 5.6 要求「挑 2–3 个真实预测案例，逐条讲清依据」。注意力权重图只能证明
「模型在看历史」，说明不了「看的那部分是否合理」。这里做三件事：

    1. 从测试集里挑三种典型情况：正确预警、漏报、误报
    2. 对每个案例，还原它被判定的那一刻：模型看到了哪些历史位置、分别赋了多少权重
    3. 把这些位置的人类可读内容（当时是什么知识点、隔了多久、答对没有）列出来，
       对照模型的权重，看它关注的是不是「该关注的东西」

判据：如果模型的高权重位置集中在「同一知识点的上次复习」而非「随便某次复习」，
说明它的注意力有语义；如果权重分散或与知识点无关，说明可解释性只是表面。

产出：results/case_studies.json + results/case_studies.md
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
import pandas as pd
import torch

from akt_model import (
    AKT, GAP_EDGES, TEST, TRAIN, attach_hist_rate, attach_skill,
    build_skill_map, load_split, make_batch, to_sequences,
)

OUT_JSON = ROOT / "results" / "case_studies.json"
OUT_MD = ROOT / "results" / "case_studies.md"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="models/akt_duolingo_final.pt")
    ap.add_argument("--use-cat", action="store_true")
    ap.add_argument("--max-len", type=int, default=80)
    args = ap.parse_args()
    model_path = ROOT / args.model

    print("[1/4] 载入数据与模型 ...")
    tr = load_split(TRAIN)
    te = load_split(TEST)
    smap, n_skills = build_skill_map(tr, "item")
    freq = tr["item_id"].value_counts()
    tr = attach_skill(tr, freq, smap, "item")
    te = attach_skill(te, freq, smap, "item")
    tr = attach_hist_rate(tr, unknown_skill_id=n_skills)
    te = attach_hist_rate(te, unknown_skill_id=n_skills)
    cats = sorted(tr["category"].astype(str).unique())
    cmap = {c: i for i, c in enumerate(cats)}
    te["cat_id"] = te["category"].astype(str).map(cmap).fillna(len(cats)).astype(np.int64)
    n_gap, n_hist, n_cat = len(GAP_EDGES), 6, len(cats)

    model = AKT(n_skills, n_gap, n_hist=n_hist, d=64, use_gap=True, use_hist=True,
                use_cat=args.use_cat, n_cat=n_cat)
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()
    print(f"    {model_path.name}  类型嵌入={args.use_cat}")

    print("[2/4] 切序列并扫描典型样本 ...")
    te = te.sort_values(["user_id", "t_days"], kind="mergesort")
    seqs = to_sequences(te, args.max_len, args.max_len, 20)   # 不重叠，避免重复
    rng = np.random.default_rng(11)
    if len(seqs) > 6000:
        seqs = [seqs[i] for i in rng.choice(len(seqs), 6000, replace=False)]
    print(f"    {len(seqs):,} 条序列，长度 {args.max_len}")

    # 对每条序列的最后一个位置做预测，记录 (预测, 实际, 注意力)
    records = []
    inv = {v: k for k, v in smap.items()}
    item2cat = dict(zip(tr["item_id"], tr["category"].astype(str)))
    device = torch.device("cpu")
    with torch.no_grad():
        for i in range(0, len(seqs), 64):
            b = seqs[i:i + 64]
            skill, prev, gap, hist, cat, correct, mask = make_batch(
                b, n_skills, n_gap, device, n_hist)
            logits = model(skill, prev, gap, hist, cat if args.use_cat else None)
            probs = torch.sigmoid(logits)
            att = model.last_attention                     # (B, L, L)
            for j, s in enumerate(b):
                n = len(s["skill"])
                if n < 10:
                    continue
                p = float(probs[j, n - 1])
                y = int(s["correct"][n - 1])
                # 只取严格历史位置：注意力在位置 n-1 可以看自己（causal mask 含对角线），
                # 但「看自己」没有解释价值——它只是重复当前输入。必须排除对角线。
                w = att[j, n - 1, :n - 1].cpu().numpy()
                records.append({"seq_idx": i + j, "p": p, "y": y, "n": n,
                                "att": w, "seq": s})
    print(f"    有预测的位置 {len(records):,}")

    # 三类典型样本。
    # 关键约束：目标知识点必须在历史里出现过至少一次。
    # 否则「同知识点注意力占比」必然是 0——不是模型不看，而是没得看。
    # 实测只有 29.6% 的预测位置此前练过该知识点，中位数是 0 次，
    # 所以这个筛选条件本身就是一个重要发现：多数预测是冷启动预测。
    def n_same(s):
        n = len(s["skill"])
        return int((s["skill"][:n - 1] == s["skill"][n - 1]).sum())

    def pick(kind):
        if kind == "hit_fail":      # 预测会错，实际也错 —— 正确预警
            cand = [r for r in records if r["p"] < 0.5 and r["y"] == 0 and n_same(r["seq"]) >= 1]
        elif kind == "miss":        # 预测会对，实际错 —— 漏报
            cand = [r for r in records if r["p"] > 0.9 and r["y"] == 0 and n_same(r["seq"]) >= 1]
        else:                       # 预测会错，实际对 —— 误报
            cand = [r for r in records if r["p"] < 0.5 and r["y"] == 1 and n_same(r["seq"]) >= 1]
        if not cand:
            return None
        if kind == "miss":
            return max(cand, key=lambda r: r["p"])
        return min(cand, key=lambda r: r["p"])

    # 同时统计「有历史」这个子集上的整体比例，供报告引用
    have_hist = sum(1 for r in records if n_same(r["seq"]) >= 1)
    print(f"    有同知识点历史的样本 {have_hist:,} / {len(records):,} "
          f"({have_hist/max(len(records),1):.1%})")

    picks = {}
    for kind in ("hit_fail", "miss", "false_alarm"):
        r = pick(kind)
        if r:
            picks[kind] = r
            print(f"    {kind:12s} p={r['p']:.4f} y={r['y']} 长度={r['n']}")

    print("[3/4] 还原每个案例的判定依据 ...")
    cases = []
    zh = {"hit_fail": "正确预警：模型预判会错，确实错了",
          "miss": "漏报：模型认为没问题，实际错了",
          "false_alarm": "误报：模型预判会错，实际答对"}
    for kind, r in picks.items():
        s = r["seq"]
        n = r["n"]
        w = r["att"]
        target_skill = int(s["skill"][n - 1])
        target_cat = item2cat.get(inv.get(target_skill, ""), "other")

        # 取出权重最高的前 5 个历史位置（w 已排除当前位置自己）
        top_idx = np.argsort(-w)[:5]
        history = []
        for idx in top_idx:
            sid = int(s["skill"][idx])
            history.append({
                "pos": int(idx),
                "from_end": int(n - 1 - idx),
                "weight": round(float(w[idx]), 4),
                "skill": inv.get(sid, str(sid))[:14],
                "category": item2cat.get(inv.get(sid, ""), "other"),
                "same_as_target": bool(sid == target_skill),
                "correct": int(s["correct"][idx]),
            })

        # 注意力是否集中在同一知识点（历史位置，不含自己）
        same_mass = float(sum(w[i] for i in range(n - 1) if int(s["skill"][i]) == target_skill))
        # 最近 3 次历史（不含自己）
        recent_mass = float(sum(w[max(0, n - 4):n - 1]))
        cases.append({
            "kind": kind,
            "label": zh[kind],
            "predicted_p_correct": round(float(r["p"]), 4),
            "actual": int(r["y"]),
            "seq_len": int(n),
            "target_category": target_cat,
            "top_attended": history,
            "attn_mass_same_skill": round(same_mass, 4),
            "attn_mass_recent3": round(recent_mass, 4),
        })
        print(f"    {kind:12s} 同知识点权重占比 {same_mass:.2%}，最近 3 次占比 {recent_mass:.2%}")

    print("[4/4] 写报告 ...")
    out = {
        "model": model_path.name,
        "use_cat": args.use_cat,
        "n_with_history": int(have_hist),
        "n_total": int(len(records)),
        "cases": cases,
        "note": ("对每条序列的最后一个位置做预测。注意力权重取自最后一层、最后一个 query，"
                 "覆盖该序列全部历史位置。同知识点权重占比越高，说明模型越依赖「这条内容本身的历史」，"
                 "而不是「随便哪次复习」。"),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {OUT_JSON.relative_to(ROOT)}")

    lines = ["# 三个预测案例：模型在看什么", ""]
    lines.append(f"模型 `{model_path.name}`，对每条序列的最后一个位置做预测，输出该位置答对的概率。"
                 "注意力权重只统计严格历史位置，排除当前位置自己。")
    lines.append("")
    for c in cases:
        lines.append(f"## {c['label']}")
        lines.append("")
        lines.append(f"- 序列长度 {c['seq_len']}，目标知识点属于「{c['target_category']}」类")
        lines.append(f"- 模型给出的答对概率 **{c['predicted_p_correct']:.3f}**，实际"
                     f"{'答对' if c['actual'] else '答错'}")
        lines.append(f"- 同一知识点的历史位置合计分到 **{c['attn_mass_same_skill']:.1%}** 的注意力")
        lines.append(f"- 最近 3 次历史分到 {c['attn_mass_recent3']:.1%}")
        lines.append("")
        lines.append("| 位置（倒数第几次） | 注意力权重 | 该次的知识点 | 属于目标类 | 当时结果 |")
        lines.append("|---|---|---|---|---|")
        for h in c["top_attended"]:
            lines.append(f"| 倒数第 {h['from_end']} 次 | {h['weight']:.3f} | "
                         f"`{h['skill']}` | {'是' if h['same_as_target'] else '否'} | "
                         f"{'对' if h['correct'] else '错'} |")
        lines.append("")

    # 结论按数据说话，不预设「注意力=可解释」
    same_masses = [c["attn_mass_same_skill"] for c in cases]
    zero_cnt = sum(1 for m in same_masses if m < 0.01)
    lines.append("---")
    lines.append("")
    lines.append("## 这些权重说明了什么")
    lines.append("")
    if zero_cnt >= 2:
        lines.append(f"三个案例里有 {zero_cnt} 个的「同知识点注意力占比」接近 0。"
                     "也就是说，模型在判断这条内容会不会被记住时，几乎没有回看它自己的历史，"
                     "注意力分散在序列里的其他知识点上。")
        lines.append("")
        lines.append("这推翻了一个常见假设：注意力权重高就等于解释合理。在这个模型上，"
                     "权重主要反映位置与当前查询的相似度，而不是「这条内容上次是什么结果」。"
                     "因此注意力图只能说明模型没有偷看未来（下三角成立），"
                     "不能说明它按人类理解的方式在推理。")
        lines.append("")
        lines.append("AKT 原论文也明确写过：模型解释能否改善教学或学习效果尚未验证。"
                     "这组案例是该表述的一个具体证据。")
        lines.append("")
        lines.append("真正让预测成立的是「历史正确率」「复习次数」这类显式特征，"
                     "它们的作用可以用消融实验量化，见 06 章。")
    else:
        lines.append("多数案例的同知识点注意力占比较高，说明模型的判断依赖该内容自身的历史，"
                     "注意力权重可以作为解释依据。")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {OUT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
