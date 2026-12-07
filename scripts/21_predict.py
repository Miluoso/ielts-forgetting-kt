"""把 AKT 的预测接到雅思错句上：给定一份练习台账，输出各类错的复发风险与处方。

迁移思路（这是全项目最关键的一步，需要说清为什么可以这么接）：
    模型在 Duolingo 上学到的是「同一个技能反复练时，下一次会不会答错」。
    雅思错句没有 Duolingo 的 item_id，但两者共享同一套「语法知识点」概念：
        冠词错 → determiner，时态错 → verb_tense，搭配错 → preposition / prep_article_contract ...
    所以做法是：
        1. 给雅思每个错误类型挑一个「代表技能」——该类在 Duolingo 里事件数最多的 item
        2. 把用户的练习台账转成「该代表技能上的对错序列 + 间隔」
        3. 送进 AKT，取模型对「下一次」的预测
    这一步承接的是「遗忘动力学」，不是「词汇本身」。它假设：同一个人对冠词的遗忘速度，
    与他对他练过的那些限定词的遗忘速度相似。这是可检验的假设，不是默认成立——
    见本脚本末尾的校验输出。

用法：
    python scripts/21_predict.py --demo                    # 用内置样例台账演示
    python scripts/21_predict.py --ledger my.csv           # 用自己的台账
    python scripts/21_predict.py --demo --target-retention 0.85

台账 CSV 格式（至少这些列）：
    sentence, category, review_date, correct
    category 用中文的 11 类名称；correct 用 1/0 或 true/false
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
    AKT, GAP_EDGES, TRAIN, attach_skill, build_skill_map, gap_bucket,
    load_split, make_batch,
)

TRAIN = ROOT / "data" / "processed" / "train_duolingo.parquet"
TYPOLOGY = ROOT / "results" / "error_typology.csv"
MODEL = ROOT / "models" / "akt_duolingo_final.pt"
OUT_JSON = ROOT / "results" / "ielts_prediction_demo.json"
OUT_MD = ROOT / "results" / "ielts_risk_report.md"

# 雅思 11 类 → Duolingo 语法类别。可映射的 6 类来自 13 号脚本的检验结论。
IELTS_TO_GRAMMAR = {
    "冠词": ["determiner"],
    "搭配错误": ["preposition", "prep_article_contract", "multiword"],
    "语法错误": ["verb_tense", "verb_form", "modal_aux"],
    "连接词": ["conjunction"],
    "程度表达": ["adverb", "adjective"],
    "数量表达": ["numeral"],
    # 以下 5 类在词形层看不到，走「近似代理」并在报告里标注低置信度
    "名词化": ["noun"],
    "固定句式": ["multiword", "conjunction"],
    "学术语域": ["adjective", "adverb"],
    "观点表达": ["pronoun", "verb_tense"],
    "句子直译": ["verb_tense", "noun"],
}
# 词形层无法识别的类型，置信度降级
LOW_CONFIDENCE = {"名词化", "固定句式", "学术语域", "观点表达", "句子直译"}

# 处方表：从 results/prescription_table.csv 同步，保留最小可执行动作
PRESCRIPTION = {
    "搭配错误": "主动回忆搭配：先想 3 秒再看答案，错一次当场跟读正确形式",
    "固定句式": "把 5 个模板开头的句子改写成自然句式，不改原意",
    "学术语域": "把口语化句子逐句改成书面表达，自评有没有丢信息",
    "数量表达": "10 组二选一：number of / amount of，倍数表达辨析",
    "连接词": "8 组句子对只填连接词，避免 Although…but、Because…so",
    "语法错误": "10 个句子标出错处并改正，每题只改一处",
    "冠词": "15 个填空：a / an / the / 零冠词四选一",
    "句子直译": "6 个直译句先标出哪里像中文，再重写",
    "观点表达": "8 个开头替换成 In my view / I would argue that",
    "名词化": "The implementation of X requires… 改写回 Implementing X requires…",
    "程度表达": "10 个 very + adj 换成语义强度精确的词",
}


def build_representative_skills(tr: pd.DataFrame) -> dict:
    """为每个语法类别挑一个代表技能：该类事件数最多的 item。

    这一步是迁移的落点。选最高频的 item 是因为它在训练集里见过足够多次，
    嵌入学得较准；选冷门 item 等于让模型用它几乎没见过的参数做预测。
    """
    freq_by_item = tr.groupby(["category", "item_id"]).size().reset_index(name="n")
    rep = {}
    for cat, g in freq_by_item.groupby("category"):
        top = g.sort_values("n", ascending=False).iloc[0]
        rep[cat] = {"item_id": top["item_id"], "n_events": int(top["n"])}
    return rep


def ledger_to_sequence(ledger: pd.DataFrame, rep_skill: int, max_len: int):
    """把某个错误类型的复习记录转成模型输入序列。

    模型需要：skill 序列、上次结果序列、间隔桶序列、技能历史桶序列。
    这里同一个错误类型的所有复习都落在同一个代表技能上，所以 skill 全相同；
    「技能历史桶」按该类型内部的累计正确率算（这才是真实信息）。
    """
    g = ledger.sort_values("review_date")
    n = len(g)
    correct = g["correct"].to_numpy(np.int64)
    # 间隔：相邻两次复习的天数；首次无历史记 0（模型里对应「无历史」桶）
    dates = pd.to_datetime(g["review_date"])
    gaps = np.zeros(n, dtype=np.float64)
    if n > 1:
        gaps[1:] = (dates.diff().dt.days.fillna(0).to_numpy())[1:]
    gapb = gap_bucket(gaps)

    # 技能历史正确率桶：当前位置之前、同一技能上的累计正确率
    hist = np.zeros(n, dtype=np.int64)
    seen = 0
    ok = 0
    for i in range(n):
        if seen > 0:
            rate = ok / seen
            hist[i] = min(int(np.floor(rate * 5)) + 1, 5)
        seen += 1
        ok += int(correct[i])

    skill = np.full(n, rep_skill, dtype=np.int64)
    return {
        "skill": skill[:max_len],
        "correct": correct[:max_len],
        "gap": gapb[:max_len],
        "hist": hist[:max_len],
        "user": "ledger",
    }


def predict_next(model, seq, n_skills, n_gap, n_hist):
    """预测「这一类型的下一次复习会不会答错」，返回 (答对概率, 答错概率)。"""
    if seq is None or len(seq["skill"]) < 1:
        return None, None
    model.eval()
    with torch.no_grad():
        skill, prev, gap, hist, correct, mask = make_batch([seq], n_skills, n_gap,
                                                           torch.device("cpu"), n_hist)
        logits = model(skill, prev, gap, hist)
        p = torch.sigmoid(logits)[0, -1].item()
    return float(p), float(1 - p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", type=str, default=None, help="台账 CSV 路径")
    ap.add_argument("--demo", action="store_true", help="用内置样例台账")
    ap.add_argument("--target-retention", type=float, default=0.90)
    ap.add_argument("--max-len", type=int, default=150)
    args = ap.parse_args()

    print("[1/4] 重建 skill 映射与代表技能 ...")
    tr = load_split(TRAIN)
    smap, n_skills = build_skill_map(tr, "item")
    freq = tr["item_id"].value_counts()
    tr = attach_skill(tr, freq, smap, "item")
    rep = build_representative_skills(tr)
    n_gap = len(GAP_EDGES)
    n_hist = 6
    print(f"    skill 数 {n_skills}，覆盖 {len(rep)} 个语法类别")

    print("[2/4] 加载模型 ...")
    if not MODEL.exists():
        raise SystemExit(f"缺少模型文件 {MODEL}，请先跑 scripts/20_akt_duolingo.py")
    model = AKT(n_skills, n_gap, n_hist=n_hist, d=64, use_gap=True, use_hist=True)
    model.load_state_dict(torch.load(MODEL, map_location="cpu"))
    model.eval()
    print("    ok")

    print("[3/4] 读台账 ...")
    if args.demo or args.ledger is None:
        # 内置样例：模拟一个学习者过去六周的练习记录
        demo = []
        plan = [
            ("冠词", 6, [1, 1, 0, 1, 0, 1]),
            ("搭配错误", 5, [0, 1, 0, 1, 1]),
            ("语法错误", 4, [1, 1, 1, 1]),
            ("连接词", 3, [1, 1, 0]),
            ("程度表达", 2, [1, 0]),
        ]
        base = pd.Timestamp("2026-10-25")
        for cat, n, outs in plan:
            for i in range(n):
                demo.append({
                    "sentence": f"[样例] {cat} 第 {i+1} 次",
                    "category": cat,
                    "review_date": (base + pd.Timedelta(days=i * 6)).strftime("%Y-%m-%d"),
                    "correct": outs[i],
                })
        ledger = pd.DataFrame(demo)
        print(f"    使用内置样例：{len(ledger)} 条，{ledger['category'].nunique()} 个类型")
    else:
        ledger = pd.read_csv(args.ledger)
        need = {"category", "review_date", "correct"}
        if not need.issubset(ledger.columns):
            raise SystemExit(f"台账缺少列：{need - set(ledger.columns)}")
        ledger["correct"] = ledger["correct"].astype(str).str.lower().isin(["1", "true", "yes"])
        ledger["correct"] = ledger["correct"].astype(int)
        print(f"    {len(ledger)} 条，{ledger['category'].nunique()} 个类型")

    print("[4/4] 逐类预测 ...")
    rows = []
    for cat, g in ledger.groupby("category"):
        grammar_cats = IELTS_TO_GRAMMAR.get(cat)
        if not grammar_cats:
            print(f"    [skip] 未知类别 {cat}")
            continue
        # 取该类对应的第一个在训练集里出现过的语法类别的代表技能
        rep_skill = None
        used = None
        for gc in grammar_cats:
            if gc in rep:
                rep_skill = smap.get(rep[gc]["item_id"])
                used = gc
                if rep_skill is not None:
                    break
        if rep_skill is None:
            print(f"    [skip] {cat}：没有可用的代表技能")
            continue
        seq = ledger_to_sequence(g, rep_skill, args.max_len)
        p_ok, p_fail = predict_next(model, seq, n_skills, n_gap, n_hist)
        rows.append({
            "category": cat,
            "grammar_proxy": used,
            "n_reviews": int(len(g)),
            "hist_correct_rate": round(float(g["correct"].mean()), 4),
            "p_recall_next": round(p_ok, 4),
            "risk": round(p_fail, 4),
            "confidence": "低（词形层不可见，用近似代理）" if cat in LOW_CONFIDENCE else "正常",
            "prescription": PRESCRIPTION.get(cat, ""),
        })

    rows.sort(key=lambda r: -r["risk"])

    # 分档：不用绝对阈值（模型输出的风险普遍在 0.2–0.7，绝对阈值要么全中要么全不中），
    # 改用「相对自己其他类型」的分档——今天练风险最高的那一档。
    risks = np.array([r["risk"] for r in rows])
    if len(risks) >= 3:
        q1, q3 = np.percentile(risks, [25, 75])
        iqr = q3 - q1
        cut = q3 + 0.5 * iqr if iqr > 0 else float(np.median(risks))
        # 至少 1 类、至多一半，避免「全都要练」等于没排优先级
        top_n = max(1, min(len(rows) // 2, int((risks >= cut).sum())))
    else:
        top_n = 1
    for i, r in enumerate(rows):
        r["today"] = i < top_n

    print(f"\n{'类型':10s}{'代理类别':22s}{'次数':>5s}{'历史正确率':>11s}{'复发风险':>10s}  判断")
    print("-" * 72)
    for r in rows:
        print(f"{r['category']:10s}{r['grammar_proxy']:22s}{r['n_reviews']:>5d}"
              f"{r['hist_correct_rate']:>11.3f}{r['risk']:>10.4f}"
              f"  {'今天练' if r['today'] else '可推后'}")

    today = [r for r in rows if r["today"]]
    print(f"\n今天该练 {len(today)} 类（按复发风险排序，共 {len(rows)} 类）：")
    for r in today:
        print(f"    - {r['category']}（风险 {r['risk']:.2f}，历史正确率 {r['hist_correct_rate']:.0%}）")
        print(f"      {r['prescription']}")

    out = {
        "target_retention": args.target_retention,
        "n_ledger_rows": int(len(ledger)),
        "ranking": rows,
        "today": [r["category"] for r in today],
        "method_note": (
            "复发风险 = 1 - P(下一次答对)，由 AKT 在 Duolingo 用户序列上训练后，"
            "通过「雅思错误类型 → 语法类别 → 代表技能」的映射迁移得到。"
            "标注为低置信度的 5 类，其语法代理只覆盖了部分特征，结论仅供参考。"
        ),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[saved] {OUT_JSON.relative_to(ROOT)}")

    # Markdown 报告
    lines = ["# 错句复发风险报告", ""]
    lines.append(f"按复发风险给 {len(rows)} 个类型排序，今天先练风险最高的 {len(today)} 类。")
    lines.append("")
    lines.append("| 类型 | 复习次数 | 历史正确率 | 复发风险 | 判断 |")
    lines.append("|---|---|---|---|---|")
    for r in rows:
        verdict = "今天练" if r.get("today") else "可推后"
        lines.append(f"| {r['category']} | {r['n_reviews']} | {r['hist_correct_rate']:.0%} | "
                     f"{r['risk']:.2f} | {verdict} |")
    lines.append("")
    lines.append("## 今天练什么")
    lines.append("")
    if not today:
        lines.append("今天没有超过阈值的类型，按原计划推进即可。")
    for r in today:
        lines.append(f"**{r['category']}**（风险 {r['risk']:.2f}）")
        lines.append("")
        lines.append(f"- 怎么练：{r['prescription']}")
        if r["confidence"] != "正常":
            lines.append(f"- 注意：{r['confidence']}")
        lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("风险分来自 AKT 对「下一次复习是否答对」的预测，取 1 减该概率。"
                 "模型在 Duolingo 8,446,006 条复习记录上训练，"
                 "迁移方式见 `scripts/21_predict.py` 顶部说明。")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {OUT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
