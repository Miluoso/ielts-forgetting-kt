"""06 处方生成：把模型风险输出变成"今天练什么"。

用法：
    python scripts/06_prescribe.py                 # 用示例风险，输出今日处方
    python scripts/06_prescribe.py --demo          # 同时生成练习题样本

产出：
    results/prescription_table.csv   11 类错误的完整处方表（可公开，不含语料原文）
    data/processed/daily_plan.md     今日处方 + 练习题（含原文，不入库）

说明：风险值目前由示例给出。等 AKT 主模型跑通后，把模型对各类错误的预测概率
直接喂给 daily_plan()，这一层不需要任何改动——接口是稳定的。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / ".pydeps", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd

from prescriptions import all_prescriptions, daily_plan

# 示例风险：模拟模型输出的复发概率（等真实模型接入后替换）
DEMO_RISKS = {
    "搭配错误": 0.41,
    "冠词": 0.36,
    "学术语域": 0.29,
    "固定句式": 0.24,
    "语法错误": 0.18,
    "句子直译": 0.16,
    "连接词": 0.12,
    "数量表达": 0.11,
    "观点表达": 0.09,
    "名词化": 0.07,
    "程度表达": 0.06,
}


def build_drills(corpus: pd.DataFrame, tag: str, n: int = 5) -> list[dict]:
    """从语料里抽该类的题目，生成"改错练习"。"""
    sub = corpus[corpus["tag"] == tag]
    if sub.empty:
        return []
    sub = sub.sample(min(n, len(sub)), random_state=42)
    return [
        {"prompt": f"改写：{r['bad']}", "answer": r["good"], "hint": r["why"]}
        for _, r in sub.iterrows()
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="生成练习题样本")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--min-risk", type=float, default=0.15)
    args = ap.parse_args()

    # ---- 完整处方表（可公开）
    table = pd.DataFrame(all_prescriptions())
    out_csv = ROOT / "results/prescription_table.csv"
    table.to_csv(out_csv, index=False)
    print(f"[saved] {out_csv.relative_to(ROOT)}  ({len(table)} 类)")

    print("\n=== 11 类错误的处方表 ===")
    print(f"{'错误类型':<8}{'认知性质':<18}{'间隔':>6}  动作")
    for _, r in table.iterrows():
        print(f"{r['tag']:<8}{r['nature']:<18}{r['interval_days']:>4}天  {r['action']}")

    # ---- 今日处方（按风险排序）
    plan = daily_plan(DEMO_RISKS, top_k=args.top_k, min_risk=args.min_risk)
    print(f"\n=== 今日处方（风险阈值 {args.min_risk}，取前 {args.top_k}）===")
    for p in plan:
        print(f"\n[{p['rank']}] {p['tag']}  风险 {p['risk']:.2f}  优先级 {p['priority']}")
        print(f"    做什么：{p['action']}")
        print(f"    怎么练：{p['drill']}")
        print(f"    判定：  {p['success']}")
        print(f"    间隔：  {p['interval_days']} 天（启发式先验）")

    # ---- Markdown 交付（含练习题，不入库）
    corpus_path = ROOT / "data/raw/chinglish_170.csv"
    corpus = pd.read_csv(corpus_path) if corpus_path.exists() else pd.DataFrame()
    lines = ["# 今日复习处方", ""]
    lines.append(f"> 风险阈值 {args.min_risk}，取前 {args.top_k} 类。间隔为启发式先验，非实测。")
    lines.append("")
    for p in plan:
        lines.append(f"## {p['rank']}. {p['tag']}（风险 {p['risk']:.2f}，{p['priority']}）")
        lines.append("")
        lines.append(f"- **做什么**：{p['action']}")
        lines.append(f"- **怎么练**：{p['drill']}")
        lines.append(f"- **判定标准**：{p['success']}")
        lines.append(f"- **下次复习**：{p['interval_days']} 天后")
        lines.append(f"- **为什么**：{p['rationale']}")
        if args.demo and not corpus.empty:
            drills = build_drills(corpus, p["tag"], n=5)
            if drills:
                lines.append("")
                lines.append("**今日练习**")
                lines.append("")
                for i, d in enumerate(drills, 1):
                    lines.append(f"{i}. {d['prompt']}")
                lines.append("")
                lines.append("<details><summary>答案与讲解</summary>")
                lines.append("")
                for i, d in enumerate(drills, 1):
                    lines.append(f"{i}. ✅ {d['answer']}  ")
                    lines.append(f"   _{d['hint']}_")
                lines.append("")
                lines.append("</details>")
        lines.append("")

    out_md = ROOT / "data/processed/daily_plan.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[saved] {out_md.relative_to(ROOT)}  （含语料原文，按 DATA_POLICY 不入库）")


if __name__ == "__main__":
    main()
