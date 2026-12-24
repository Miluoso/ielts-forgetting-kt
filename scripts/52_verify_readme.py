"""独立复核：只读历史 README 归档与 results/*.json，反查 README 每个数字的出处。

用法：
    python scripts/52_verify_readme.py           # 正查 + 反扫
    python scripts/52_verify_readme.py --verbose # 列出未命中的数字

本脚本不计算任何指标，只做「README 声明的字面量」与「JSON 记录的实际值」的比对。
不 import 项目代码，任何人在任何机器上跑，结论应当一致。

退出码：0 全部一致；1 存在不一致或未命中。
"""

from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
README_PATH = ROOT / "docs" / "HISTORY.md"
RESULTS = ROOT / "results"


# (说明, README 字面量, JSON 文件, 取值路径, 小数位)
# 只收录在 README 中有明确 source 标注的核心数字。
DECLARATIONS = [
    ("层 1 逻辑回归 AUC", "0.5446", "model_ladder.json", ("ladder", "L1_logistic", "auc"), 4),
    ("层 1 学习者内 AUC", "0.5103", "model_ladder.json", ("ladder", "L1_logistic", "within_user_auc"), 4),
    ("层 2 物品 ID AUC", "0.6264", "model_ladder.json", ("ladder", "L2_item_id", "auc"), 4),
    ("层 2 学习者内 AUC", "0.5996", "model_ladder.json", ("ladder", "L2_item_id", "within_user_auc"), 4),
    ("层 3 时间窗 AUC", "0.6261", "model_ladder.json", ("ladder", "L3_time_window", "auc"), 4),
    ("层 4 AKT AUC", "0.7027", "model_ladder.json", ("ladder", "L4_akt", "auc"), 4),
    ("层 4 学习者内 AUC", "0.6062", "model_ladder.json", ("ladder", "L4_akt", "within_user_auc"), 4),
    ("逻辑回归测试 AUC", "0.6917", "baseline_metrics.json", ("lr", "test", "auc"), 4),
    ("梯度提升树测试 AUC", "0.7212", "baseline_metrics.json", ("gbdt", "test", "auc"), 4),
    ("单特征基线 AUC", "0.6833", "auc_decomposition_cv.json", ("auc", "B_user_only", "auc"), 4),
    ("特征组减法 AUC", "0.7212", "auc_decomposition_cv.json", ("auc", "C_no_user", "auc"), 4),
    ("用户基线占比", "94.74", "auc_decomposition_cv.json", ("user_baseline_share",), 2),
    ("分类器留一法", "0.4353", "error_classifier.json", ("loo_stat_only",), 4),
    ("最佳批量", "50", "scheduling_value.json", ("best", "n_items"), 0),
    ("最佳每日量", "5", "scheduling_value.json", ("best", "per_day"), 0),
]


def dig(obj, path):
    for k in path:
        obj = obj[k]
    return obj


def fmt(value, digits):
    if digits == 0:
        return f"{int(value):,}"
    return f"{value:.{digits}f}"


def build_pool() -> set[str]:
    """results/* 中出现的数值，统一格式化为 4 位小数等若干形态，供字面量比对。"""
    pool: set[str] = set()

    def add(v: float) -> None:
        pool.add(f"{v:.4f}")
        pool.add(f"{v:.2f}")
        pool.add(f"{v:,.0f}")

    for f in RESULTS.glob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        stack = [data]
        while stack:
            o = stack.pop()
            if isinstance(o, dict):
                stack.extend(o.values())
            elif isinstance(o, list):
                stack.extend(o)
            elif isinstance(o, (int, float)) and not isinstance(o, bool):
                add(o)

    for f in RESULTS.glob("*.csv"):
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for m in re.findall(r"-?\d+\.\d+", text):
            try:
                add(float(m))
            except ValueError:
                continue

    return pool


def main() -> int:
    verbose = "--verbose" in sys.argv
    readme = README_PATH.read_text(encoding="utf-8")
    cache: dict[str, dict] = {}

    print("=== 正查：历史归档声明值 vs results/*.json ===\n")
    print(f"{'项':<22}{'README':<10}{'JSON':<10}结果")
    print("-" * 56)

    ok, bad = 0, []
    for label, literal, jf, path, digits in DECLARATIONS:
        if jf not in cache:
            cache[jf] = json.loads((RESULTS / jf).read_text(encoding="utf-8"))
        try:
            actual = fmt(dig(cache[jf], path), digits)
        except (KeyError, IndexError, TypeError):
            bad.append(f"{label}: JSON 路径缺失 {jf}/{'/'.join(map(str, path))}")
            print(f"{label:<22}{literal:<10}{'--':<10}路径缺失")
            continue

        present = literal in readme
        if present and actual == literal:
            ok += 1
            print(f"{label:<22}{literal:<10}{actual:<10}一致")
        elif present:
            bad.append(f"{label}: README {literal} / JSON {actual}")
            print(f"{label:<22}{literal:<10}{actual:<10}不一致")
        else:
            bad.append(f"{label}: README 缺 {literal}（JSON 为 {actual}）")
            print(f"{label:<22}{literal:<10}{actual:<10}README 缺失")

    print("-" * 56)
    print(f"正查历史归档 {ok}/{len(DECLARATIONS)} 一致")

    # 反扫：历史归档所有 4 位小数是否能在 results/* 找到
    # 派生值白名单：由 results 中的数值直接算得，本身不会出现在结果文件里
    DERIVED = {
        "0.1567": "0.4841 − 0.3274，平均可提取性差值",
    }

    declared = set(re.findall(r"\b0\.\d{4}\b", readme))
    pool = build_pool()
    orphans = sorted(d for d in declared if d not in pool and d not in DERIVED)
    print(f"\n=== 反扫：历史归档 4 位小数 {len(declared)} 个，"
          f"在 results/* 命中 {len(declared) - len(orphans) - len(set(declared) & set(DERIVED))} 个，"
          f"派生值 {len(set(declared) & set(DERIVED))} 个，未命中 {len(orphans)} 个 ===")
    if orphans:
        if verbose:
            print("  未命中（多为派生值、比例或公式常数，需人工确认出处）：")
            for d in orphans:
                # 给出上下文，便于判断
                i = readme.find(d)
                ctx = readme[max(0, i - 40):i + 10].replace("\n", " ")
                print(f"    {d}  …{ctx[-46:]}")
        else:
            print("  加 --verbose 查看清单")

    if bad:
        print("\n待处理：")
        for b in bad:
            print(f"  - {b}")
        return 1

    # 当前有效结果守卫：README.md 里已撤回的数字必须与「撤回」在同一行出现
    readme_now = (ROOT / "README.md").read_text(encoding="utf-8")
    withdrawn = ("0.7027", "0.6062", "0.7025", "0.9567")
    unguarded = []
    for lineno, line in enumerate(readme_now.splitlines(), start=1):
        for num in withdrawn:
            if num in line and "撤回" not in line:
                unguarded.append(f"README.md:{lineno} 出现已撤回数字 {num} 且未标注撤回")
    print(f"\n=== 当前有效守卫：已撤回数字 {'全部标注撤回' if not unguarded else str(len(unguarded)) + ' 处未标注'} ===")
    if unguarded:
        for item in unguarded:
            print(f"  - {item}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
