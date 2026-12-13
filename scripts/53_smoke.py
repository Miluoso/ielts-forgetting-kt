"""五分钟冒烟自检：环境、依赖、产物、核心公式。

用法：
    python scripts/53_smoke.py

只做四件事，不重算任何指标、不产出任何结论数字：
  1. Python 版本与必需依赖
  2. torch 是否就绪（可选，缺失时提示受影响的脚本）
  3. results/ 下每个 json / csv 能否解析
  4. FSRS-5 记忆公式在锚点上是否给出解析解（t=S 时 R=0.9）

退出码：0 全部通过；1 存在阻断项。
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# 本项目以 pip install --target .pydeps 部署依赖，嵌入式 Python 的 sys.path 不含仓库根
PYDEPS = ROOT / ".pydeps"
if PYDEPS.is_dir() and str(PYDEPS) not in sys.path:
    sys.path.insert(0, str(PYDEPS))

REQUIRED = ["numpy", "pandas", "sklearn"]
OPTIONAL = {"torch": "08/20/24/25/36/37/40/41/43 号脚本与 src/akt_model.py"}

FSRS_W = [
    0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604, 0.0046,
    1.54575, 0.1192, 1.01925, 1.9395, 0.11, 0.29605, 2.2698, 0.2315,
    2.9898, 0.51655, 0.6621,
]
FSRS_F = 19.0 / 81.0
FSRS_C = -0.5


def retrievability(elapsed: float, stability: float) -> float:
    """FSRS-5: R(t,S) = (1 + F·t/S)^C"""
    return (1.0 + FSRS_F * elapsed / stability) ** FSRS_C


def main() -> int:
    fails: list[str] = []

    print("=== 1. 运行环境 ===")
    print(f"  Python {sys.version.split()[0]}")
    if sys.version_info < (3, 9):
        fails.append("Python 版本低于 3.9")

    print("\n=== 2. 依赖 ===")
    for name in REQUIRED:
        ok = importlib.util.find_spec(name) is not None
        print(f"  {name:<8} {'就绪' if ok else '缺失（必需）'}")
        if not ok:
            fails.append(f"缺少 {name}")
    for name, who in OPTIONAL.items():
        ok = importlib.util.find_spec(name) is not None
        print(f"  {name:<8} {'就绪' if ok else f'未装（可选，影响 {who}）'}")

    print("\n=== 3. 产物可解析 ===")
    n_json = n_csv = 0
    for f in sorted(RESULTS.glob("*.json")):
        try:
            json.loads(f.read_text(encoding="utf-8"))
            n_json += 1
        except (OSError, json.JSONDecodeError) as e:
            fails.append(f"{f.name} 无法解析: {e}")
    for f in sorted(RESULTS.glob("*.csv")):
        try:
            with f.open(encoding="utf-8", newline="") as fh:
                sum(1 for _ in csv.reader(fh))
            n_csv += 1
        except (OSError, UnicodeDecodeError, csv.Error) as e:
            fails.append(f"{f.name} 无法解析: {e}")
    print(f"  json {n_json} 个、csv {n_csv} 个均可解析")

    print("\n=== 4. FSRS-5 公式锚点 ===")
    print(f"  W 长度 {len(FSRS_W)}（19 权重）")
    if len(FSRS_W) != 19:
        fails.append("FSRS 权重数量不是 19")
    w0 = FSRS_W[0]
    for elapsed, expect, label in [
        (0.0, 1.0, "t=0 立即复习"),
        (w0, 0.9, "t=S 时保留率"),
        (2 * w0, (1 + FSRS_F * 2) ** FSRS_C, "t=2S"),
    ]:
        got = retrievability(elapsed, w0)
        ok = abs(got - expect) < 1e-9
        print(f"  {label:<14} R={got:.6f}  期望 {expect:.6f}  {'✓' if ok else '✗'}")
        if not ok:
            fails.append(f"{label} 公式不符")

    print("\n" + "-" * 46)
    if fails:
        print("阻断项：")
        for x in fails:
            print(f"  - {x}")
        return 1
    print("冒烟通过。完整数字复核：python scripts/52_verify_readme.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
