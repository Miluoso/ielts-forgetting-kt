"""10 架构图：把整条链路画成一张图。

作品集要求"一张架构图"，招生官看 README 时第一眼就要能理解数据怎么流动。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / ".pydeps", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

NAVY = "#1f3a5f"
BLUE = "#2f6f8f"
GREEN = "#4a7c59"
ORANGE = "#b5651d"
GREY = "#6b7280"

STAGES = [
    ("① 数据层", NAVY, [
        "Duolingo 学习轨迹",
        "12.85M 行 / 115k 用户",
        "—",
        "ASSISTments2009",
        "274k 交互 / 4,148 用户",
        "—",
        "中式表达 170 条",
        "11 类错误标签",
    ]),
    ("② 特征层", BLUE, [
        "间隔 log_gap",
        "时间窗 1/7/30 天",
        "知识点历史成功率",
        "用户整体水平",
        "间隔 × 熟练度交互",
        "FSRS 可提取性代理",
    ]),
    ("③ 模型层", GREEN, [
        "逻辑回归（基线）",
        "AUC 0.6917",
        "—",
        "梯度提升树",
        "AUC 0.7212",
        "—",
        "AKT 单调注意力",
        "AUC 0.7342",
    ]),
    ("④ 评估层", ORANGE, [
        "消融（逐组 ΔAUC）",
        "时间窗 +0.1322",
        "知识点异质性",
        "P95−P05 = 14.12pp",
        "策略模拟",
        "模型排程 +0.0061",
    ]),
    ("⑤ 应用层", "#7c3aed", [
        "11 类处方映射",
        "今日复习处方",
        "注意力热力图",
        "可解释 case",
        "交互 demo",
        "index.html",
    ]),
]


def main() -> None:
    fig, ax = plt.subplots(figsize=(16, 8.2))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    n = len(STAGES)
    width, gap = 2.75, 0.45
    x0 = 0.35

    for i, (title, color, items) in enumerate(STAGES):
        x = x0 + i * (width + gap)
        # 标题条
        ax.add_patch(FancyBboxPatch((x, 6.55), width, 0.62,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=color, edgecolor="none"))
        ax.text(x + width / 2, 6.86, title, ha="center", va="center",
                color="white", fontsize=13, fontweight="bold")

        # 内容盒
        h = 5.55
        ax.add_patch(FancyBboxPatch((x, 0.85), width, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor="white", edgecolor=color, linewidth=1.6))
        for j, it in enumerate(items):
            yy = 6.10 - j * 0.68
            if it == "—":
                ax.plot([x + 0.25, x + width - 0.25], [yy + 0.18, yy + 0.18],
                        color="#d1d5db", linewidth=1, linestyle=(0, (2, 2)))
            else:
                ax.text(x + width / 2, yy, it, ha="center", va="center",
                        fontsize=9.6, color="#1f2937")

        # 箭头
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x + width + 0.06, 3.6), (x + width + gap - 0.06, 3.6),
                                         arrowstyle="-|>", mutation_scale=20,
                                         color="#9ca3af", linewidth=2))

    # 底部说明
    ax.text(8.0, 0.42,
            "数据 → 特征 → 模型 → 评估 → 应用：每一环都有可复现的数字，每个数字都由 scripts/ 下的脚本产出",
            ha="center", va="center", fontsize=11, color=GREY, style="italic")

    ax.text(8.0, 7.72, "雅思错句复发预测 · 系统架构",
            ha="center", va="center", fontsize=17, fontweight="bold", color=NAVY)
    ax.text(8.0, 7.36, "Knowledge Tracing for Error Forgetting  |  全链路五环",
            ha="center", va="center", fontsize=10.5, color=GREY)

    fig.tight_layout()
    out = ROOT / "figures/architecture.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[saved] {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
