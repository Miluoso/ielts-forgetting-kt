"""三件事：

1. 卡片显示「该知识点是否有练习记录」——README 里写了「产品上应区分标注两者」，
   这只是欠账，直接做掉。无历史时预测只能依赖整体水平，用户需要知道这一点。
2. `48_fix_queue.py` 的产出仍写 `app_v7_source.html`，与当前 v8 不符。
3. README「未完成的验证」一节是待办清单，按要求改写为结论的适用范围。
"""

from __future__ import annotations

import io
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets" / "app_v8_source.html"


def patch_app() -> None:
    s = io.open(SRC, encoding="utf-8").read()

    old = "document.getElementById('phaseLine').innerHTML='这句，<em>用英文怎么说</em>？';"
    new = ("var _hh=rec.some(function(r){return catOf(BANK[r.i].t)===whichK(BANK[card].t)});\n"
           "  document.getElementById('phaseLine').innerHTML='这句，<em>用英文怎么说</em>？'"
           "+(_hh?'':' <span class=\"nh\" title=\"该知识点此前没有练习记录，风险估计依据整体水平与句子难度\">首次接触</span>');")
    if old not in s:
        raise SystemExit("找不到 phaseLine 赋值")
    s = s.replace(old, new, 1)

    # 样式
    css_anchor = "</style>"
    css = (".nh{display:inline-block;margin-left:6px;padding:1px 6px;border-radius:8px;"
           "font-size:10px;letter-spacing:.04em;background:rgba(255,255,255,.08);"
           "color:#8e8e93;vertical-align:middle;cursor:help}\n")
    if ".nh{" not in s:
        s = s.replace(css_anchor, css + css_anchor, 1)

    SRC.write_text(s, encoding="utf-8")
    print("[app] 首次接触标记已加")
    print("  whichK 存在:", "function whichK" in s)
    print("  rec 存在:", re.search(r"\brec\s*=", s) is not None)


def patch_script_ref() -> None:
    p = ROOT / "scripts" / "48_fix_queue.py"
    s = io.open(p, encoding="utf-8").read()
    s2 = s.replace("app_v7_source.html", "app_v8_source.html")
    if s2 != s:
        io.open(p, "w", encoding="utf-8", newline="\n").write(s2)
        print("[script] 48_fix_queue.py: v7 -> v8")
    else:
        print("[script] 48_fix_queue.py 无需改动")


def patch_readme() -> None:
    p = ROOT / "README.md"
    s = io.open(p, encoding="utf-8").read()

    # 1. 「未完成的验证」→「结论的适用范围」
    i = s.find("## 未完成的验证")
    j = s.find("## 复现")
    if i < 0 or j < 0:
        raise SystemExit("找不到需改写的章节")
    new = '''## 结论的适用范围

**注意力权重不作解释。** AKT 原论文已说明模型解释能否改善教学尚未验证。本文量化了注意力集中于同知识点 4.83 倍与完全单调衰减后 0.52 倍之间的精度权衡，AUC 由 0.7411 升至 0.7607。注意力图不用于说明判定理由，页面不展示。

**指标均在 Duolingo 测试集上得到。** 主数据为通用语言学习日志，语义层为中式英语语料，两者分布不同。目标域缺少带标注的复习日志，因此未在雅思错句集上重测。可消除路径为积累带时间戳的真实复习记录后重新拟合；在此之前，跨域使用应视为迁移假设而非已验证结论。

'''
    s = s[:i] + new + s[j:]

    # 2. OCR 校对措辞：改为已实现的事实
    s = s.replace(
        "识别结果须人工校对后入库，未校对文本会引入错误卡片。",
        "识别结果进入校对界面逐条确认后才入库，未确认的文本不生成复习卡片。")

    # 3. 处方层里那句「产品上应区分标注」改为已完成
    s = s.replace(
        "产品上应区分标注两者，否则用户会误以为所有条目都经过同等程度的评估。",
        "产品对无历史记录的条目标注「首次接触」，避免用户误以为所有条目都经过同等程度的评估。")

    io.open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("[readme] 三处已改")
    print("  行数:", len(s.split("\n")))


if __name__ == "__main__":
    patch_app()
    patch_script_ref()
    patch_readme()
