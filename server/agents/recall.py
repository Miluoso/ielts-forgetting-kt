"""复习教练 Recall（E-24/E-25/E-29）。

往证据总线写什么：写「变式失败」——复习只出变式题、遮挡原句答案，
逼用户输出记忆而非认答案；变式没答对就写 variant_fail 事件，
这是防假掌握的关键（会认≠会用）。
ZPD：只推够得着的（难度由 FSRS 的 R 估计，太低太高都不推）。
"""
from __future__ import annotations

from dataclasses import dataclass

from ..contracts import TaskSpec
from ..fsrs import R


@dataclass
class Variant:
    item_id: int
    prompt: str       # 变式题面（换语境）
    masked_answer: str  # 遮挡的原答案
    difficulty: float


class RecallCoach:
    """从同一表达的变式生成复习题。

    词库条目结构：{t:类别, b:原句, g:地道版, w:讲解, cn:中文}。
    变式 = 用地道版 g 做题面、挖掉目标表达让用户填，原句 b 遮挡。
    """

    def build(self, spec: TaskSpec, item: dict) -> Variant:
        good = item.get("g") or item.get("b") or ""
        # 挖掉最长的实词短语作空（简单确定性策略，不过 LLM：E-34）
        import re
        words = re.findall(r"[A-Za-z][A-Za-z'-]+", good)
        target = max(words, key=len) if words else good[:6]
        prompt = good.replace(target, "______", 1)
        difficulty = 0.7 - 0.4 * spec.difficulty  # 目标R越高，给的题越容易够得着
        return Variant(
            item_id=spec.item_id or 0,
            prompt=prompt,
            masked_answer=target,
            difficulty=max(0.1, min(0.9, difficulty)),
        )

    def in_zpd(self, r_now: float, target: float = 0.90, band: float = 0.25) -> bool:
        """ZPD 判据（E-29）：可提取性在目标带内才推，避免太简单/太难。"""
        return (target - band) <= r_now <= (target + band)
