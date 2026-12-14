"""讲解员 Explainer（E-41/E-44/E-09 讲解侧）。

往证据总线写什么：写「口语输出错 / 中式表达错」——用户说了一句，
讲解员判出不地道或有 Chinglish，就发 Event 进账本。
这是用户强调的全融点：口语中也会犯错，只要有错就可以进入遗忘曲线。

设计约束：讲解只给一句可解释提示（陶土红批注语气），不在界面堆案例/说明
（DESIGN.md §5 去 AI 味），人设只通过 system prompt 注入（E-41），不新增第五专家
（E-50 命名纠正：语音是能力层，不是专家）。
"""
from __future__ import annotations

from dataclasses import dataclass

from ..contracts import Event, TaskSpec
from ..redact import fingerprint
from .base import normalize_en


# 轻量中式表达规则骨架（E-70/71 变体：G/V/P/S 分类），避免"全靠模型"
_CHINGLISH = [
    ("with the development of", "G", "开头模板化，换成 As … has developed"),
    ("according to my opinion", "G", "according to 不接自己观点，用 In my view"),
    ("in my point of view", "G", "没有这种搭配，用 From my perspective"),
    ("very like", "V", "like 本身够强，去掉 very"),
    ("learn knowledge", "V", "搭配错，用 acquire/gain knowledge"),
]


@dataclass
class Explanation:
    sentence: str
    hint: str
    category: str          # G/V/P/S
    is_chinglish: bool


class Explainer:
    def __init__(self, persona: str = "patient"):
        # E-41：人设只通过 prompt 注入；这里只影响措辞，不影响判定
        self.persona = persona  # patient | strict

    def explain(self, spec: TaskSpec, sentence: str) -> Explanation:
        low = sentence.lower()
        for pat, cat, hint in _CHINGLISH:
            if pat in low:
                return Explanation(sentence, hint, cat, True)
        return Explanation(sentence, "表达可读；注意搭配与语境是否地道。", "-", False)

    def to_event(self, spec: TaskSpec, exp: Explanation) -> Event | None:
        """讲出的错 → 证据总线。没错返回 None（不制造假证据）。"""
        if not exp.is_chinglish:
            return None
        return Event(
            item_id=spec.item_id or 0,
            event_type="chinglish",
            severity="minor",
            source_agent="explainer",
            payload={"category": exp.category, "hint": exp.hint,
                     "sentence_fp": fingerprint(exp.sentence)},
        )
