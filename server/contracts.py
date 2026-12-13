"""三个结构化契约：Agent 之间只传 schema，不传自由文本。

设计约束（DESIGN.md 0.1）：设计是最高闸门；本模块只定义数据结构，
不产生任何界面元素，不改变四栏布局、配色、字体。

初心约束（DESIGN.md 0.2）：每个契约都必须能落到证据总线。
Event 是所有 Agent 输出的共同归宿——任何环节判出的错都归一化成 Event，
由 FSRS 更新掌握度。写不进 Event 的功能不进产品。
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


class TaskSpec(BaseModel):
    """意图路由的结构化产物（E-35）。固定 schema，下游不脑补。"""

    task_type: Literal[
        "grade",        # 判题：判一句对不对
        "recall",       # 复习：出变式题
        "schedule",     # 排期：算今日队列
        "explain",      # 讲解：口语输出纠错
        "verify",       # 校验：critic 二次过
        "cost",         # 成本：Token/账本可视化
    ]
    item_id: int | None = Field(default=None, description="词库条目 ID；排期任务可为空")
    item_type: Literal["cloze", "judge", "speak", "none"] = "none"
    difficulty: float = Field(default=0.5, ge=0.0, le=1.0, description="ZPD 难度，够得着优先")
    count: int = Field(default=1, ge=1, le=50)
    # 约束快照（E-36）：把"不能做什么"冻结进 spec，不散在 prompt 里
    constraints: dict[str, Any] = Field(default_factory=dict)
    ts: int = Field(default_factory=_now_ms)


class ErrorSpan(BaseModel):
    """一处错误的位置与归因（E-08）。"""

    start: int
    end: int
    text: str
    severity: Literal["major", "minor", "style"] = "minor"
    label: str = ""


class EvalReport(BaseModel):
    """判题官的结构化评测单（E-08）。

    关键是 confidence（E-69）：高置信才自动写证据，低置信升级复核，
    防止和事佬幻觉与假阳性污染遗忘账本（E-01/E-02/E-11）。
    """

    item_id: int
    task_id: str = ""
    correct: bool
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    spans: list[ErrorSpan] = Field(default_factory=list)
    labels: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    needs_review: bool = False
    source_agent: str = "grader"
    ts: int = Field(default_factory=_now_ms)

    @model_validator(mode="after")
    def _derive_review(self) -> "EvalReport":
        # E-69：置信度阈值分级，低于 0.9 交复核
        if self.confidence < 0.9:
            self.needs_review = True
        return self


class Event(BaseModel):
    """证据总线的货币（E-19 事件溯源）。

    任何 Agent 判出的错都归一化成 Event，写进同一个掌握度账本。
    掌握度可由事件重放重建（可审计、可回滚、可纠错）。
    """

    item_id: int
    event_type: Literal[
        "grade",         # 复习题判错
        "speak",         # 口语输出错（讲解员判出）
        "chinglish",     # 中式表达错
        "variant_fail",  # 变式没答对（防假掌握）
        "review_pass",   # 复核通过，撤销一条误报
        "cost",          # 成本事件，只进看板不进 FSRS
    ]
    severity: Literal["major", "minor", "style"] = "minor"
    source_agent: str
    payload: dict[str, Any] = Field(default_factory=dict)
    ts: int = Field(default_factory=_now_ms)

    @property
    def feeds_fsrs(self) -> bool:
        """是否喂给遗忘曲线。成本事件只可视化，不改记忆状态。"""
        return self.event_type != "cost"

    @property
    def grade(self) -> int:
        """Event → FSRS 评分 0..3（与前端 writeGrade 的 g 对齐）。

        主错=0（Again），次错=1（Hard），仅风格问题=2（Good），
        复核通过=3（Easy）。这样"只要有错就可以进入遗忘曲线"有统一落点。
        """
        if self.event_type == "review_pass":
            return 3
        if self.severity == "major":
            return 0
        if self.severity == "minor":
            return 1
        return 2
