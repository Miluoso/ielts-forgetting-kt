"""决策门（E-63/64/68/69）：抽象 decide()，不绑定具体模型。

往证据总线写什么：决策门本身不写事件，它决定"哪条判错够格写进账本"——
高置信（≥0.9）自动放行写 Event，低置信升级复核，防止误报污染遗忘曲线。
这是所有 Agent 出证据前的统一闸门。
"""
from __future__ import annotations

from dataclasses import dataclass

from ..contracts import EvalReport


@dataclass
class Decision:
    verdict: str          # Choice: pass / review / reject
    confidence: float     # Noul: 0..1
    scores: dict[str, float]  # Score: 各维度分


class DecideGate:
    """jev 决策接口（E-64 三输出：Choice/Score/Noul）。

    当前用 temp0 规则实现；本地 jev 开源复现可作为可插拔后端（E-67），
    换实现不动架构——这是 E-63「Phase 0 用 decide()+temp0 替代」的落点。
    """

    def __init__(self, threshold: float = 0.9):
        self.threshold = threshold

    def decide(self, report: EvalReport) -> Decision:
        conf = report.confidence
        if conf >= self.threshold and report.needs_review is False:
            verdict = "pass"
        elif conf >= 0.6:
            verdict = "review"
        else:
            verdict = "reject"
        return Decision(
            verdict=verdict,
            confidence=conf,
            scores={"correct": 1.0 if report.correct else 0.0, "confidence": conf},
        )


def normalize_en(s: str) -> str:
    """本地刚性比对（E-07）：去标点、大小写、空白，判分不让模型稀泥。"""
    import re
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())
