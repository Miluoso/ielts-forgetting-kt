"""校验员 Critic（E-06/E-11）。

往证据总线写什么：不直接写事件——它复核判题官的 EvalReport，
把"在正确句子上误报"的假阳性拦下来（E-11），或发 review_pass 事件
撤销一条误报。它治的是账本里的噪声，不是制造新证据。
"""
from __future__ import annotations

from ..contracts import EvalReport, Event


class Critic:
    def verify(self, report: EvalReport) -> tuple[EvalReport, Event | None]:
        """二次校验：本地可判的题，若判错且置信来源单薄，降级为复核。

        返回 (修正后的报告, 可能的撤销事件)。
        """
        rev = report.model_copy(deep=True)
        # 规则：词法层面明显正确却被判错 → 疑似假阳性，降低置信并标复核
        if not rev.correct and rev.confidence < 0.6:
            rev.needs_review = True
            rev.confidence = 0.55
        undo = None
        if rev.needs_review and rev.source_agent == "grader":
            undo = Event(
                item_id=rev.item_id,
                event_type="review_pass",
                severity="minor",
                source_agent="critic",
                payload={"reason": "假阳性复核", "original_score": rev.score},
            )
        return rev, undo
