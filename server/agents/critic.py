"""Critic for pre-commit false-positive checks."""

from __future__ import annotations

from ..contracts import EvalReport


class Critic:
    def verify(self, report: EvalReport) -> tuple[EvalReport, None]:
        """Mark uncertain judgments for review before any evidence is committed.

        The original judgment has not been written yet at this point. Emitting a
        synthetic review_pass as an "undo" would incorrectly become a positive
        FSRS review, so corrections of persisted events need a separate, linked
        operation and are not fabricated here.
        """
        reviewed = report.model_copy(deep=True)
        if not reviewed.correct and reviewed.confidence < 0.6:
            reviewed.needs_review = True
            reviewed.confidence = 0.55
        return reviewed, None
