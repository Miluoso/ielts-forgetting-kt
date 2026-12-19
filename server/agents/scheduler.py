"""Evidence-backed review queue builder."""

from __future__ import annotations

from dataclasses import dataclass

from .. import evidence_bus as eb


@dataclass
class QueueItem:
    item_id: int
    risk: float
    r_now: float
    graduated: bool


class Scheduler:
    def __init__(self, daily_cap: int = 12, target_retention: float = 0.90):
        self.daily_cap = max(1, min(500, int(daily_cap)))
        self.target = min(0.99, max(0.5, float(target_retention)))

    def build(
        self,
        candidate_ids: list[int],
        user_id: str = "default",
        cold_priority: float = 0.44,
    ) -> list[QueueItem]:
        """Sort only by actual memory evidence; cost/audit events do not count as study."""
        out: list[QueueItem] = []
        cold = min(1.0, max(0.0, float(cold_priority)))
        for item_id in dict.fromkeys(candidate_ids):
            state = eb.replay(item_id, user_id)
            if not state["reps"]:
                out.append(QueueItem(item_id, cold, 1.0 - cold, False))
                continue

            r_now = state.get("r_now")
            r_now = min(1.0, max(0.0, float(r_now or 0.0)))
            stability = max(0.0, float(state.get("s") or 0.0))
            fragility = 1.0 - min(1.0, stability / 10.0)
            risk = max(1.0 - r_now, fragility)
            graduated = state["reps"] >= 5 and r_now >= 0.97
            out.append(QueueItem(item_id, risk, r_now, graduated))

        out.sort(key=lambda item: (item.graduated, -item.risk))
        return [item for item in out if not item.graduated][: self.daily_cap]
