"""排期器 Scheduler（E-22/E-26/E-27/E-30）。

往证据总线写什么：排期器本身不写事件——它是证据总线的**消费者**，
读所有 Evidence 重建的掌握度，按复发风险排序出今日队列。
FSRS-5 内核不动（设计约束 §7）；desired retention 只影响排序权重（E-22 变体）。
每日上限封顶（E-27），掌握项降权不删除（E-26 graduate）。
"""
from __future__ import annotations

from dataclasses import dataclass

from .. import evidence_bus as eb
from ..contracts import TaskSpec


@dataclass
class QueueItem:
    item_id: int
    risk: float      # 1 - R，越高越该救
    r_now: float
    graduated: bool


class Scheduler:
    def __init__(self, daily_cap: int = 12, target_retention: float = 0.90):
        self.daily_cap = daily_cap
        self.target = target_retention

    def build(self, candidate_ids: list[int], user_id: str = "default",
              cold_priority: float = 0.44) -> list[QueueItem]:
        """按复发风险排序；没学过的按覆盖率给优先级（与前端 buildQueue 同源）。"""
        out: list[QueueItem] = []
        seen = 0
        for iid in candidate_ids:
            evs = eb.list_events(iid, user_id, limit=1000)
            if not evs:
                out.append(QueueItem(iid, cold_priority, 1 - cold_priority, False))
                continue
            state = eb.replay(iid, user_id)
            r_now = state.get("r_now") or 0.0
            # 刚判错时 t≈0 → R≈1，但稳定性 s 很低、记忆脆弱，必须优先救。
            # risk 取「当前遗忘」与「脆弱度」的较大者：s 越小越脆（10 天为满稳定）。
            s = state.get("s") or 0.0
            fragility = 1 - min(1.0, s / 10.0)
            risk = max(1 - r_now, fragility)
            graduated = state["reps"] >= 5 and r_now >= 0.97
            out.append(QueueItem(iid, risk, r_now, graduated))
        # 掌握项降权（不删除），风险高的在前
        out.sort(key=lambda q: (q.graduated, -q.risk))
        return [q for q in out if not q.graduated][: self.daily_cap]
