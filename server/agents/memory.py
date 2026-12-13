"""记录官 Memory（E-16/E-19/E-20/E-21）。

往证据总线写什么：记录官是所有 Event 的唯一写入者（单一写入者原则，E-19），
并负责两件容易混的事分开（E-20）：
  - 会话压缩：按 token 阈值，只影响当前会话上下文；
  - 记忆老化：按时间+掌握度+证据数，影响长期记录（降权/归档，不硬删）。
模型负责理解与生成，算法负责记账（E-16）——这里只有算法，没有模型。
"""
from __future__ import annotations

from .. import evidence_bus as eb
from ..contracts import Event


class MemoryKeeper:
    def __init__(self, compact_threshold: int = 4000,
                 age_days: int = 30, graduate_reps: int = 5):
        self.compact_threshold = compact_threshold
        self.age_days = age_days
        self.graduate_reps = graduate_reps

    def record(self, event: Event, user_id: str = "default") -> int:
        """唯一 Event 写入口：任何 Agent 的判错都走这里进账本。"""
        return eb.emit(event, user_id)

    def maybe_compact(self, user_id: str, messages: list[dict], token_count: int) -> list[dict]:
        """会话压缩（E-20）：超阈值保留首尾，中间折叠，不动长期记忆。"""
        if token_count < self.compact_threshold:
            return messages
        keep = 2
        compacted = messages[:keep] + [
            {"role": "system", "content": f"[{len(messages) - 2 * keep} 条中间消息已压缩]"}
        ] + messages[-keep:]
        eb.compact_session(user_id, compacted, token_count)
        return compacted

    def should_age(self, item_id: int, user_id: str = "default") -> bool:
        """记忆老化判据（E-26 graduate）：证据够 + 记得牢 → 降权归档。"""
        state = eb.replay(item_id, user_id)
        return state["reps"] >= self.graduate_reps and (state.get("r_now") or 0) >= 0.97
