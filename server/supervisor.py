"""Supervisor / Harness 编排层（E-32~39）。

设计约束：这是后端能力层，用户看不到——不改变四栏界面。
初心约束：编排层保证每条判错都经过决策门才进证据总线，不丢不滥。

- E-34：高频固定路径（判题/排期）走确定性 pipeline，不过 LLM；
- E-35：路由产物是 TaskSpec；
- E-36：硬约束集中在 STRICT_RULES，配可测断言；
- E-38：ReAct 步数上限 + 连续重复换策略；
- E-39：聊天/追问侧只读，写账本是唯一受控写入口。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .agents.base import DecideGate
from .agents.critic import Critic
from .agents.explainer import Explainer
from .agents.grader import Grader
from .agents.memory import MemoryKeeper
from .agents.recall import RecallCoach
from .agents.scheduler import Scheduler, QueueItem
from .contracts import Event, EvalReport, TaskSpec
from .redact import fingerprint

# E-36：硬约束一等公民，写成断言
STRICT_RULES = {
    "max_steps": 8,
    "no_write_in_chat": True,
    "confidence_threshold": 0.9,
    "choice_from_real_corpus": True,  # DESIGN.md §6：选择题干扰项只取同主题真实句子
    "fsrs_core_immutable": True,      # DESIGN.md §7：FSRS-5 不动
}


# 判断题的真值解析：bool("False") 在 Python 里是 True，不能直接转换字符串
_TRUE_TOKENS = {"true", "1", "yes", "y", "t", "是", "对", "正确"}


def as_bool(value) -> bool:
    """把判断题的答案解析成布尔。接受 bool、数字与常见中英文肯定词。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in _TRUE_TOKENS


@dataclass
class RunResult:
    task: TaskSpec
    report: EvalReport | None = None
    events_written: list[int] = field(default_factory=list)
    decision: str = ""
    steps: int = 0
    guard: str = ""
    queue: list[QueueItem] = field(default_factory=list)


class Supervisor:
    """supervisor → workers 编排；每轮受步数上限与重复检测保护（E-38）。"""

    def __init__(self):
        self.grader = Grader()
        self.critic = Critic()
        self.recall = RecallCoach()
        self.scheduler = Scheduler()
        self.memory = MemoryKeeper()
        self.explainer = Explainer()
        self.gate = DecideGate(STRICT_RULES["confidence_threshold"])

    def _guard(self, steps: int, seen: list[str]) -> str:
        if steps >= STRICT_RULES["max_steps"]:
            return "step-limit"
        if len(seen) >= 3 and len(set(seen[-3:])) == 1:
            return "repeat-strategy-switch"
        return ""

    def run_grade(self, spec: TaskSpec, user_answer: str, answer: str,
                  item: dict | None = None, user_id: str = "default") -> RunResult:
        """判题确定性 pipeline：grade → critic → decide → memory（不过 LLM，E-34）。"""
        seen: list[str] = []
        steps = 0
        res = RunResult(task=spec)
        if spec.item_type == "cloze":
            report = self.grader.grade_cloze(spec, user_answer, answer)
        elif spec.item_type == "judge":
            report = self.grader.grade_judge(spec, as_bool(answer), as_bool(user_answer))
        else:
            report = self.grader.grade_speak(spec, user_answer, answer)
        steps += 1
        seen.append("grade")

        report, undo = self.critic.verify(report)
        steps += 1
        seen.append("verify")

        guard = self._guard(steps, seen)
        if guard:
            res.guard = guard
            res.steps = steps
            return res

        decision = self.gate.decide(report)
        res.decision = decision.verdict
        res.report = report
        res.steps = steps
        # 只有高置信的错误才进账本（E-69）；复核通过发撤销事件
        if decision.verdict == "pass" and not report.correct:
            ev = Event(item_id=spec.item_id or 0,
                       event_type="chinglish" if spec.item_type == "speak" else "grade",
                       severity="minor" if report.score > 0 else "major",
                       source_agent="grader",
                       payload={"score": report.score,
                                "answer_fp": fingerprint(answer),
                                "user_fp": fingerprint(user_answer)})
            res.events_written.append(self.memory.record(ev, user_id))
        if undo is not None:
            res.events_written.append(self.memory.record(undo, user_id))
        return res

    def run_explain(self, spec: TaskSpec, sentence: str, user_id: str = "default") -> RunResult:
        """讲解 pipeline：explain → to_event → memory。口语错进遗忘曲线（用户定调）。"""
        exp = self.explainer.explain(spec, sentence)
        res = RunResult(task=spec, steps=1, decision="explained")
        ev = self.explainer.to_event(spec, exp)
        if ev is not None:
            res.events_written.append(self.memory.record(ev, user_id))
        res.report = EvalReport(item_id=spec.item_id or 0, correct=not exp.is_chinglish,
                                confidence=1.0, labels=[exp.category], source_agent="explainer")
        return res

    def run_schedule(self, candidate_ids: list[int], user_id: str = "default") -> RunResult:
        """排期：读证据总线重建的掌握度，出今日队列（消费者）。"""
        spec = TaskSpec(task_type="schedule", count=len(candidate_ids))
        queue = self.scheduler.build(candidate_ids, user_id)
        res = RunResult(task=spec, steps=1, decision="scheduled", queue=queue)
        return res
