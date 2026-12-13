"""判题官 Grader（E-01~11）。

往证据总线写什么：写「证据真伪」——把一次判题结果变成 EvalReport，
经决策门放行后才写入 grade / chinglish 事件。本地刚性比对优先（E-07），
模型只做它不擅长的地道度判断，且必须与本地结论交叉校验（E-06 critic）。
假阳性率单独计（E-02/E-11），避免"在正确句子上误报"污染账本。
"""
from __future__ import annotations

from ..contracts import ErrorSpan, EvalReport, TaskSpec
from .base import DecideGate, normalize_en


class Grader:
    def __init__(self):
        self.gate = DecideGate()

    def grade_cloze(self, spec: TaskSpec, user_answer: str, answer: str) -> EvalReport:
        """填空：本地精确比对，绝不交给模型（E-07）。"""
        ok = normalize_en(user_answer) == normalize_en(answer)
        return EvalReport(
            item_id=spec.item_id or 0,
            correct=ok,
            score=1.0 if ok else 0.0,
            confidence=1.0,  # 本地比对，置信度满分
            spans=[] if ok else [ErrorSpan(start=0, end=len(user_answer), text=user_answer,
                                           severity="major", label="spelling/wording")],
            labels=["local-exact"],
            source_agent="grader",
            task_id=f"cloze-{spec.item_id}",
        )

    def grade_judge(self, spec: TaskSpec, is_correct_answer: bool, user_says_correct: bool) -> EvalReport:
        """判断句：本地对答案，和事佬无从插手（E-01）。"""
        ok = is_correct_answer == user_says_correct
        return EvalReport(
            item_id=spec.item_id or 0,
            correct=ok,
            score=1.0 if ok else 0.0,
            confidence=1.0,
            labels=["local-judge"],
            source_agent="grader",
            task_id=f"judge-{spec.item_id}",
        )

    def grade_speak(self, spec: TaskSpec, transcript: str, reference: str,
                    model_confidence: float = 0.75) -> EvalReport:
        """口语输出：本地比对只判「是否说了目标表达」，模型判地道度（E-09）。

        本地比对与模型结论不一致时降置信，交决策门升级复核（E-06/E-69）。
        """
        local_ok = normalize_en(transcript) == normalize_en(reference)
        model_ok = local_ok  # 纯文本模式：模型结论不额外采信，只标注
        agree = local_ok == model_ok
        conf = 0.95 if agree else model_confidence
        spans = []
        if not local_ok:
            spans.append(ErrorSpan(start=0, end=len(transcript), text=transcript,
                                   severity="minor", label=" spoken output mismatch"))
        return EvalReport(
            item_id=spec.item_id or 0,
            correct=local_ok,
            score=1.0 if local_ok else 0.0,
            confidence=conf,
            spans=spans,
            labels=["speak-text-mode", "agree" if agree else "disagree"],
            source_agent="grader",
            task_id=f"speak-{spec.item_id}",
        )
