"""FastAPI gateway for the optional, loopback-only learning backend."""

from __future__ import annotations

import os
from typing import Literal

from fastapi import FastAPI, Path, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import evidence_bus as eb
from . import explain as explain_mod
from .contracts import Event, TaskSpec
from .supervisor import Supervisor

USER_ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,64}$"


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class GradeIn(APIModel):
    item_id: int = Field(ge=0, le=1_000_000)
    item_type: Literal["cloze", "judge", "speak"] = "cloze"
    user_answer: str = Field(default="", max_length=10_000)
    answer: str = Field(default="", max_length=10_000)
    user_id: str = Field(default="default", min_length=1, max_length=64, pattern=USER_ID_PATTERN)


class ExplainIn(APIModel):
    item_id: int = Field(ge=0, le=1_000_000)
    sentence: str = Field(min_length=1, max_length=10_000)
    user_id: str = Field(default="default", min_length=1, max_length=64, pattern=USER_ID_PATTERN)


class ScheduleIn(APIModel):
    candidate_ids: list[int] = Field(default_factory=list, max_length=500)
    user_id: str = Field(default="default", min_length=1, max_length=64, pattern=USER_ID_PATTERN)

    @model_validator(mode="after")
    def validate_candidates(self) -> "ScheduleIn":
        if any(item_id < 0 or item_id > 1_000_000 for item_id in self.candidate_ids):
            raise ValueError("candidate IDs must be between 0 and 1,000,000")
        if len(set(self.candidate_ids)) != len(self.candidate_ids):
            raise ValueError("candidate IDs must be unique")
        return self


app = FastAPI(title="雅思遗忘体检 · 多Agent后端", version="0.2.0")
# CORS is a browser boundary, not authentication. Opaque "null" origins
# (file:// and sandboxed documents) are excluded by default because they do
# not identify a trustworthy page. Add one only for a deliberate local setup.
_DEFAULT_ALLOWED_ORIGINS = {
    "http://localhost:8765",
    "http://127.0.0.1:8765",
    "http://localhost:8899",
    "http://127.0.0.1:8899",
    "https://miluoso.github.io",
}
_EXTRA_ALLOWED_ORIGINS = {
    origin.strip()
    for origin in os.environ.get("LEARNING_API_EXTRA_ORIGINS", "").split(",")
    if origin.strip()
}
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(_DEFAULT_ALLOWED_ORIGINS | _EXTRA_ALLOWED_ORIGINS),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    allow_credentials=False,
)
sup = Supervisor()


@app.get("/health")
def health():
    return {"ok": True, "agents": ["grader", "recall", "scheduler", "memory",
                                    "explainer", "critic", "decide"], "fsrs": "5"}


@app.post("/api/grade")
def grade(body: GradeIn):
    """Grade → decision gate → evidence bus."""
    spec = TaskSpec(task_type="grade", item_id=body.item_id, item_type=body.item_type)
    res = sup.run_grade(spec, body.user_answer, body.answer, user_id=body.user_id)
    return {
        "correct": res.report.correct if res.report else None,
        "score": res.report.score if res.report else 0.0,
        "decision": res.decision,
        "events_written": res.events_written,
        "guard": res.guard,
        "steps": res.steps,
    }


@app.post("/api/explain")
def explain(body: ExplainIn):
    spec = TaskSpec(task_type="explain", item_id=body.item_id, item_type="speak")
    res = sup.run_explain(spec, body.sentence, user_id=body.user_id)
    return {
        "hint": res.report.labels[0] if res.report else "",
        "is_error": bool(res.events_written),
        "events_written": res.events_written,
    }


@app.post("/api/schedule")
def schedule(body: ScheduleIn):
    items = sup.scheduler.build(body.candidate_ids, user_id=body.user_id)
    return {"queue": [{"item_id": q.item_id, "risk": round(q.risk, 4),
                       "r_now": round(q.r_now, 4)} for q in items]}


@app.get("/api/mastery/{item_id}")
def mastery(
    item_id: int = Path(ge=0, le=1_000_000),
    user_id: str = Query(default="default", min_length=1, max_length=64, pattern=USER_ID_PATTERN),
):
    return eb.replay(item_id, user_id)


@app.get("/api/why")
def why(
    item_id: int = Query(ge=0, le=1_000_000),
    user_id: str = Query(default="default", min_length=1, max_length=64, pattern=USER_ID_PATTERN),
):
    """规则型证据解释：每条结论引用账本 event id，并已通过程序验真。"""
    return explain_mod.explain_item(item_id, user_id)


@app.get("/api/ledger")
def ledger(
    item_id: int | None = Query(default=None, ge=0, le=1_000_000),
    user_id: str = Query(default="default", min_length=1, max_length=64, pattern=USER_ID_PATTERN),
    limit: int = Query(default=50, ge=1, le=1000),
):
    return {"events": eb.list_events(item_id, user_id, limit)}


@app.get("/api/cost")
def cost(
    user_id: str = Query(default="default", min_length=1, max_length=64, pattern=USER_ID_PATTERN),
):
    return eb.cost_summary(user_id)


@app.post("/api/emit")
def emit_event(
    event: Event,
    user_id: str = Query(default="default", min_length=1, max_length=64, pattern=USER_ID_PATTERN),
):
    """Idempotent local evidence write endpoint."""
    return {"id": eb.emit(event, user_id)}
