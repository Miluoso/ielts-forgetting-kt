"""FastAPI 网关：前端四栏通过 API 调后端多 Agent。

设计约束（DESIGN.md）：本模块只返回 JSON 数据，不返回任何 HTML/样式/文案，
四栏界面、配色、字体、去 AI 味文案全部仍在前端，网关不碰。
初心约束：每个端点都在帮助"判错→证据→遗忘曲线"闭环，成本端点是可视化看板。

启动：uvicorn server.app:app --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import evidence_bus as eb
from .contracts import Event, TaskSpec
from .supervisor import Supervisor

app = FastAPI(title="雅思遗忘体检 · 多Agent后端", version="0.1.0")
# 本机自用：只允许带页面的本地来源与 file:// 的空来源，其余一律拒绝。
# allow_origins 里不放 "*"，本机其他站点无法读写事件库；allow_credentials 关闭以免与通配组合。
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8765",
        "http://127.0.0.1:8765",
        "null",  # file:// 打开 index.html 时浏览器的 Origin
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
sup = Supervisor()


class GradeIn(BaseModel):
    item_id: int = 0
    item_type: str = "cloze"       # cloze | judge | speak
    user_answer: str = ""
    answer: str = ""
    user_id: str = "default"


class ExplainIn(BaseModel):
    item_id: int = 0
    sentence: str = ""
    user_id: str = "default"


class ScheduleIn(BaseModel):
    candidate_ids: list[int] = []
    user_id: str = "default"


@app.get("/health")
def health():
    return {"ok": True, "agents": ["grader", "recall", "scheduler", "memory",
                                    "explainer", "critic", "decide"], "fsrs": "5"}


@app.post("/api/grade")
def grade(body: GradeIn):
    """判题 → 决策门 → 证据总线。这是遗忘曲线的主要证据来源。"""
    spec = TaskSpec(task_type="grade", item_id=body.item_id,
                    item_type=body.item_type if body.item_type in ("cloze", "judge", "speak") else "cloze")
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
    """讲解 → 口语/中式表达错进证据总线。用户定调：有错就进遗忘曲线。"""
    spec = TaskSpec(task_type="explain", item_id=body.item_id, item_type="speak")
    res = sup.run_explain(spec, body.sentence, user_id=body.user_id)
    return {
        "hint": res.report.labels[0] if res.report else "",
        "is_error": bool(res.events_written),
        "events_written": res.events_written,
    }


@app.post("/api/schedule")
def schedule(body: ScheduleIn):
    """读证据重建掌握度 → 今日队列（FSRS-5，每日封顶）。"""
    items = sup.scheduler.build(body.candidate_ids, user_id=body.user_id)
    return {"queue": [{"item_id": q.item_id, "risk": round(q.risk, 4),
                       "r_now": round(q.r_now, 4)} for q in items]}


@app.get("/api/mastery/{item_id}")
def mastery(item_id: int, user_id: str = "default"):
    """由事件重放重建掌握度（可审计）。"""
    return eb.replay(item_id, user_id)


@app.get("/api/ledger")
def ledger(item_id: int | None = None, user_id: str = "default", limit: int = 50):
    """记录簿：可回看每条证据事件。"""
    return {"events": eb.list_events(item_id, user_id, limit)}


@app.get("/api/cost")
def cost(user_id: str = "default"):
    """成本看板：Token/调用量可视化（元信息，不改记忆状态）。"""
    return eb.cost_summary(user_id)


@app.post("/api/emit")
def emit_event(event: Event, user_id: str = "default"):
    """受控写入口：供前端把本地写过的 grade 同步进账本（E-39 唯一写入口）。"""
    return {"id": eb.emit(event, user_id)}
