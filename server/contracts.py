"""Structured contracts shared by the optional local learning backend."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class TaskSpec(ContractModel):
    task_type: Literal["grade", "recall", "schedule", "explain", "verify", "cost"]
    item_id: int | None = Field(default=None, ge=0, le=1_000_000)
    item_type: Literal["cloze", "judge", "speak", "none"] = "none"
    difficulty: float = Field(default=0.5, ge=0.0, le=1.0)
    count: int = Field(default=1, ge=1, le=50)
    constraints: dict[str, Any] = Field(default_factory=dict)
    ts: int = Field(default_factory=_now_ms, gt=0)


class ErrorSpan(ContractModel):
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str = Field(max_length=10_000)
    severity: Literal["major", "minor", "style"] = "minor"
    label: str = Field(default="", max_length=80)

    @model_validator(mode="after")
    def validate_range(self) -> "ErrorSpan":
        if self.end < self.start:
            raise ValueError("end must be greater than or equal to start")
        return self


class EvalReport(ContractModel):
    item_id: int = Field(ge=0, le=1_000_000)
    task_id: str = Field(default="", max_length=128)
    correct: bool
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    spans: list[ErrorSpan] = Field(default_factory=list, max_length=100)
    labels: list[str] = Field(default_factory=list, max_length=50)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    needs_review: bool = False
    source_agent: str = Field(default="grader", min_length=1, max_length=64)
    ts: int = Field(default_factory=_now_ms, gt=0)

    @model_validator(mode="after")
    def derive_review(self) -> "EvalReport":
        if self.confidence < 0.9:
            self.needs_review = True
        return self


class Event(ContractModel):
    item_id: int = Field(ge=0, le=1_000_000)
    event_type: Literal[
        "grade", "speak", "chinglish", "variant_fail", "review_pass", "cost"
    ]
    severity: Literal["major", "minor", "style"] = "minor"
    source_agent: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$")
    payload: dict[str, Any] = Field(default_factory=dict)
    ts: int = Field(default_factory=_now_ms, gt=0)
    event_key: str | None = Field(
        default=None,
        min_length=1,
        max_length=180,
        pattern=r"^[A-Za-z0-9_.:-]+$",
    )

    @field_validator("payload")
    @classmethod
    def validate_payload_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("payload must contain JSON-safe values") from exc
        if len(encoded.encode("utf-8")) > 16 * 1024:
            raise ValueError("payload exceeds 16 KiB")
        return value

    @model_validator(mode="after")
    def validate_event_payload(self) -> "Event":
        if self.event_type == "grade" and self.source_agent == "frontend":
            grade = self.payload.get("g")
            if type(grade) is not int or not 0 <= grade <= 3:
                raise ValueError("frontend grade events require payload.g in 0..3")
            cat_seed = self.payload.get("cat_seed")
            if cat_seed is not None:
                if (isinstance(cat_seed, bool) or not isinstance(cat_seed, (int, float))
                        or not math.isfinite(float(cat_seed)) or not -5 <= cat_seed <= 5):
                    raise ValueError("frontend cat_seed must be finite and between -5 and 5")

        if self.event_type == "cost":
            tokens = self.payload.get("tokens", 0)
            usd = self.payload.get("usd", 0.0)
            if type(tokens) is not int or not 0 <= tokens <= 100_000_000:
                raise ValueError("cost tokens must be an integer between 0 and 100,000,000")
            if (isinstance(usd, bool) or not isinstance(usd, (int, float))
                    or not math.isfinite(float(usd)) or not 0 <= usd <= 1_000_000):
                raise ValueError("cost usd must be finite and between 0 and 1,000,000")
        return self

    @property
    def feeds_fsrs(self) -> bool:
        # A review_pass is an audit/correction marker, not a new successful review.
        return self.event_type in {"grade", "speak", "chinglish", "variant_fail"}

    @property
    def grade(self) -> int:
        # The browser stores 0..3; preserve the exact four-level rating in SQLite.
        if self.event_type == "grade" and self.source_agent == "frontend":
            return self.payload["g"]
        if self.event_type == "review_pass":
            return 3
        if self.severity == "major":
            return 0
        if self.severity == "minor":
            return 1
        return 2
