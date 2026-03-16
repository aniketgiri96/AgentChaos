"""Pydantic data models shared across all components."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, Field


def _uuid() -> str:
    return str(uuid.uuid4())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── Task ─────────────────────────────────────────────────────────────

class Task(BaseModel):
    id: str = Field(default_factory=_uuid)
    goal: str
    tools: list[str]
    category: str
    environment_state: str | None = None


# ── Trajectory step ──────────────────────────────────────────────────

class Step(BaseModel):
    step: int
    thought: str
    action: str
    input: str | dict
    observation: str | dict


# ── Error event ──────────────────────────────────────────────────────

class ErrorEvent(BaseModel):
    type: str
    step: int
    detail: str | None = None


# ── Full trajectory (= one dataset sample) ───────────────────────────

class Trajectory(BaseModel):
    id: str = Field(default_factory=_uuid)
    task: str
    tools: list[str]
    environment_state: str | None = None
    trajectory: list[Step]
    errors: list[ErrorEvent] = Field(default_factory=list)
    final_answer: str
    metadata: dict = Field(default_factory=dict)


# ── Judge result (internal, not published) ────────────────────────────

class JudgeResult(BaseModel):
    trajectory_id: str
    logical_consistency: float = Field(ge=0, le=1)
    tool_usage_correctness: float = Field(ge=0, le=1)
    error_recovery_validity: float = Field(ge=0, le=1)
    overall_score: float = Field(ge=0, le=1)
    passed: bool
    reasoning: str
