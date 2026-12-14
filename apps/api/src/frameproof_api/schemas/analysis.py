from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

AnalysisMode = Literal["GENERAL", "LEARNING", "REVIEW", "CREATION"]
EvidenceSource = Literal["ASR", "OCR", "ASR+OCR"]
ClaimStatus = Literal["DIRECT", "CONTRADICTED", "UNVERIFIED", "MISSING"]
JobStatus = Literal[
    "queued",
    "running",
    "completed",
    "completed_with_warnings",
    "failed",
    "dead_lettered",
]

DEFAULT_ANALYSIS_GOAL = "理解视频核心内容并生成带时间戳证据的结构化分析报告"
TERMINAL_JOB_STATUSES = frozenset(
    {"completed", "completed_with_warnings", "failed", "dead_lettered"}
)


class EvidenceItem(BaseModel):
    timestamp_ms: int = Field(ge=0)
    source: EvidenceSource
    quote: str = Field(min_length=1, max_length=600)


class ConclusionItem(BaseModel):
    claim: str = Field(min_length=1, max_length=600)
    evidence_indexes: list[int] = Field(default_factory=list)


class AnalysisResultPayload(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    summary: str = Field(default="", max_length=1000)
    conclusions: list[ConclusionItem] = Field(min_length=1)
    evidence: list[EvidenceItem] = Field(min_length=1)
    suggestions: list[str] = Field(default_factory=list)
    sections: dict[str, list[str]] = Field(default_factory=dict)


class ClaimAssessment(BaseModel):
    claim_index: int
    status: ClaimStatus
    reason: str


class VerificationReport(BaseModel):
    passed: bool
    citation_match_rate: float
    claim_binding_rate: float
    timestamp_coverage_rate: float
    contradicted_claims: int
    unverified_claims: int
    missing_claims: int
    invalid_evidence_indexes: list[int] = Field(default_factory=list)
    assessments: list[ClaimAssessment] = Field(default_factory=list)


class CreateAnalysisJobRequest(BaseModel):
    media_id: uuid.UUID
    goal: str = Field(default=DEFAULT_ANALYSIS_GOAL, min_length=1, max_length=500)
    mode: AnalysisMode = "GENERAL"


class AnalysisJobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    media_id: uuid.UUID
    job_type: str
    mode: str
    goal: str
    status: str
    stage: str
    sequence: int
    attempts: int
    plan_json: dict[str, Any] | None = None
    result_json: dict[str, Any] | None = None
    evaluation_json: dict[str, Any] | None = None
    trace_json: dict[str, Any] | None = None
    error_type: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class TaskEventPayload(BaseModel):
    job_id: uuid.UUID
    media_id: uuid.UUID
    status: str
    stage: str
    sequence: int
    message: str = ""
    result_markdown: str | None = None
    evaluation: dict[str, Any] | None = None
    trace: dict[str, Any] | None = None
    error_message: str | None = None
