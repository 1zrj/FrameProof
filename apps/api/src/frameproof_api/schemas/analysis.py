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

MODE_REQUIRED_SECTIONS: dict[AnalysisMode, tuple[str, ...]] = {
    "GENERAL": (),
    "LEARNING": ("outline", "keypoints", "quiz", "pitfalls"),
    "REVIEW": ("fallacies", "exaggerations", "omissions", "doubtful"),
    "CREATION": ("highlights", "titles", "intro", "script"),
}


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


class AgentPlan(BaseModel):
    tasks: list[str] = Field(min_length=1, max_length=5)
    rationale: str = Field(default="", max_length=400)


class CriticFeedback(BaseModel):
    passed: bool
    feedback: str = Field(default="", max_length=1000)
    missing_requirements: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    required_timestamps: list[int] = Field(default_factory=list)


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


class RouteModeRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=500)


class RouteModeResponse(BaseModel):
    mode: AnalysisMode
    reason: str


class CreateAnalysisJobRequest(BaseModel):
    media_id: uuid.UUID
    goal: str = Field(default=DEFAULT_ANALYSIS_GOAL, min_length=1, max_length=500)
    mode: AnalysisMode = "GENERAL"


class RevisePlanRequest(BaseModel):
    media_id: uuid.UUID
    goal: str = Field(min_length=1, max_length=500)
    mode: AnalysisMode = "GENERAL"
    tasks: list[str] = Field(min_length=1, max_length=5)
    comment: str = Field(default="", max_length=500)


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
    critique_json: dict[str, Any] | None = None
    result_json: dict[str, Any] | None = None
    previous_result_json: dict[str, Any] | None = None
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
    plan: dict[str, Any] | None = None
    result_markdown: str | None = None
    evaluation: dict[str, Any] | None = None
    trace: dict[str, Any] | None = None
    error_message: str | None = None


class EvidenceHitOut(BaseModel):
    start_ms: int
    end_ms: int
    source: EvidenceSource
    score: float
    snippet: str


class EvidenceDetailOut(BaseModel):
    start_ms: int
    end_ms: int
    transcript: str
    ocr_texts: list[str]
    evidence_frames: list[str]


class FollowUpRequest(BaseModel):
    media_id: uuid.UUID
    question: str = Field(min_length=1, max_length=500)
    goal: str = Field(default=DEFAULT_ANALYSIS_GOAL, min_length=1, max_length=500)
    mode: AnalysisMode = "GENERAL"


class FollowUpMessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    question: str
    answer: str
    citations_json: list[dict[str, Any]]
    created_at: datetime


class FeedbackRequest(BaseModel):
    media_id: uuid.UUID
    goal: str = Field(default=DEFAULT_ANALYSIS_GOAL, min_length=1, max_length=500)
    mode: AnalysisMode = "GENERAL"
    rating: Literal[-1, 1]
    comment: str = Field(default="", max_length=500)


class FeedbackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    media_id: uuid.UUID
    rating: int
    comment: str
    created_at: datetime
