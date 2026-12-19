from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator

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


def _coerce_text_item(item: Any) -> str:
    """Gracefully stringify LLM bullet items when a model returns a dict instead of a string."""
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        parts: list[str] = []
        # Format Q&A-like dicts cleanly (e.g., LEARNING mode quiz items)
        q = item.get("question") or item.get("q") or item.get("title") or item.get("point")
        a = item.get("answer") or item.get("a") or item.get("explanation") or item.get("detail")
        if q:
            parts.append(str(q).strip())
        if a:
            parts.append(f"参考答案：{str(a).strip()}")
        if parts:
            return " — ".join(parts)
        kv = [
            f"{k}: {v}"
            for k, v in item.items()
            if k not in ("evidence_indexes", "evidence_index") and v not in (None, "", [])
        ]
        return " | ".join(kv) if kv else str(item)
    return str(item).strip()


class AnalysisResultPayload(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    summary: str = Field(default="", max_length=1000)
    conclusions: list[ConclusionItem] = Field(min_length=1)
    evidence: list[EvidenceItem] = Field(min_length=1)
    suggestions: list[str] = Field(default_factory=list)
    sections: dict[str, list[str]] = Field(default_factory=dict)

    @field_validator("suggestions", mode="before")
    @classmethod
    def _normalize_suggestions(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, list):
            return [s for s in (_coerce_text_item(x) for x in value) if s]
        return [_coerce_text_item(value)]

    @field_validator("sections", mode="before")
    @classmethod
    def _normalize_sections(cls, value: Any) -> dict[str, list[str]]:
        if not isinstance(value, dict):
            return {}
        normalized: dict[str, list[str]] = {}
        for key, raw_items in value.items():
            k = str(key).strip()
            if not k:
                continue
            if isinstance(raw_items, str):
                items = [raw_items.strip()] if raw_items.strip() else []
            elif isinstance(raw_items, list):
                items = [s for s in (_coerce_text_item(x) for x in raw_items) if s]
            elif raw_items is not None:
                text_item = _coerce_text_item(raw_items)
                items = [text_item] if text_item else []
            else:
                items = []
            normalized[k] = items
        return normalized


class AgentPlan(BaseModel):
    tasks: list[str] = Field(min_length=1, max_length=5)
    rationale: str = Field(default="", max_length=400)


class TaskReview(BaseModel):
    task_index: StrictInt
    status: Literal["completed", "partial", "missing"]
    reason: str = Field(default="", max_length=300)
    claim_indexes: list[StrictInt] = Field(default_factory=list)


class CriticFeedback(BaseModel):
    passed: bool
    feedback: str = Field(default="", max_length=1000)
    missing_requirements: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    required_timestamps: list[int] = Field(default_factory=list)
    task_reviews: list[TaskReview] = Field(default_factory=list)

    @field_validator("task_reviews", mode="before")
    @classmethod
    def _optional_reviews(cls, value: Any) -> list[TaskReview]:
        # A malformed optional review must not invalidate the main critique.
        reviews = []
        for item in value if isinstance(value, list) else []:
            try:
                reviews.append(TaskReview.model_validate(item))
            except ValidationError:
                continue
        return reviews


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


class JobSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    media_id: uuid.UUID
    job_type: str
    mode: str
    goal: str
    status: str
    created_at: datetime


class AnalysisJobOut(JobSummary):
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
    trace_json: dict[str, Any] | None = None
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
