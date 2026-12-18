from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.db import get_db
from frameproof_api.deps import get_current_user
from frameproof_api.models.auth import User
from frameproof_api.schemas.analysis import (
    DEFAULT_ANALYSIS_GOAL,
    AnalysisJobOut,
    AnalysisMode,
    CreateAnalysisJobRequest,
    EvidenceDetailOut,
    EvidenceHitOut,
    FeedbackOut,
    FeedbackRequest,
    FollowUpMessageOut,
    FollowUpRequest,
    JobSummary,
    RevisePlanRequest,
    RouteModeRequest,
    RouteModeResponse,
)
from frameproof_api.services.agent import LlmClient, OpenAICompatibleLlmClient
from frameproof_api.services.events import stream_job_events
from frameproof_api.services.followup import FeedbackService, FollowUpService
from frameproof_api.services.jobs import AnalysisJobService
from frameproof_api.services.media import MediaService
from frameproof_api.services.ratelimit import enforce_ai_quota
from frameproof_api.services.retrieval import HybridRetrievalService

router = APIRouter(prefix="/api/analysis", tags=["analysis"])


def get_llm_client() -> LlmClient:
    return OpenAICompatibleLlmClient()


@router.post("/route", response_model=RouteModeResponse)
async def route_analysis_mode(
    payload: RouteModeRequest,
    user: Annotated[User, Depends(get_current_user)],
    llm: Annotated[LlmClient, Depends(get_llm_client)],
) -> RouteModeResponse:
    enforce_ai_quota(user.id, scope="route")
    return await llm.route_mode(payload.goal.strip())


@router.post("/jobs", response_model=AnalysisJobOut)
async def create_analysis_job(
    payload: CreateAnalysisJobRequest,
    response: Response,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AnalysisJobOut:
    enforce_ai_quota(user.id, scope="ai")
    job, from_cache = await AnalysisJobService(db).enqueue_analysis(
        user_id=user.id,
        media_id=payload.media_id,
        goal=payload.goal,
        mode=payload.mode,
    )
    response.status_code = status.HTTP_200_OK if from_cache else status.HTTP_202_ACCEPTED
    return AnalysisJobOut.model_validate(job)


@router.post("/jobs/revise", response_model=AnalysisJobOut, status_code=status.HTTP_202_ACCEPTED)
async def revise_analysis_plan(
    payload: RevisePlanRequest,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AnalysisJobOut:
    enforce_ai_quota(user.id, scope="ai")
    job = await AnalysisJobService(db).revise_plan(
        user_id=user.id,
        media_id=payload.media_id,
        goal=payload.goal,
        mode=payload.mode,
        tasks=payload.tasks,
        comment=payload.comment,
    )
    return AnalysisJobOut.model_validate(job)


@router.get("/jobs/status", response_model=AnalysisJobOut)
async def get_analysis_status(
    media_id: Annotated[uuid.UUID, Query()],
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    goal: Annotated[str, Query(min_length=1, max_length=500)] = DEFAULT_ANALYSIS_GOAL,
    mode: Annotated[AnalysisMode, Query()] = "GENERAL",
) -> AnalysisJobOut:
    job = await AnalysisJobService(db).get_latest_job(
        user_id=user.id,
        media_id=media_id,
        goal=goal,
        mode=mode,
    )
    return AnalysisJobOut.model_validate(job)


@router.get("/jobs/events")
async def get_analysis_events(
    media_id: Annotated[uuid.UUID, Query()],
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    goal: Annotated[str, Query(min_length=1, max_length=500)] = DEFAULT_ANALYSIS_GOAL,
    mode: Annotated[AnalysisMode, Query()] = "GENERAL",
) -> StreamingResponse:
    job = await AnalysisJobService(db).get_latest_job(
        user_id=user.id,
        media_id=media_id,
        goal=goal,
        mode=mode,
    )
    return StreamingResponse(
        stream_job_events(job.id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/jobs/active", response_model=list[AnalysisJobOut])
async def active_analyses(
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[AnalysisJobOut]:
    jobs = await AnalysisJobService(db).active_analyses(user.id)
    return [AnalysisJobOut.model_validate(job) for job in jobs]


@router.get("/jobs/history", response_model=list[JobSummary])
async def recent_analyses(
    media_id: Annotated[uuid.UUID, Query()],
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[JobSummary]:
    jobs = await AnalysisJobService(db).recent_analyses(user.id, media_id)
    return [JobSummary.model_validate(job) for job in jobs]


@router.get("/jobs/{job_id}", response_model=AnalysisJobOut)
async def get_analysis_job(
    job_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AnalysisJobOut:
    job = await AnalysisJobService(db).get_owned_job(user.id, job_id)
    return AnalysisJobOut.model_validate(job)


@router.get("/evidence/search", response_model=list[EvidenceHitOut])
async def search_evidence(
    media_id: Annotated[uuid.UUID, Query()],
    query: Annotated[str, Query(min_length=1, max_length=300)],
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    limit: Annotated[int, Query(ge=1, le=20)] = 8,
) -> list[EvidenceHitOut]:
    enforce_ai_quota(user.id, scope="ai")
    await MediaService(db).get_owned_media(user.id, media_id)
    return await HybridRetrievalService(db).search_evidence(media_id, query, limit=limit)


@router.get("/evidence/detail", response_model=EvidenceDetailOut)
async def get_evidence_detail(
    media_id: Annotated[uuid.UUID, Query()],
    start_ms: Annotated[int, Query(ge=0)],
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> EvidenceDetailOut:
    await MediaService(db).get_owned_media(user.id, media_id)
    return await HybridRetrievalService(db).get_evidence_detail(media_id, start_ms)


@router.post("/follow-up", response_model=FollowUpMessageOut)
async def ask_follow_up(
    payload: FollowUpRequest,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    llm: Annotated[LlmClient, Depends(get_llm_client)],
) -> FollowUpMessageOut:
    enforce_ai_quota(user.id, scope="ai")
    msg = await FollowUpService(db, llm_client=llm).ask(
        user_id=user.id,
        media_id=payload.media_id,
        question=payload.question,
        goal=payload.goal,
        mode=payload.mode,
    )
    return FollowUpMessageOut.model_validate(msg)


@router.get("/follow-up", response_model=list[FollowUpMessageOut])
async def list_follow_ups(
    media_id: Annotated[uuid.UUID, Query()],
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    goal: Annotated[str, Query(min_length=1, max_length=500)] = DEFAULT_ANALYSIS_GOAL,
    mode: Annotated[AnalysisMode, Query()] = "GENERAL",
) -> list[FollowUpMessageOut]:
    rows = await FollowUpService(db).list_history(
        user_id=user.id,
        media_id=media_id,
        goal=goal,
        mode=mode,
    )
    return [FollowUpMessageOut.model_validate(row) for row in rows]


@router.post("/feedback", response_model=FeedbackOut, status_code=status.HTTP_201_CREATED)
async def submit_feedback(
    payload: FeedbackRequest,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> FeedbackOut:
    row = await FeedbackService(db).submit(
        user_id=user.id,
        media_id=payload.media_id,
        goal=payload.goal,
        mode=payload.mode,
        rating=payload.rating,
        comment=payload.comment,
    )
    return FeedbackOut.model_validate(row)


@router.get("/feedback", response_model=list[FeedbackOut])
async def list_feedback(
    media_id: Annotated[uuid.UUID, Query()],
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[FeedbackOut]:
    rows = await FeedbackService(db).list_for_media(user_id=user.id, media_id=media_id)
    return [FeedbackOut.model_validate(row) for row in rows]
