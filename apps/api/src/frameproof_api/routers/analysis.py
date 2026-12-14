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
)
from frameproof_api.services.events import stream_job_events
from frameproof_api.services.jobs import AnalysisJobService

router = APIRouter(prefix="/api/analysis", tags=["analysis"])


@router.post("/jobs", response_model=AnalysisJobOut)
async def create_analysis_job(
    payload: CreateAnalysisJobRequest,
    response: Response,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AnalysisJobOut:
    job, from_cache = await AnalysisJobService(db).enqueue_analysis(
        user_id=user.id,
        media_id=payload.media_id,
        goal=payload.goal,
        mode=payload.mode,
    )
    response.status_code = status.HTTP_200_OK if from_cache else status.HTTP_202_ACCEPTED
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


@router.get("/jobs/{job_id}", response_model=AnalysisJobOut)
async def get_analysis_job(
    job_id: uuid.UUID,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AnalysisJobOut:
    job = await AnalysisJobService(db).get_owned_job(user.id, job_id)
    return AnalysisJobOut.model_validate(job)
