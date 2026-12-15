from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.db import get_db
from frameproof_api.deps import require_admin
from frameproof_api.errors import AppError
from frameproof_api.models.analysis import AnalysisJob
from frameproof_api.models.auth import User
from frameproof_api.schemas.analysis import AnalysisJobOut
from frameproof_api.services.events import publish_job_event

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/failed-jobs", response_model=list[AnalysisJobOut])
async def list_failed_jobs(
    _admin: Annotated[User, Depends(require_admin)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[AnalysisJobOut]:
    stmt = (
        select(AnalysisJob)
        .where(AnalysisJob.status.in_(("failed", "dead_lettered")))
        .order_by(AnalysisJob.created_at.desc())
        .limit(100)
    )
    rows = list((await db.scalars(stmt)).all())
    return [AnalysisJobOut.model_validate(row) for row in rows]


@router.post(
    "/failed-jobs/{job_id}/replay",
    response_model=AnalysisJobOut,
    status_code=status.HTTP_202_ACCEPTED,
)
async def replay_failed_job(
    job_id: uuid.UUID,
    _admin: Annotated[User, Depends(require_admin)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> AnalysisJobOut:
    job = await db.scalar(select(AnalysisJob).where(AnalysisJob.id == job_id).with_for_update())
    if job is None:
        raise AppError(404, "JOB_NOT_FOUND", "Job not found.")
    if job.status not in ("failed", "dead_lettered"):
        raise AppError(409, "JOB_NOT_FAILED", "Only failed or dead-lettered jobs can be replayed.")

    job.status = "queued"
    job.stage = "MANUAL_REPLAY"
    job.attempts = 0
    job.error_type = None
    job.error_message = None
    job.next_run_at = datetime.now(UTC)
    job.sequence += 1
    await publish_job_event(db, job)
    await db.commit()
    await db.refresh(job)
    return AnalysisJobOut.model_validate(job)
