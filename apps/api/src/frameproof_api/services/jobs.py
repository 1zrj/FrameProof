from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.config import Settings, get_settings
from frameproof_api.db import get_session_factory
from frameproof_api.errors import AppError
from frameproof_api.models.analysis import AnalysisJob
from frameproof_api.models.media import MediaFile, VideoSegment
from frameproof_api.schemas.analysis import AnalysisMode
from frameproof_api.services.agent import (
    EvidenceVerifier,
    LlmClient,
    OpenAICompatibleLlmClient,
    format_segments_for_prompt,
    render_analysis_markdown,
)
from frameproof_api.services.events import publish_job_event
from frameproof_api.services.media import MediaService
from frameproof_api.services.pipeline import VideoContextBuilder

logger = logging.getLogger(__name__)

_SECRET_REDACT_RE = re.compile(
    r"(Bearer\s+\S+|sk-[A-Za-z0-9_\-]{8,}|(?:api[_-]?key|token|secret)\s*[=:]\s*\S+)",
    re.IGNORECASE,
)


def compute_goal_digest(goal: str, mode: AnalysisMode) -> str:
    canonical = f"{mode}\x1f{goal.strip()}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def redact_secrets(message: str) -> str:
    return _SECRET_REDACT_RE.sub("[REDACTED]", message)[:1000]


class AnalysisJobService:
    """Manages analysis job lifecycle: enqueue, single-in-flight fence, status lookup."""

    def __init__(self, db: AsyncSession, settings: Settings | None = None) -> None:
        self.db = db
        self.settings = settings or get_settings()

    async def enqueue_analysis(
        self,
        *,
        user_id: uuid.UUID,
        media_id: uuid.UUID,
        goal: str,
        mode: AnalysisMode = "GENERAL",
    ) -> tuple[AnalysisJob, bool]:
        """Enqueue a new analysis job or return a cached completed job.

        Returns `(job, from_cache)`. Raises HTTP 409 if an identical active job exists.
        """
        await MediaService(self.db, settings=self.settings).get_owned_media(user_id, media_id)
        cleaned_goal = goal.strip()
        digest = compute_goal_digest(cleaned_goal, mode)

        # Return latest completed job immediately if cached
        cached = await self.db.scalar(
            select(AnalysisJob)
            .where(
                AnalysisJob.media_id == media_id,
                AnalysisJob.user_id == user_id,
                AnalysisJob.job_type == "ANALYSIS",
                AnalysisJob.goal_digest == digest,
                AnalysisJob.status.in_(("completed", "completed_with_warnings")),
            )
            .order_by(AnalysisJob.created_at.desc())
            .limit(1)
        )
        if cached is not None:
            return cached, True

        job = AnalysisJob(
            user_id=user_id,
            media_id=media_id,
            job_type="ANALYSIS",
            mode=mode,
            goal=cleaned_goal,
            goal_digest=digest,
            status="queued",
            stage="QUEUED",
            sequence=1,
            max_attempts=3,
        )
        self.db.add(job)
        try:
            await self.db.flush()
            await publish_job_event(self.db, job)
            await self.db.commit()
        except IntegrityError as exc:
            await self.db.rollback()
            raise AppError(
                409,
                "JOB_ALREADY_ACTIVE",
                "An analysis job for this video, goal, and mode is already in progress.",
            ) from exc

        await self.db.refresh(job)
        return job, False

    async def get_latest_job(
        self,
        *,
        user_id: uuid.UUID,
        media_id: uuid.UUID,
        goal: str,
        mode: AnalysisMode = "GENERAL",
    ) -> AnalysisJob:
        await MediaService(self.db, settings=self.settings).get_owned_media(user_id, media_id)
        digest = compute_goal_digest(goal.strip(), mode)
        job = await self.db.scalar(
            select(AnalysisJob)
            .where(
                AnalysisJob.media_id == media_id,
                AnalysisJob.user_id == user_id,
                AnalysisJob.job_type == "ANALYSIS",
                AnalysisJob.goal_digest == digest,
            )
            .order_by(AnalysisJob.created_at.desc())
            .limit(1)
        )
        if job is None:
            raise AppError(404, "JOB_NOT_FOUND", "No analysis job found for this goal and mode.")
        return job

    async def get_owned_job(self, user_id: uuid.UUID, job_id: uuid.UUID) -> AnalysisJob:
        job = await self.db.scalar(
            select(AnalysisJob).where(AnalysisJob.id == job_id, AnalysisJob.user_id == user_id)
        )
        if job is None:
            raise AppError(404, "JOB_NOT_FOUND", "Analysis job not found.")
        return job


class AnalysisWorker:
    """Async PostgreSQL SKIP LOCKED job runner executing VideoContext -> LLM -> EvidenceVerifier."""

    def __init__(
        self,
        *,
        llm_client: LlmClient | None = None,
        verifier: EvidenceVerifier | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm_client: LlmClient = llm_client or OpenAICompatibleLlmClient(self.settings)
        self.verifier: EvidenceVerifier = verifier or EvidenceVerifier()
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run_loop(), name="frameproof-analysis-worker")

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                worked = await self.run_once()
                if not worked:
                    await asyncio.sleep(self.settings.worker_poll_interval_seconds)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unexpected error in AnalysisWorker poll loop")
                await asyncio.sleep(self.settings.worker_poll_interval_seconds)

    async def claim_next_job(self, db: AsyncSession) -> AnalysisJob | None:
        """Atomically claim one queued job using PostgreSQL FOR UPDATE SKIP LOCKED."""
        now = datetime.now(UTC)
        stmt = (
            select(AnalysisJob)
            .where(
                AnalysisJob.status == "queued",
                AnalysisJob.next_run_at <= now,
            )
            .order_by(AnalysisJob.created_at.asc())
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        job = await db.scalar(stmt)
        if job is None:
            return None

        job.status = "running"
        job.stage = "CONSUMING"
        job.attempts += 1
        job.sequence += 1
        await publish_job_event(db, job)
        await db.commit()
        await db.refresh(job)
        return job

    async def run_once(self) -> bool:
        async with get_session_factory()() as db:
            job = await self.claim_next_job(db)
            if job is None:
                return False
            job_id = job.id

        await self.execute_job(job_id)
        return True

    async def execute_job(self, job_id: uuid.UUID) -> AnalysisJob:
        stage_durations: dict[str, int] = {}

        async with get_session_factory()() as db:
            job = await db.scalar(select(AnalysisJob).where(AnalysisJob.id == job_id))
            if job is None:
                raise LookupError(f"Job {job_id} not found")

            media = await db.scalar(select(MediaFile).where(MediaFile.id == job.media_id))
            if media is None:
                await self._mark_failed(
                    db,
                    job,
                    ValueError("Media file no longer exists."),
                    permanent=True,
                )
                return job

            try:
                # Stage 1: VideoContext (load existing segments or build via dual-branch pipeline)
                await self._advance_stage(db, job, "VIDEO_CONTEXT")
                t0 = time.perf_counter()
                segments = await self._ensure_segments(db, media)
                stage_durations["VIDEO_CONTEXT"] = int((time.perf_counter() - t0) * 1000)
                await self._advance_stage(db, job, "CONTEXT_COMPLETED")

                # Stage 2: Executor (structured LLM generation, skip if draft checkpoint exists)
                if job.draft_json is None:
                    await self._advance_stage(db, job, "EXECUTOR_STARTED")
                    context_text = format_segments_for_prompt(segments)
                    llm_res = await self.llm_client.generate_analysis(
                        goal=job.goal,
                        mode=job.mode,  # type: ignore[arg-type]
                        context_text=context_text,
                    )
                    stage_durations["EXECUTOR"] = llm_res.duration_ms
                    job.draft_json = llm_res.payload.model_dump(mode="json")
                    job.trace_json = {
                        "model": llm_res.model,
                        "estimated_tokens": llm_res.estimated_tokens,
                        "json_retries": llm_res.json_retries,
                        "stage_duration_ms": dict(stage_durations),
                    }
                    await self._advance_stage(db, job, "EXECUTOR_COMPLETED")
                    payload = llm_res.payload
                else:
                    from frameproof_api.schemas.analysis import AnalysisResultPayload

                    payload = AnalysisResultPayload.model_validate(job.draft_json)

                # Stage 3: Deterministic Evidence Verification (anti-hallucination gate)
                await self._advance_stage(db, job, "CRITIC_STARTED")
                t_ver = time.perf_counter()
                report = self.verifier.verify(payload, segments)
                stage_durations["CRITIC"] = int((time.perf_counter() - t_ver) * 1000)

                markdown = render_analysis_markdown(payload, report)
                job.evaluation_json = report.model_dump(mode="json")
                job.result_json = {
                    "structured": payload.model_dump(mode="json"),
                    "markdown": markdown,
                }
                trace = dict(job.trace_json or {})
                merged_durations = dict(trace.get("stage_duration_ms", {}))
                merged_durations.update(stage_durations)
                trace["stage_duration_ms"] = merged_durations
                job.trace_json = trace

                if report.passed:
                    job.status = "completed"
                    job.stage = "ANALYSIS_COMPLETED"
                else:
                    job.status = "completed_with_warnings"
                    job.stage = "ANALYSIS_COMPLETED_WITH_WARNINGS"

                job.error_type = None
                job.error_message = None
                job.sequence += 1
                await publish_job_event(db, job)
                await db.commit()
                await db.refresh(job)
                return job

            except Exception as exc:
                permanent = isinstance(exc, (ValueError, FileNotFoundError, LookupError))
                await self._mark_failed(db, job, exc, permanent=permanent)
                await db.refresh(job)
                return job

    async def _ensure_segments(
        self,
        db: AsyncSession,
        media: MediaFile,
    ) -> list[VideoSegment]:
        existing = list(
            (
                await db.scalars(
                    select(VideoSegment)
                    .where(VideoSegment.media_id == media.id)
                    .order_by(VideoSegment.start_ms.asc())
                )
            ).all()
        )
        if existing:
            return existing
        return await VideoContextBuilder(db, settings=self.settings).build(media)

    async def _advance_stage(self, db: AsyncSession, job: AnalysisJob, stage: str) -> None:
        job.stage = stage
        job.sequence += 1
        await publish_job_event(db, job)
        await db.commit()

    async def _mark_failed(
        self,
        db: AsyncSession,
        job: AnalysisJob,
        exc: Exception,
        *,
        permanent: bool,
    ) -> None:
        job.error_type = type(exc).__name__
        job.error_message = redact_secrets(str(exc))

        if permanent or job.attempts >= job.max_attempts:
            job.status = "dead_lettered"
            job.stage = "DEAD_LETTERED"
        else:
            backoff_seconds = 10 * (2 ** max(0, job.attempts - 1))
            job.status = "queued"
            job.stage = "RETRYING"
            job.next_run_at = datetime.now(UTC) + timedelta(seconds=backoff_seconds)

        job.sequence += 1
        await publish_job_event(db, job)
        await db.commit()
