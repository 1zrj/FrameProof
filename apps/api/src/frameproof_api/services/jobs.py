from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import load_only
from sqlalchemy.orm.exc import StaleDataError

from frameproof_api.config import Settings, get_settings
from frameproof_api.db import get_session_factory
from frameproof_api.errors import AppError
from frameproof_api.models.analysis import AnalysisJob
from frameproof_api.models.media import MediaFile, VideoSegment
from frameproof_api.schemas.analysis import (
    AgentPlan,
    AnalysisMode,
    AnalysisResultPayload,
)
from frameproof_api.services.agent import (
    AgentLoopRunner,
    EvidenceVerifier,
    LlmClient,
    OpenAICompatibleLlmClient,
    render_analysis_markdown,
)
from frameproof_api.services.agent.diagnostics import quality_diagnostics
from frameproof_api.services.events import publish_job_event
from frameproof_api.services.media import MediaService
from frameproof_api.services.media_tools import MediaToolsService
from frameproof_api.services.pipeline import VideoContextBuilder
from frameproof_api.services.pipeline.asr_cache import clear_asr_cache
from frameproof_api.services.retrieval import (
    EmbeddingClient,
    HybridRetrievalService,
    RetrievalModel,
)
from frameproof_api.services.uploads import ChunkUploadService
from frameproof_api.services.url_import import UrlImportService
from frameproof_api.services.video_index import IndexBuilder, index_trace, planning_context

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
    """Manages analysis job lifecycle: enqueue, plan revision, single-in-flight fence, lookup."""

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

        # Return latest completed job (from ANALYSIS or REVISE) if cached
        cached = await self.db.scalar(
            select(AnalysisJob)
            .where(
                AnalysisJob.media_id == media_id,
                AnalysisJob.user_id == user_id,
                AnalysisJob.job_type.in_(("ANALYSIS", "REVISE")),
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

    async def revise_plan(
        self,
        *,
        user_id: uuid.UUID,
        media_id: uuid.UUID,
        goal: str,
        mode: AnalysisMode,
        tasks: Sequence[str],
        comment: str = "",
    ) -> AnalysisJob:
        """Stage a user-edited Planner task list and enqueue a fresh REVISE job.

        Archives the latest successful `result_json` into `previous_result_json` so
        a failed revision never destroys the prior report.
        """
        await MediaService(self.db, settings=self.settings).get_owned_media(user_id, media_id)
        cleaned_tasks = [t.strip() for t in tasks if t.strip()][:5]
        if not cleaned_tasks:
            raise AppError(400, "INVALID_PLAN", "At least one non-empty plan task is required.")

        cleaned_goal = goal.strip()
        digest = compute_goal_digest(cleaned_goal, mode)

        # Ensure no active ANALYSIS or REVISE job is already running for this (media, goal, mode)
        active = await self.db.scalar(
            select(AnalysisJob).where(
                AnalysisJob.media_id == media_id,
                AnalysisJob.user_id == user_id,
                AnalysisJob.job_type.in_(("ANALYSIS", "REVISE")),
                AnalysisJob.goal_digest == digest,
                AnalysisJob.status.in_(("queued", "running")),
            )
        )
        if active is not None:
            raise AppError(
                409,
                "JOB_ALREADY_ACTIVE",
                "An analysis or revision job is already running for this goal.",
            )

        prev_completed = await self.db.scalar(
            select(AnalysisJob)
            .where(
                AnalysisJob.media_id == media_id,
                AnalysisJob.user_id == user_id,
                AnalysisJob.job_type.in_(("ANALYSIS", "REVISE")),
                AnalysisJob.goal_digest == digest,
                AnalysisJob.status.in_(("completed", "completed_with_warnings")),
            )
            .order_by(AnalysisJob.created_at.desc())
            .limit(1)
        )

        plan = AgentPlan(
            tasks=cleaned_tasks,
            rationale=comment.strip() or "用户手动调整执行计划",
        )
        job = AnalysisJob(
            user_id=user_id,
            media_id=media_id,
            job_type="REVISE",
            mode=mode,
            goal=cleaned_goal,
            goal_digest=digest,
            status="queued",
            stage="REVISION_PENDING",
            sequence=1,
            plan_json=plan.model_dump(mode="json"),
            previous_result_json=prev_completed.result_json if prev_completed else None,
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
                "A revision job is already in progress for this goal.",
            ) from exc

        await self.db.refresh(job)
        return job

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
                AnalysisJob.job_type.in_(("ANALYSIS", "REVISE")),
                AnalysisJob.goal_digest == digest,
            )
            .order_by(AnalysisJob.created_at.desc())
            .limit(1)
        )
        if job is None:
            raise AppError(404, "JOB_NOT_FOUND", "No analysis job found for this goal and mode.")
        return job

    async def active_analyses(self, user_id: uuid.UUID) -> Sequence[AnalysisJob]:
        # The workbench has one live stream per video, independent of library pagination.
        ranked = (
            select(
                AnalysisJob.id,
                func.row_number()
                .over(
                    partition_by=AnalysisJob.media_id,
                    order_by=(AnalysisJob.created_at.desc(), AnalysisJob.id.desc()),
                )
                .label("position"),
            )
            .where(
                AnalysisJob.user_id == user_id,
                AnalysisJob.job_type.in_(("ANALYSIS", "REVISE")),
                AnalysisJob.status.in_(("queued", "running")),
            )
            .subquery()
        )
        return (
            await self.db.scalars(
                select(AnalysisJob)
                .join(ranked, ranked.c.id == AnalysisJob.id)
                .where(ranked.c.position == 1)
            )
        ).all()

    async def recent_analyses(
        self,
        user_id: uuid.UUID,
        media_id: uuid.UUID,
    ) -> Sequence[AnalysisJob]:
        await MediaService(self.db).get_owned_media(user_id, media_id)
        return (
            await self.db.scalars(
                select(AnalysisJob)
                .options(
                    load_only(
                        AnalysisJob.id,
                        AnalysisJob.media_id,
                        AnalysisJob.job_type,
                        AnalysisJob.mode,
                        AnalysisJob.goal,
                        AnalysisJob.status,
                        AnalysisJob.created_at,
                    )
                )
                .where(
                    AnalysisJob.user_id == user_id,
                    AnalysisJob.media_id == media_id,
                    AnalysisJob.job_type.in_(("ANALYSIS", "REVISE")),
                )
                .order_by(AnalysisJob.created_at.desc(), AnalysisJob.id.desc())
                .limit(20)
            )
        ).all()

    async def get_owned_job(self, user_id: uuid.UUID, job_id: uuid.UUID) -> AnalysisJob:
        job = await self.db.scalar(
            select(AnalysisJob).where(AnalysisJob.id == job_id, AnalysisJob.user_id == user_id)
        )
        if job is None:
            raise AppError(404, "JOB_NOT_FOUND", "Analysis job not found.")
        return job


class AnalysisWorker:
    """Async PostgreSQL SKIP LOCKED runner for VideoContext -> Retrieval -> 2-Round AgentLoop."""

    def __init__(
        self,
        *,
        llm_client: LlmClient | None = None,
        embedder: EmbeddingClient | None = None,
        verifier: EvidenceVerifier | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm_client: LlmClient = llm_client or OpenAICompatibleLlmClient(self.settings)
        self.embedder = embedder
        self.verifier: EvidenceVerifier = verifier or EvidenceVerifier()
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._maintenance: list[asyncio.Task[None]] = []

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run_loop(), name="frameproof-analysis-worker")
            self._maintenance = [
                asyncio.create_task(
                    self._periodic(
                        self.reap_stalled_jobs, self.settings.worker_reaper_interval_seconds
                    )
                ),
                asyncio.create_task(
                    self._periodic(self.cleanup_uploads, self.settings.upload_gc_interval_seconds)
                ),
            ]

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            tasks = [self._task, *self._maintenance]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._maintenance.clear()
            self._task = None

    async def _periodic(self, action: Callable[[], Awaitable[int]], interval: float) -> None:
        while not self._stop_event.is_set():
            try:
                await action()
            except Exception:
                logger.exception("Worker maintenance failed: %s", action.__name__)
            await asyncio.sleep(interval)

    async def cleanup_uploads(self) -> int:
        async with get_session_factory()() as db:
            uploads = ChunkUploadService(db, settings=self.settings)
            expired = await uploads.cleanup_expired()
            orphans = await uploads.cleanup_orphans()
        cached = await asyncio.to_thread(
            clear_asr_cache,
            self.settings.resolved_storage_dir,
            ttl=self.settings.asr_cache_ttl_seconds,
        )
        return expired + orphans + cached

    async def reap_stalled_jobs(self) -> int:
        cutoff = func.now() - timedelta(seconds=self.settings.worker_lease_seconds)
        async with get_session_factory()() as db:
            jobs = (
                await db.scalars(
                    select(AnalysisJob)
                    .where(AnalysisJob.status == "running", AnalysisJob.updated_at < cutoff)
                    .order_by(AnalysisJob.updated_at)
                    .limit(100)
                    .with_for_update(skip_locked=True)
                )
            ).all()
            for job in jobs:
                exhausted = job.attempts >= job.max_attempts
                job.status = "dead_lettered" if exhausted else "queued"
                job.stage = "DEAD_LETTERED" if exhausted else "RETRYING"
                job.error_type = "WorkerLeaseExpired"
                job.error_message = "Worker heartbeat expired."
                job.next_run_at = func.now()
                job.sequence += 1
                if exhausted and job.job_type == "URL_IMPORT":
                    await db.execute(
                        update(MediaFile)
                        .where(MediaFile.id == job.media_id)
                        .values(status="FAILED")
                    )
                await publish_job_event(db, job)
            await db.commit()
            return len(jobs)

    async def _heartbeat(self, job: AnalysisJob) -> None:
        # Separate transaction so a slow model or FFmpeg call cannot hold up the lease.
        while True:
            await asyncio.sleep(self.settings.worker_lease_seconds / 3)
            try:
                async with get_session_factory()() as db:
                    await db.execute(
                        update(AnalysisJob)
                        .where(
                            AnalysisJob.id == job.id,
                            AnalysisJob.status == "running",
                            AnalysisJob.sequence == job.sequence,
                        )
                        .values(updated_at=func.now())
                    )
                    await db.commit()
            except Exception:
                logger.exception("Failed to renew worker lease")

    @staticmethod
    async def _stop_heartbeat(task: asyncio.Task[None]) -> None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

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
        stmt = (
            select(AnalysisJob)
            .where(
                AnalysisJob.status == "queued",
                AnalysisJob.next_run_at <= func.now(),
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
        job.error_type = job.error_message = None
        job.sequence += 1
        await publish_job_event(db, job)
        await db.commit()
        return job

    async def run_once(self) -> bool:
        async with get_session_factory()() as db:
            job = await self.claim_next_job(db)
            if job is None:
                return False
            job_id = job.id

        try:
            await self.execute_job(job_id, expected_sequence=job.sequence)
        except StaleDataError:
            logger.warning("Lost claim for job %s, discarding stale work", job_id)
        return True

    async def execute_job(
        self,
        job_id: uuid.UUID,
        *,
        expected_sequence: int | None = None,
    ) -> AnalysisJob:
        stage_durations: dict[str, int] = {}

        async with get_session_factory()() as db, AsyncExitStack() as stack:
            job = await db.scalar(select(AnalysisJob).where(AnalysisJob.id == job_id))
            if job is None:
                raise LookupError(f"Job {job_id} not found")
            if expected_sequence is not None and (
                job.sequence != expected_sequence or job.status != "running"
            ):
                raise StaleDataError("Job was reclaimed before execution")
            stack.push_async_callback(
                self._stop_heartbeat, asyncio.create_task(self._heartbeat(job))
            )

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
                if job.job_type == "URL_IMPORT":
                    await self._advance_stage(db, job, "URL_DOWNLOADING")
                    imported = await UrlImportService(db, settings=self.settings).execute_import(
                        job, media
                    )
                    job.result_json = {
                        "media_id": str(imported.id),
                        "filename": imported.filename,
                    }
                    job.status = "completed"
                    job.stage = "ANALYSIS_COMPLETED"
                    job.error_type = None
                    job.error_message = None
                    job.sequence += 1
                    await publish_job_event(db, job)
                    await db.commit()
                    await db.refresh(job)
                    return job

                if job.job_type == "TRANSCRIBE":
                    await self._advance_stage(db, job, "TRANSCRIBING")
                    transcript = await MediaToolsService(
                        db, settings=self.settings
                    ).execute_transcription(media)
                    job.result_json = {
                        "markdown": transcript,
                        "transcript": transcript,
                        "char_count": len(transcript),
                    }
                    job.status = "completed"
                    job.stage = "ANALYSIS_COMPLETED"
                    job.error_type = None
                    job.error_message = None
                    job.sequence += 1
                    await publish_job_event(db, job)
                    await db.commit()
                    await db.refresh(job)
                    return job

                # Stage 1: VideoContext (load existing segments or build via dual-branch pipeline)
                await self._advance_stage(db, job, "VIDEO_CONTEXT")
                t0 = time.perf_counter()
                all_segments = await self._ensure_segments(db, media)
                stage_durations["VIDEO_CONTEXT"] = int((time.perf_counter() - t0) * 1000)
                await self._advance_stage(db, job, "CONTEXT_COMPLETED")

                # Build navigation separately from the L1 evidence supplied to the executor.
                await self._advance_stage(db, job, "VIDEO_INDEX")
                t_index = time.perf_counter()
                builder = IndexBuilder(
                    db,
                    media.id,
                    self.settings,
                    self.llm_client if hasattr(self.llm_client, "summarize_index") else None,
                )
                index = await builder.build(all_segments, job.goal)
                stage_durations["VIDEO_INDEX"] = int((time.perf_counter() - t_index) * 1000)

                await self._advance_stage(db, job, "RETRIEVAL")
                t_ret = time.perf_counter()
                retrieval = HybridRetrievalService(
                    db,
                    embedder=self.embedder,
                    model=self.llm_client if isinstance(self.llm_client, RetrievalModel) else None,
                    settings=self.settings,
                )
                selected_segments = await retrieval.select_segments_for_goal(
                    media.id,
                    all_segments,
                    job.goal,
                    index=index,
                )
                stage_durations["RETRIEVAL"] = int((time.perf_counter() - t_ret) * 1000)

                # Stage 3: Bounded 2-round Planner -> Executor -> Critic AgentLoop
                existing_plan = AgentPlan.model_validate(job.plan_json) if job.plan_json else None
                existing_draft = (
                    AnalysisResultPayload.model_validate(job.draft_json) if job.draft_json else None
                )

                async def on_stage(stage: str, extra: dict[str, object] | None) -> None:
                    if extra:
                        if "plan" in extra and isinstance(extra["plan"], dict):
                            job.plan_json = extra["plan"]
                        if "draft" in extra and isinstance(extra["draft"], dict):
                            job.draft_json = extra["draft"]
                        if "critique" in extra and isinstance(extra["critique"], dict):
                            job.critique_json = extra["critique"]
                    await self._advance_stage(db, job, stage)

                async def on_refine(
                    prior: Sequence[VideoSegment],
                    req_ts: Sequence[int],
                    missing: Sequence[str],
                ) -> list[VideoSegment]:
                    return await retrieval.refine_for_critique(
                        media.id,
                        all_segments,
                        prior,
                        goal=job.goal,
                        required_timestamps=req_ts,
                        missing_requirements=missing,
                    )

                runner = AgentLoopRunner(
                    self.llm_client,
                    verifier=self.verifier,
                    settings=self.settings,
                )
                outcome = await runner.run(
                    goal=job.goal,
                    mode=job.mode,  # type: ignore[arg-type]
                    initial_segments=selected_segments,
                    all_segments=all_segments,
                    navigation=planning_context(index),
                    existing_plan=existing_plan,
                    existing_draft=existing_draft,
                    on_stage=on_stage,
                    on_refine=on_refine,
                )

                markdown = render_analysis_markdown(outcome.result, outcome.verification)
                job.plan_json = outcome.plan.model_dump(mode="json")
                job.critique_json = outcome.critique.model_dump(mode="json")
                job.evaluation_json = outcome.verification.model_dump(mode="json")
                job.result_json = {
                    "structured": outcome.result.model_dump(mode="json"),
                    "markdown": markdown,
                }
                stage_durations.update(outcome.stage_duration_ms)
                job.trace_json = {
                    "model": outcome.model,
                    "quality": quality_diagnostics(
                        outcome.plan,
                        outcome.result,
                        outcome.verification,
                        outcome.critique,
                        all_segments,
                        media.duration_ms,
                    ),
                    "round_details": outcome.round_details,
                    "planner_source": outcome.planner_source,
                    "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                    "rounds": outcome.rounds_executed,
                    "estimated_tokens": (
                        outcome.estimated_tokens
                        + builder.tokens
                        + retrieval.trace["estimated_tokens"]
                    ),
                    "retrieval": retrieval.trace,
                    "video_index": index_trace(index, builder),
                    "json_retries": outcome.json_retries,
                    "stage_duration_ms": stage_durations,
                }

                if outcome.critique.passed and outcome.verification.passed:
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

            except StaleDataError:
                raise
            except Exception as exc:
                if job.job_type == "URL_IMPORT":
                    media.status = "FAILED"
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
