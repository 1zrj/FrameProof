from __future__ import annotations

import time
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from frameproof_api.config import Settings, get_settings
from frameproof_api.errors import AppError
from frameproof_api.models.analysis import AnalysisJob
from frameproof_api.models.media import VideoSegment
from frameproof_api.models.rag import AgentFeedback, FollowUpMessage
from frameproof_api.schemas.analysis import AnalysisMode
from frameproof_api.services.agent import LlmClient, OpenAICompatibleLlmClient
from frameproof_api.services.agent.followup_tools import FollowUpTools
from frameproof_api.services.jobs import compute_goal_digest
from frameproof_api.services.media import MediaService
from frameproof_api.services.retrieval import (
    EmbeddingClient,
    HybridRetrievalService,
    RetrievalModel,
)


class FollowUpService:
    """Bind the tools and last ten turns to one owned video and analysis goal."""

    def __init__(
        self,
        db: AsyncSession,
        *,
        llm_client: LlmClient | None = None,
        embedder: EmbeddingClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self.llm_client: LlmClient = llm_client or OpenAICompatibleLlmClient(self.settings)
        self.embedder = embedder

    async def ask(
        self,
        *,
        user_id: uuid.UUID,
        media_id: uuid.UUID,
        question: str,
        goal: str,
        mode: AnalysisMode,
    ) -> FollowUpMessage:
        await MediaService(self.db, settings=self.settings).get_owned_media(user_id, media_id)

        has_segment = await self.db.scalar(
            select(VideoSegment.id).where(VideoSegment.media_id == media_id).limit(1)
        )
        if has_segment is None:
            raise AppError(
                409,
                "CONTEXT_NOT_READY",
                "Video context has not been extracted yet. Run an analysis first.",
            )

        digest = compute_goal_digest(goal.strip(), mode)

        # Load latest completed report (optional, enhances context)
        latest_job = await self.db.scalar(
            select(AnalysisJob)
            .where(
                AnalysisJob.media_id == media_id,
                AnalysisJob.user_id == user_id,
                AnalysisJob.goal_digest == digest,
                AnalysisJob.status.in_(("completed", "completed_with_warnings")),
            )
            .order_by(AnalysisJob.created_at.desc())
            .limit(1)
        )
        report_md = ""
        if latest_job and isinstance(latest_job.result_json, dict):
            report_md = str(latest_job.result_json.get("markdown") or "")

        # Load up to 10 prior Q&A turns in chronological order
        recent_rows = list(
            (
                await self.db.scalars(
                    select(FollowUpMessage)
                    .where(
                        FollowUpMessage.media_id == media_id,
                        FollowUpMessage.user_id == user_id,
                        FollowUpMessage.goal_digest == digest,
                    )
                    .order_by(FollowUpMessage.created_at.desc())
                    .limit(10)
                )
            ).all()
        )
        recent_rows.reverse()
        history = [(row.question, row.answer) for row in recent_rows]

        retrieval = HybridRetrievalService(
            self.db,
            embedder=self.embedder,
            model=self.llm_client if isinstance(self.llm_client, RetrievalModel) else None,
            settings=self.settings,
        )

        trace = (latest_job.trace_json or {}) if latest_job else {}
        tools = FollowUpTools(
            self.db,
            media_id,
            retrieval,
            chapters=trace.get("video_index", {}).get("chapters", []),
        )

        started = time.perf_counter()
        answer, citations = await self.llm_client.follow_up_with_tools(
            goal=goal.strip(),
            mode=mode,
            report_markdown=report_md,
            history=history,
            question=question.strip(),
            search_fn=tools,
        )

        row = FollowUpMessage(
            user_id=user_id,
            media_id=media_id,
            goal_digest=digest,
            question=question.strip(),
            answer=answer,
            citations_json=citations,
            trace_json={
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
                "calls": tools.calls,
                "vision_calls": tools.vision_calls,
                "query_count": retrieval.trace["query_count"],
                "retrieval": retrieval.trace,
            },
        )
        self.db.add(row)
        await self.db.commit()
        await self.db.refresh(row)
        return row

    async def list_history(
        self,
        *,
        user_id: uuid.UUID,
        media_id: uuid.UUID,
        goal: str,
        mode: AnalysisMode,
    ) -> list[FollowUpMessage]:
        await MediaService(self.db, settings=self.settings).get_owned_media(user_id, media_id)
        digest = compute_goal_digest(goal.strip(), mode)
        stmt = (
            select(FollowUpMessage)
            .where(
                FollowUpMessage.media_id == media_id,
                FollowUpMessage.user_id == user_id,
                FollowUpMessage.goal_digest == digest,
            )
            .order_by(FollowUpMessage.created_at.desc())
            .limit(50)
        )
        return list(reversed((await self.db.scalars(stmt)).all()))


class FeedbackService:
    def __init__(self, db: AsyncSession, settings: Settings | None = None) -> None:
        self.db = db
        self.settings = settings or get_settings()

    async def submit(
        self,
        *,
        user_id: uuid.UUID,
        media_id: uuid.UUID,
        goal: str,
        mode: AnalysisMode,
        rating: int,
        comment: str = "",
    ) -> AgentFeedback:
        await MediaService(self.db, settings=self.settings).get_owned_media(user_id, media_id)
        row = AgentFeedback(
            user_id=user_id,
            media_id=media_id,
            goal_digest=compute_goal_digest(goal.strip(), mode),
            rating=rating,
            comment=comment.strip(),
        )
        self.db.add(row)
        await self.db.commit()
        await self.db.refresh(row)
        return row

    async def list_for_media(
        self,
        *,
        user_id: uuid.UUID,
        media_id: uuid.UUID,
    ) -> list[AgentFeedback]:
        await MediaService(self.db, settings=self.settings).get_owned_media(user_id, media_id)
        stmt = (
            select(AgentFeedback)
            .where(
                AgentFeedback.media_id == media_id,
                AgentFeedback.user_id == user_id,
            )
            .order_by(AgentFeedback.created_at.desc())
            .limit(50)
        )
        return list((await self.db.scalars(stmt)).all())
