from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from frameproof_api.db import Base


class AnalysisJob(Base):
    __tablename__ = "analysis_jobs"
    __table_args__ = (
        CheckConstraint(
            "job_type IN ('ANALYSIS', 'REVISE', 'TRANSCRIBE', 'URL_IMPORT')",
            name="ck_analysis_jobs_type",
        ),
        CheckConstraint(
            "mode IN ('GENERAL', 'LEARNING', 'REVIEW', 'CREATION')",
            name="ck_analysis_jobs_mode",
        ),
        CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'completed_with_warnings', "
            "'failed', 'dead_lettered')",
            name="ck_analysis_jobs_status",
        ),
        Index(
            "ux_analysis_jobs_active",
            "media_id",
            "job_type",
            "goal_digest",
            unique=True,
            postgresql_where=text("status IN ('queued', 'running')"),
        ),
        Index(
            "idx_analysis_jobs_poll",
            "next_run_at",
            "created_at",
            postgresql_where=text("status = 'queued'"),
        ),
        Index(
            "idx_analysis_jobs_lookup",
            "media_id",
            "goal_digest",
            text("created_at DESC"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        server_default=text("gen_random_uuid()"),
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    media_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("media_files.id", ondelete="CASCADE"),
        nullable=False,
    )
    job_type: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'ANALYSIS'")
    )
    mode: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'GENERAL'")
    )
    goal: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("''"))
    goal_digest: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'queued'")
    )
    stage: Mapped[str] = mapped_column(
        Text, nullable=False, server_default=text("'QUEUED'")
    )
    sequence: Mapped[int] = mapped_column(
        BigInteger, nullable=False, server_default=text("1")
    )
    # Every state transition increments sequence. Reject writes from a superseded worker.
    __mapper_args__ = {"version_id_col": sequence, "version_id_generator": False}

    plan_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    draft_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    critique_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    result_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    previous_result_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    evaluation_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    trace_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)

    attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("3"))
    next_run_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    deadline_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("now() + interval '75 minutes'"),
    )
    error_type: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
