"""create analysis_jobs table with SKIP LOCKED queue and active fence

Revision ID: 0003_analysis_jobs
Revises: 0002_media_segments
Create Date: 2026-12-14
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_analysis_jobs"
down_revision: str | None = "0002_media_segments"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "analysis_jobs",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "media_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("media_files.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("job_type", sa.Text(), nullable=False, server_default=sa.text("'ANALYSIS'")),
        sa.Column("mode", sa.Text(), nullable=False, server_default=sa.text("'GENERAL'")),
        sa.Column("goal", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column("goal_digest", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default=sa.text("'queued'")),
        sa.Column("stage", sa.Text(), nullable=False, server_default=sa.text("'QUEUED'")),
        sa.Column("sequence", sa.BigInteger(), nullable=False, server_default=sa.text("1")),
        sa.Column("plan_json", postgresql.JSONB(), nullable=True),
        sa.Column("draft_json", postgresql.JSONB(), nullable=True),
        sa.Column("critique_json", postgresql.JSONB(), nullable=True),
        sa.Column("result_json", postgresql.JSONB(), nullable=True),
        sa.Column("previous_result_json", postgresql.JSONB(), nullable=True),
        sa.Column("evaluation_json", postgresql.JSONB(), nullable=True),
        sa.Column("trace_json", postgresql.JSONB(), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default=sa.text("3")),
        sa.Column(
            "next_run_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "deadline_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now() + interval '75 minutes'"),
        ),
        sa.Column("error_type", sa.Text(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint(
            "job_type IN ('ANALYSIS', 'REVISE', 'TRANSCRIBE', 'URL_IMPORT')",
            name="ck_analysis_jobs_type",
        ),
        sa.CheckConstraint(
            "mode IN ('GENERAL', 'LEARNING', 'REVIEW', 'CREATION')",
            name="ck_analysis_jobs_mode",
        ),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'completed_with_warnings', "
            "'failed', 'dead_lettered')",
            name="ck_analysis_jobs_status",
        ),
    )

    op.create_index(
        "ux_analysis_jobs_active",
        "analysis_jobs",
        ["media_id", "job_type", "goal_digest"],
        unique=True,
        postgresql_where=sa.text("status IN ('queued', 'running')"),
    )
    op.create_index(
        "idx_analysis_jobs_poll",
        "analysis_jobs",
        ["next_run_at", "created_at"],
        postgresql_where=sa.text("status = 'queued'"),
    )
    op.create_index(
        "idx_analysis_jobs_lookup",
        "analysis_jobs",
        ["media_id", "goal_digest", sa.text("created_at DESC")],
    )
    op.execute(
        """
        CREATE TRIGGER trg_analysis_jobs_updated_at
          BEFORE UPDATE ON analysis_jobs FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_analysis_jobs_updated_at ON analysis_jobs")
    op.drop_index("idx_analysis_jobs_lookup", table_name="analysis_jobs")
    op.drop_index("idx_analysis_jobs_poll", table_name="analysis_jobs")
    op.drop_index("ux_analysis_jobs_active", table_name="analysis_jobs")
    op.drop_table("analysis_jobs")
