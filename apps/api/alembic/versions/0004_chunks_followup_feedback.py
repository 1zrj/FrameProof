"""create video_chunks (pgvector HNSW), follow_up_messages, and agent_feedback

Revision ID: 0004_chunks_followup_feedback
Revises: 0003_analysis_jobs
Create Date: 2026-12-15
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004_chunks_followup_feedback"
down_revision: str | None = "0003_analysis_jobs"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE video_chunks (
          id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
          media_id uuid NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
          start_ms integer NOT NULL CHECK (start_ms >= 0),
          end_ms integer NOT NULL CHECK (end_ms > start_ms),
          summary text NOT NULL DEFAULT '',
          keywords jsonb NOT NULL DEFAULT '[]'::jsonb,
          embedding_model text NOT NULL DEFAULT '',
          embedding vector(1024),
          created_at timestamptz NOT NULL DEFAULT now(),
          CONSTRAINT uq_video_chunks_media_start_model
            UNIQUE (media_id, start_ms, embedding_model)
        );
        """
    )
    op.create_index("idx_video_chunks_media_time", "video_chunks", ["media_id", "start_ms"])
    op.execute(
        """
        CREATE INDEX idx_video_chunks_embedding_hnsw
          ON video_chunks USING hnsw (embedding vector_cosine_ops)
          WHERE embedding IS NOT NULL;
        """
    )

    op.create_table(
        "follow_up_messages",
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
        sa.Column("goal_digest", sa.Text(), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column(
            "citations_json",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index(
        "idx_follow_up_lookup",
        "follow_up_messages",
        ["media_id", "goal_digest", sa.text("created_at DESC")],
    )

    op.create_table(
        "agent_feedback",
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
        sa.Column("goal_digest", sa.Text(), nullable=False),
        sa.Column("rating", sa.SmallInteger(), nullable=False),
        sa.Column("comment", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint("rating IN (-1, 1)", name="ck_agent_feedback_rating"),
    )
    op.create_index(
        "idx_agent_feedback_media",
        "agent_feedback",
        ["media_id", sa.text("created_at DESC")],
    )


def downgrade() -> None:
    op.drop_index("idx_agent_feedback_media", table_name="agent_feedback")
    op.drop_table("agent_feedback")
    op.drop_index("idx_follow_up_lookup", table_name="follow_up_messages")
    op.drop_table("follow_up_messages")
    op.execute("DROP INDEX IF EXISTS idx_video_chunks_embedding_hnsw")
    op.drop_index("idx_video_chunks_media_time", table_name="video_chunks")
    op.drop_table("video_chunks")
