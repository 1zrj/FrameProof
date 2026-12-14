"""create media_files and video_segments tables

Revision ID: 0002_media_segments
Revises: 0001_auth
Create Date: 2026-12-14
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_media_segments"
down_revision: str | None = "0001_auth"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "media_files",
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
        sa.Column("filename", sa.Text(), nullable=False),
        sa.Column("storage_key", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.Text(), nullable=True),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False, server_default=sa.text("0")),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False, server_default=sa.text("'READY'")),
        sa.Column("source_url", sa.Text(), nullable=True),
        sa.Column("transcript_text", sa.Text(), nullable=True),
        sa.Column("cover_key", sa.Text(), nullable=True),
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
        sa.CheckConstraint("size_bytes >= 0", name="ck_media_files_size_nonneg"),
        sa.CheckConstraint(
            "duration_ms IS NULL OR duration_ms >= 0",
            name="ck_media_files_duration_nonneg",
        ),
        sa.CheckConstraint(
            "status IN ('UPLOADING', 'READY', 'PROCESSING', 'FAILED')",
            name="ck_media_files_status",
        ),
    )
    op.create_index(
        "idx_media_files_user_created",
        "media_files",
        ["user_id", sa.text("created_at DESC"), sa.text("id DESC")],
    )
    op.create_index(
        "idx_media_files_content_hash",
        "media_files",
        ["content_hash"],
        postgresql_where=sa.text("content_hash IS NOT NULL"),
    )
    op.execute(
        """
        CREATE TRIGGER trg_media_files_updated_at
          BEFORE UPDATE ON media_files FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )

    op.create_table(
        "video_segments",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "media_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("media_files.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("start_ms", sa.Integer(), nullable=False),
        sa.Column("end_ms", sa.Integer(), nullable=False),
        sa.Column("transcript", sa.Text(), nullable=False, server_default=sa.text("''")),
        sa.Column(
            "ocr_texts",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "evidence_frames",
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
        sa.CheckConstraint("start_ms >= 0", name="ck_video_segments_start_nonneg"),
        sa.CheckConstraint("end_ms > start_ms", name="ck_video_segments_end_gt_start"),
        sa.UniqueConstraint("media_id", "start_ms", name="uq_video_segments_media_start"),
    )
    op.create_index(
        "idx_video_segments_media_time",
        "video_segments",
        ["media_id", "start_ms"],
    )


def downgrade() -> None:
    op.drop_index("idx_video_segments_media_time", table_name="video_segments")
    op.drop_table("video_segments")
    op.execute("DROP TRIGGER IF EXISTS trg_media_files_updated_at ON media_files")
    op.drop_index("idx_media_files_content_hash", table_name="media_files")
    op.drop_index("idx_media_files_user_created", table_name="media_files")
    op.drop_table("media_files")
