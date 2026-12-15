"""create upload_sessions table for resumable 5MB chunked uploads

Revision ID: 0005_upload_sessions
Revises: 0004_chunks_followup_feedback
Create Date: 2026-12-15
"""
from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0005_upload_sessions"
down_revision: str | None = "0004_chunks_followup_feedback"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "upload_sessions",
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
        sa.Column("total_chunks", sa.Integer(), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=True),
        sa.Column("fingerprint", sa.Text(), nullable=True),
        sa.Column(
            "uploaded_parts",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "media_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("media_files.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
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
        sa.CheckConstraint("total_chunks BETWEEN 1 AND 410", name="ck_upload_sessions_chunks"),
        sa.CheckConstraint(
            "size_bytes IS NULL OR (size_bytes > 0 AND size_bytes <= 2147483648)",
            name="ck_upload_sessions_size",
        ),
    )
    op.create_index("idx_upload_sessions_user", "upload_sessions", ["user_id"])
    op.create_index(
        "idx_upload_sessions_expires",
        "upload_sessions",
        ["expires_at"],
        postgresql_where=sa.text("media_id IS NULL"),
    )
    op.execute(
        """
        CREATE TRIGGER trg_upload_sessions_updated_at
          BEFORE UPDATE ON upload_sessions FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_upload_sessions_updated_at ON upload_sessions")
    op.drop_index("idx_upload_sessions_expires", table_name="upload_sessions")
    op.drop_index("idx_upload_sessions_user", table_name="upload_sessions")
    op.drop_table("upload_sessions")
