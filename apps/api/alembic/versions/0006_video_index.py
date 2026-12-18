"""Cache content-addressed local and recursive video summaries."""

from alembic import op

revision = "0006_video_index"
down_revision = "0005_upload_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE video_index_nodes (
          media_id uuid NOT NULL REFERENCES media_files(id) ON DELETE CASCADE,
          cache_key text NOT NULL,
          level text NOT NULL CHECK (level IN ('L2', 'REDUCE', 'L3')),
          model text NOT NULL,
          prompt_version text NOT NULL,
          payload jsonb NOT NULL,
          created_at timestamptz NOT NULL DEFAULT now(),
          PRIMARY KEY (media_id, cache_key)
        );
    """)


def downgrade() -> None:
    op.drop_table("video_index_nodes")
