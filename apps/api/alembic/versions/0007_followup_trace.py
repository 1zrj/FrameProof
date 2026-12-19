"""Keep tool diagnostics scoped to each follow-up turn."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0007_followup_trace"
down_revision = "0006_video_index"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("follow_up_messages", sa.Column("trace_json", JSONB(), nullable=True))


def downgrade() -> None:
    op.drop_column("follow_up_messages", "trace_json")
