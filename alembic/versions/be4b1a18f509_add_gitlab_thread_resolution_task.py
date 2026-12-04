"""Add GitLab thread resolution task and request metric.

Revision ID: be4b1a18f509
Revises: c91b7e46a0d2
Create Date: 2026-12-03 14:37:32.784986

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


# revision identifiers, used by Alembic.
revision: str = 'be4b1a18f509'
down_revision: Union[str, None] = 'c91b7e46a0d2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Extend task and metrics enums for GitLab thread resolution."""
    op.execute("ALTER TYPE tasktype ADD VALUE IF NOT EXISTS 'resolve_gitlab_threads'")
    op.execute("ALTER TYPE endpointtype ADD VALUE IF NOT EXISTS 'resolve_gitlab_threads'")


def downgrade() -> None:
    """Remove the labels once no resolver tasks or metrics use them."""
    bind = op.get_bind()
    in_use = bind.scalar(sa.text(
        "SELECT EXISTS (SELECT 1 FROM task_analysis "
        "WHERE task_type::text = 'resolve_gitlab_threads') "
        "OR EXISTS (SELECT 1 FROM analyze_request_metrics "
        "WHERE endpoint::text = 'resolve_gitlab_threads')"
    ))
    if in_use is None or in_use:
        raise RuntimeError("Remove GitLab thread resolution tasks and metrics before downgrade")

    op.execute("ALTER TYPE tasktype RENAME TO tasktype_with_gitlab_resolution")
    op.execute("CREATE TYPE tasktype AS ENUM ('generic', 'koji', 'gitlab', 'tft_suite')")
    op.execute(
        "ALTER TABLE task_analysis ALTER COLUMN task_type TYPE tasktype "
        "USING task_type::text::tasktype"
    )
    op.execute("DROP TYPE tasktype_with_gitlab_resolution")
    op.execute("ALTER TYPE endpointtype RENAME TO endpointtype_with_gitlab_resolution")
    op.execute(
        "CREATE TYPE endpointtype AS ENUM "
        "('analyze', 'analyze_staged', 'analyze_stream', "
        "'analyze_gitlab_job', 'analyze_koji_task', 'analyze_tft')"
    )
    op.execute(
        "ALTER TABLE analyze_request_metrics ALTER COLUMN endpoint "
        "TYPE endpointtype USING endpoint::text::endpointtype"
    )
    op.execute("DROP TYPE endpointtype_with_gitlab_resolution")
