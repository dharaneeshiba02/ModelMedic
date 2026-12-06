"""Add benchmark_run_results table for Group G1/G2 end-to-end benchmark records.

Revision ID: 0002_benchmark_run_results
Revises: 0001_initial_schema
Create Date: 2026-12-06
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002_benchmark_run_results"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

PK_BIGINT = sa.BigInteger().with_variant(sa.Integer, "sqlite")


def upgrade() -> None:
    op.create_table(
        "benchmark_run_results",
        sa.Column("id", PK_BIGINT, primary_key=True, autoincrement=True),
        sa.Column("benchmark_id", sa.String(64), nullable=False),
        sa.Column("scenario_id", sa.String(160), nullable=False),
        sa.Column("family", sa.String(32), nullable=False),
        sa.Column("model", sa.String(32), nullable=False),
        sa.Column("dataset", sa.String(64), nullable=False),
        sa.Column("policy", sa.String(32), nullable=False),
        sa.Column("status", sa.String(48), nullable=False),
        sa.Column("accepted", sa.Boolean, nullable=False),
        sa.Column("verifier_gain", sa.Float, nullable=False),
        sa.Column("verifier_harm", sa.Float, nullable=False),
        sa.Column("final_gain", sa.Float, nullable=False),
        sa.Column("test_overall_gain", sa.Float, nullable=False),
        sa.Column("test_weak_group_gain", sa.Float, nullable=False),
        sa.Column("attempts_count", sa.Integer, nullable=False),
        sa.Column("time_sec", sa.Float, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("benchmark_id", "scenario_id", "policy", name="uq_bench_run_key"),
    )
    op.create_index("idx_bench_run_id", "benchmark_run_results", ["benchmark_id"])
    op.create_index("idx_bench_run_pol", "benchmark_run_results", ["policy", "family", "model"])


def downgrade() -> None:
    op.drop_index("idx_bench_run_pol", table_name="benchmark_run_results")
    op.drop_index("idx_bench_run_id", table_name="benchmark_run_results")
    op.drop_table("benchmark_run_results")
