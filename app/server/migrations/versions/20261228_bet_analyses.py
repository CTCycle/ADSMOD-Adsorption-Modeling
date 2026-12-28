# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""Store BET surface area analyses."""

from alembic import op
import sqlalchemy as sa

from server.repositories.schemas import types as schema_types


revision = "20261228_bet_analyses"
down_revision = "20261224_fit_search_range"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "bet_analyses",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column(
            "dataset_id",
            sa.Integer(),
            sa.ForeignKey("datasets.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("dataset_name", sa.String(255), nullable=False),
        sa.Column(
            "isotherm_id",
            sa.Integer(),
            sa.ForeignKey("isotherms.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("isotherm_name", sa.String(255), nullable=False),
        sa.Column("adsorbent_name", sa.String(255), nullable=False),
        sa.Column("input_sha256", sa.String(64), nullable=False),
        sa.Column("method_version", sa.String(16), nullable=False),
        sa.Column("configuration", schema_types.JSONMapping(), nullable=False),
        sa.Column("verdict", sa.String(16), nullable=False),
        sa.Column("surface_area_m2_g", sa.Float(), nullable=True),
        sa.Column("monolayer_capacity_mol_kg", sa.Float(), nullable=True),
        sa.Column("c_constant", sa.Float(), nullable=True),
        sa.Column("r_squared", sa.Float(), nullable=True),
        sa.Column("result", schema_types.JSONMapping(), nullable=False),
        sa.Column(
            "created_at", schema_types.UTCDateTime(timezone=True), nullable=False
        ),
        sa.CheckConstraint(
            "verdict IN ('valid', 'caution', 'invalid')",
            name="ck_bet_analyses_verdict",
        ),
        sa.CheckConstraint(
            "verdict != 'invalid' OR surface_area_m2_g IS NULL",
            name="ck_bet_analyses_invalid_area",
        ),
    )
    op.create_index("ix_bet_analyses_created", "bet_analyses", ["created_at"])
    op.create_index("ix_bet_analyses_dataset", "bet_analyses", ["dataset_id"])
    op.create_index("ix_bet_analyses_isotherm", "bet_analyses", ["isotherm_id"])


def downgrade() -> None:
    op.drop_table("bet_analyses")
