# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""Store the parameter covariance of each fit.

Coefficients whose unit contains a fitted exponent (Freundlich K,
Redlich-Peterson a) need the covariance with that exponent to express their
uncertainty in display units. Fits stored earlier keep NULL.
"""

from alembic import op
import sqlalchemy as sa

from server.repositories.schemas import types as schema_types


revision = "20261224_fit_covariance"
down_revision = "20261110_unified_baseline"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "fit_results",
        sa.Column("parameter_covariance", schema_types.JSONList(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("fit_results", "parameter_covariance")
