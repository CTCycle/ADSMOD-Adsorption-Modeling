# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""Store the interval searched for each fitted parameter.

The solver narrows the configured bounds around the data of each experiment.
Fits stored earlier keep NULL.
"""

from alembic import op
import sqlalchemy as sa


revision = "20261224_fit_search_range"
down_revision = "20261224_fit_covariance"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "fit_parameters", sa.Column("lower_bound_canonical", sa.Float(), nullable=True)
    )
    op.add_column(
        "fit_parameters", sa.Column("upper_bound_canonical", sa.Float(), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("fit_parameters", "upper_bound_canonical")
    op.drop_column("fit_parameters", "lower_bound_canonical")
