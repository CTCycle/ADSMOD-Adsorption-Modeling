# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from sqlalchemy import func, or_, select
from sqlalchemy.orm import defer

from server.repositories.database.manager import DatabaseManager
from server.repositories.schemas.models import BetAnalysis

BetAnalysisSort = Literal["created_at", "name", "surface_area_m2_g"]


###############################################################################
@dataclass(frozen=True)
class BetAnalysisQuery:
    query: str = ""
    verdicts: tuple[str, ...] = ()
    dataset_id: int | None = None
    sort: BetAnalysisSort = "created_at"
    descending: bool = True
    page: int = 1
    page_size: int = 20


###############################################################################
class BetRepository:
    # -------------------------------------------------------------------------
    def __init__(self, database: DatabaseManager) -> None:
        self.database = database

    # -------------------------------------------------------------------------
    def create(self, **values: Any) -> int:
        with self.database.transaction() as session:
            record = BetAnalysis(**values)
            session.add(record)
            session.flush()
            return record.id

    # -------------------------------------------------------------------------
    def get(self, analysis_id: int) -> BetAnalysis:
        with self.database.session_factory() as session:
            record = session.get(BetAnalysis, analysis_id)
            if record is None:
                raise LookupError(f"BET analysis {analysis_id} does not exist.")
            return record

    # -------------------------------------------------------------------------
    def list_page(self, query: BetAnalysisQuery) -> tuple[list[BetAnalysis], int]:
        """Return one page of analyses without their stored results."""
        conditions = []
        if query.query.strip():
            pattern = f"%{query.query.strip().casefold()}%"
            conditions.append(
                or_(
                    func.lower(BetAnalysis.name).like(pattern),
                    func.lower(BetAnalysis.isotherm_name).like(pattern),
                    func.lower(BetAnalysis.adsorbent_name).like(pattern),
                )
            )
        if query.verdicts:
            conditions.append(BetAnalysis.verdict.in_(query.verdicts))
        if query.dataset_id is not None:
            conditions.append(BetAnalysis.dataset_id == query.dataset_id)
        column = {
            "created_at": BetAnalysis.created_at,
            "name": func.lower(BetAnalysis.name),
            "surface_area_m2_g": BetAnalysis.surface_area_m2_g,
        }[query.sort]
        order = column.desc() if query.descending else column.asc()
        tiebreak = BetAnalysis.id.desc() if query.descending else BetAnalysis.id.asc()
        with self.database.session_factory() as session:
            total = session.scalar(
                select(func.count(BetAnalysis.id)).where(*conditions)
            )
            records = session.scalars(
                select(BetAnalysis)
                .where(*conditions)
                .options(defer(BetAnalysis.result, raiseload=True))
                .order_by(order.nulls_last(), tiebreak)
                .offset((query.page - 1) * query.page_size)
                .limit(query.page_size)
            ).all()
            return list(records), int(total or 0)

    # -------------------------------------------------------------------------
    def delete(self, analysis_id: int) -> None:
        with self.database.transaction() as session:
            record = session.get(BetAnalysis, analysis_id)
            if record is None:
                raise LookupError(f"BET analysis {analysis_id} does not exist.")
            session.delete(record)
