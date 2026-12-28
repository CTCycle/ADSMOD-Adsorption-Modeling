# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from typing import Any, Literal

from server.domain.bet import (
    BetAdsorbatesResponse,
    BetAnalysisCreate,
    BetAnalysisDetail,
    BetAnalysisListResponse,
    BetConfiguration,
    BetEvaluation,
    BetEvaluationRequest,
    BetResult,
)
from server.repositories.bet import BetAnalysisQuery, BetRepository
from server.repositories.datasets import DatasetRepository
from server.repositories.schemas.models import BetAnalysis
from server.common.units import UnitRegistry
from server.services.bet_export import csv_document, xlsx_document
from server.services.modeling.bet import BET_ADSORBATES, analyze_bet
from server.services.modeling.fitting import FittingPipeline


###############################################################################
class BetService:
    # -------------------------------------------------------------------------
    def __init__(self, *, datasets: DatasetRepository, results: BetRepository) -> None:
        self.datasets = datasets
        self.results = results

    # -------------------------------------------------------------------------
    def adsorbates(self) -> BetAdsorbatesResponse:
        return BetAdsorbatesResponse(adsorbates=list(BET_ADSORBATES.values()))

    # -------------------------------------------------------------------------
    def evaluate(self, request: BetEvaluationRequest) -> BetEvaluation:
        series = self.datasets.fitting_series(request.dataset_id, request.isotherm_id)
        return BetEvaluation(
            dataset_name=series["dataset_name"],
            isotherm_name=series["isotherm_name"],
            adsorbent=series["adsorbent"],
            adsorbate=series["adsorbate"],
            result=analyze_bet(series, request.configuration),
        )

    # -------------------------------------------------------------------------
    def create(self, request: BetAnalysisCreate) -> BetAnalysisDetail:
        """Calculate from the stored data and save; nothing is taken from the client."""
        series = self.datasets.fitting_series(request.dataset_id, request.isotherm_id)
        result = analyze_bet(series, request.configuration)
        analysis_id = self.results.create(
            name=request.name,
            dataset_id=series["dataset_id"],
            dataset_name=series["dataset_name"],
            isotherm_id=series["isotherm_id"],
            isotherm_name=series["isotherm_name"],
            adsorbent_name=series["adsorbent"],
            input_sha256=FittingPipeline.input_hash(series),
            method_version=result.method_version,
            configuration=request.configuration.model_dump(mode="json"),
            verdict=result.verdict,
            result=result.model_dump(mode="json"),
            **self._reported_values(result, series),
        )
        return self.get(analysis_id)

    # -------------------------------------------------------------------------
    @staticmethod
    def _reported_values(
        result: BetResult, series: dict[str, Any]
    ) -> dict[str, float | None]:
        """Searchable headline numbers; an invalid analysis has none."""
        regression = result.regression
        if result.surface_area_m2_g is None or regression is None:
            return {}
        return {
            "surface_area_m2_g": result.surface_area_m2_g.value,
            "monolayer_capacity_mol_kg": UnitRegistry.convert_uptake(
                regression.monolayer_capacity.value,
                result.uptake_unit,
                series.get("adsorbate_molar_mass_g_mol"),
            ).canonical_value,
            "c_constant": regression.c_constant.value,
            "r_squared": regression.linear_metrics.r_squared,
        }

    # -------------------------------------------------------------------------
    @staticmethod
    def _summary_fields(record: BetAnalysis, stale: bool) -> dict[str, Any]:
        return {
            "id": record.id,
            "name": record.name,
            "dataset_id": record.dataset_id,
            "dataset_name": record.dataset_name,
            "isotherm_id": record.isotherm_id,
            "isotherm_name": record.isotherm_name,
            "adsorbent": record.adsorbent_name,
            "verdict": record.verdict,
            "surface_area_m2_g": record.surface_area_m2_g,
            "c_constant": record.c_constant,
            "created_at": record.created_at.isoformat(),
            "stale": stale,
        }

    # -------------------------------------------------------------------------
    def _stale_reasons(self, records: list[BetAnalysis]) -> dict[int, str]:
        """Explain which analyses no longer match their experiment, by analysis id."""
        by_dataset: dict[int, list[BetAnalysis]] = {}
        for record in records:
            by_dataset.setdefault(record.dataset_id, []).append(record)
        reasons: dict[int, str] = {}
        for dataset_id, group in by_dataset.items():
            identifiers = {item.isotherm_id for item in group if item.isotherm_id}
            current = self.datasets.fitting_fingerprint_inputs(
                dataset_id, sorted(identifiers)
            )
            for record in group:
                series = current.get(record.isotherm_id or 0)
                if series is None:
                    reasons[record.id] = (
                        f"Experiment '{record.isotherm_name}' is no longer available "
                        "or can no longer be analyzed."
                    )
                elif FittingPipeline.input_hash(series) != record.input_sha256:
                    reasons[record.id] = (
                        f"Experiment '{record.isotherm_name}' changed after this "
                        "analysis was saved; the result may no longer match the dataset."
                    )
        return reasons

    # -------------------------------------------------------------------------
    def list_analyses(self, query: BetAnalysisQuery) -> BetAnalysisListResponse:
        records, total = self.results.list_page(query)
        stale = self._stale_reasons(records)
        return BetAnalysisListResponse(
            items=[self._summary_fields(item, item.id in stale) for item in records],
            total=total,
            page=query.page,
            page_size=query.page_size,
        )

    # -------------------------------------------------------------------------
    def get(self, analysis_id: int) -> BetAnalysisDetail:
        record = self.results.get(analysis_id)
        reason = self._stale_reasons([record]).get(record.id)
        return BetAnalysisDetail(
            **self._summary_fields(record, reason is not None),
            stale_reason=reason,
            configuration=BetConfiguration.model_validate(record.configuration),
            result=BetResult.model_validate(record.result),
        )

    # -------------------------------------------------------------------------
    def export(self, analysis_id: int, file_format: Literal["csv", "xlsx"]) -> bytes:
        analysis = self.get(analysis_id)
        return (
            csv_document(analysis) if file_format == "csv" else xlsx_document(analysis)
        )

    # -------------------------------------------------------------------------
    def delete(self, analysis_id: int) -> None:
        self.results.delete(analysis_id)
