# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Response, status

from server.common.constants import (
    BET_ADSORBATES_ENDPOINT,
    BET_ANALYSES_ENDPOINT,
    BET_ANALYSIS_ENDPOINT,
    BET_ANALYSIS_EXPORT_ENDPOINT,
    BET_EVALUATE_ENDPOINT,
    BET_ROUTER_PREFIX,
)
from server.domain.bet import (
    BetAdsorbatesResponse,
    BetAnalysisCreate,
    BetAnalysisDetail,
    BetAnalysisListResponse,
    BetEvaluation,
    BetEvaluationRequest,
    BetVerdict,
)
from server.repositories.bet import BetAnalysisQuery, BetAnalysisSort
from server.services.bet import BetService
from server.services.container import CoreServiceContainer

EXPORT_MEDIA_TYPES = {
    "csv": "text/csv; charset=utf-8",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


###############################################################################
class BetEndpoint:
    # -------------------------------------------------------------------------
    def __init__(self, router: APIRouter, service: BetService) -> None:
        self.router = router
        self.service = service

    # -------------------------------------------------------------------------
    @staticmethod
    def _bad_request(exc: Exception) -> HTTPException:
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    # -------------------------------------------------------------------------
    @staticmethod
    def _not_found(exc: Exception) -> HTTPException:
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))

    # -------------------------------------------------------------------------
    def adsorbates(self) -> BetAdsorbatesResponse:
        return self.service.adsorbates()

    # -------------------------------------------------------------------------
    def evaluate(self, payload: BetEvaluationRequest) -> BetEvaluation:
        try:
            return self.service.evaluate(payload)
        except LookupError as exc:
            raise self._not_found(exc) from exc
        except ValueError as exc:
            raise self._bad_request(exc) from exc

    # -------------------------------------------------------------------------
    def create(self, payload: BetAnalysisCreate) -> BetAnalysisDetail:
        try:
            return self.service.create(payload)
        except LookupError as exc:
            raise self._not_found(exc) from exc
        except ValueError as exc:
            raise self._bad_request(exc) from exc

    # -------------------------------------------------------------------------
    def list_analyses(
        self,
        query: str = "",
        verdict: list[BetVerdict] = Query(default=[]),
        dataset_id: int | None = Query(default=None, ge=1),
        sort: BetAnalysisSort = "created_at",
        direction: Literal["asc", "desc"] = "desc",
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=20, ge=1, le=100),
    ) -> BetAnalysisListResponse:
        return self.service.list_analyses(
            BetAnalysisQuery(
                query=query,
                verdicts=tuple(verdict),
                dataset_id=dataset_id,
                sort=sort,
                descending=direction == "desc",
                page=page,
                page_size=page_size,
            )
        )

    # -------------------------------------------------------------------------
    def get(self, analysis_id: int) -> BetAnalysisDetail:
        try:
            return self.service.get(analysis_id)
        except LookupError as exc:
            raise self._not_found(exc) from exc

    # -------------------------------------------------------------------------
    def export(
        self,
        analysis_id: int,
        file_format: Literal["csv", "xlsx"] = Query(default="csv", alias="format"),
    ) -> Response:
        try:
            content = self.service.export(analysis_id, file_format)
        except LookupError as exc:
            raise self._not_found(exc) from exc
        return Response(
            content=content,
            media_type=EXPORT_MEDIA_TYPES[file_format],
            headers={
                "Content-Disposition": (
                    f'attachment; filename="bet-analysis-{analysis_id}.{file_format}"'
                )
            },
        )

    # -------------------------------------------------------------------------
    def delete(self, analysis_id: int) -> Response:
        try:
            self.service.delete(analysis_id)
        except LookupError as exc:
            raise self._not_found(exc) from exc
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    # -------------------------------------------------------------------------
    def add_routes(self) -> None:
        routes = (
            (BET_ADSORBATES_ENDPOINT, self.adsorbates, "GET", BetAdsorbatesResponse),
            (BET_EVALUATE_ENDPOINT, self.evaluate, "POST", BetEvaluation),
            (BET_ANALYSES_ENDPOINT, self.list_analyses, "GET", BetAnalysisListResponse),
            (BET_ANALYSIS_ENDPOINT, self.get, "GET", BetAnalysisDetail),
        )
        for path, endpoint, method, response_model in routes:
            self.router.add_api_route(
                path, endpoint, methods=[method], response_model=response_model
            )
        self.router.add_api_route(
            BET_ANALYSES_ENDPOINT,
            self.create,
            methods=["POST"],
            response_model=BetAnalysisDetail,
            status_code=status.HTTP_201_CREATED,
        )
        self.router.add_api_route(
            BET_ANALYSIS_EXPORT_ENDPOINT,
            self.export,
            methods=["GET"],
            response_class=Response,
        )
        self.router.add_api_route(
            BET_ANALYSIS_ENDPOINT,
            self.delete,
            methods=["DELETE"],
            status_code=status.HTTP_204_NO_CONTENT,
            response_class=Response,
        )


###############################################################################
def create_bet_router(container: CoreServiceContainer) -> APIRouter:
    router = APIRouter(prefix=BET_ROUTER_PREFIX, tags=["bet"])
    BetEndpoint(router=router, service=container.bet_service).add_routes()
    return router
