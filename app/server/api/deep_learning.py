# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request, status

from server.domain.deep_learning import (
    DeepLearningAction,
    DeepLearningLogResponse,
    DeepLearningOperationAccepted,
    DeepLearningOperationRequest,
    DeepLearningPlanResponse,
    DeepLearningStatusResponse,
)
from server.services.deep_learning import (
    DeepLearningManager,
    DeepLearningOperationError,
)


###############################################################################
def require_deep_learning(request: Request) -> None:
    """Route dependency: work that needs the ML stack only starts when it is verified."""
    manager: DeepLearningManager = request.app.state.deep_learning
    available, reason = manager.availability()
    if not available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Deep learning is unavailable: {(reason or 'not installed').rstrip('.')}. "
            "Install or repair it in Settings > Deep Learning.",
        )


###############################################################################
def _manager(request: Request) -> DeepLearningManager:
    return request.app.state.deep_learning


###############################################################################
async def get_status(request: Request) -> DeepLearningStatusResponse:
    return await asyncio.to_thread(_manager(request).status)


###############################################################################
async def get_plan(
    request: Request, action: Annotated[DeepLearningAction, Query()]
) -> DeepLearningPlanResponse:
    return await asyncio.to_thread(_manager(request).plan, action)


###############################################################################
async def start_operation(
    request: Request, payload: DeepLearningOperationRequest
) -> DeepLearningOperationAccepted:
    try:
        operation_id = await asyncio.to_thread(_manager(request).begin, payload.action)
    except DeepLearningOperationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return DeepLearningOperationAccepted(
        operation_id=operation_id, action=payload.action
    )


###############################################################################
async def start_verification(request: Request) -> DeepLearningStatusResponse:
    manager = _manager(request)
    try:
        await asyncio.to_thread(manager.verify)
    except DeepLearningOperationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return await asyncio.to_thread(manager.status)


###############################################################################
async def cancel(request: Request) -> DeepLearningStatusResponse:
    manager = _manager(request)
    try:
        await asyncio.to_thread(manager.cancel)
    except DeepLearningOperationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return await asyncio.to_thread(manager.status)


###############################################################################
async def get_log(
    request: Request, lines: Annotated[int, Query(ge=1, le=2000)] = 200
) -> DeepLearningLogResponse:
    path, tail = await asyncio.to_thread(_manager(request).log_tail, lines)
    return DeepLearningLogResponse(path=path, lines=tail)


###############################################################################
def create_deep_learning_router() -> APIRouter:
    router = APIRouter(prefix="/deep-learning", tags=["deep-learning"])
    router.add_api_route(
        "/status",
        get_status,
        methods=["GET"],
        response_model=DeepLearningStatusResponse,
    )
    router.add_api_route(
        "/plan", get_plan, methods=["GET"], response_model=DeepLearningPlanResponse
    )
    router.add_api_route(
        "/operations",
        start_operation,
        methods=["POST"],
        response_model=DeepLearningOperationAccepted,
        status_code=status.HTTP_202_ACCEPTED,
    )
    router.add_api_route(
        "/verify",
        start_verification,
        methods=["POST"],
        response_model=DeepLearningStatusResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    router.add_api_route(
        "/cancel",
        cancel,
        methods=["POST"],
        response_model=DeepLearningStatusResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    router.add_api_route(
        "/log", get_log, methods=["GET"], response_model=DeepLearningLogResponse
    )
    return router


__all__ = ["create_deep_learning_router", "require_deep_learning"]
