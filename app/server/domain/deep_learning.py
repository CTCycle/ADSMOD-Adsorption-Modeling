# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DeepLearningStatusName = Literal[
    "not_installed", "installing", "verifying", "installed", "failed", "incompatible"
]
DeepLearningAction = Literal["install", "uninstall", "repair"]
DeepLearningOperationStatus = Literal[
    "running", "succeeded", "failed", "cancelled", "interrupted"
]


###############################################################################
class DeepLearningError(BaseModel):
    code: str
    summary: str
    hint: str


###############################################################################
class DeepLearningActionState(BaseModel):
    allowed: bool
    reason: str | None = None


###############################################################################
class DeepLearningActions(BaseModel):
    install: DeepLearningActionState
    repair: DeepLearningActionState
    uninstall: DeepLearningActionState
    verify: DeepLearningActionState
    cancel: DeepLearningActionState


###############################################################################
class DeepLearningOperation(BaseModel):
    id: str
    action: DeepLearningAction
    status: DeepLearningOperationStatus
    phase: str
    progress: float | None = None
    last_line: str | None = None
    started_at: str
    finished_at: str | None = None
    error: DeepLearningError | None = None
    warnings: list[str] = Field(default_factory=list)
    log_path: str


###############################################################################
class DeepLearningVerification(BaseModel):
    running: bool
    started_at: str | None = None
    completed_at: str | None = None
    current: bool = False
    ok: bool | None = None
    error: str | None = None
    cuda_available: bool | None = None
    cuda_error: str | None = None


###############################################################################
class DeepLearningEnvironment(BaseModel):
    python_version: str
    platform: str
    torch_version: str | None = None
    keras_version: str | None = None
    scikit_learn_version: str | None = None
    torch_cuda: str | None = None
    driver_cuda: str | None = None
    driver_version: str | None = None
    cuda_available: bool | None = None
    devices: list[str] = Field(default_factory=list)
    gpu_names: list[str] = Field(default_factory=list)


###############################################################################
class DeepLearningStatusResponse(BaseModel):
    status: DeepLearningStatusName
    available: bool
    reason: str | None = None
    restart_required: bool
    warnings: list[str] = Field(default_factory=list)
    actions: DeepLearningActions
    operation: DeepLearningOperation | None = None
    verification: DeepLearningVerification | None = None
    environment: DeepLearningEnvironment


###############################################################################
class DeepLearningCheck(BaseModel):
    name: str
    status: Literal["ok", "warning", "blocked"]
    detail: str


###############################################################################
class DeepLearningPlanResponse(BaseModel):
    action: DeepLearningAction
    allowed: bool
    checks: list[DeepLearningCheck]
    packages: list[str]
    download_bytes: int | None = None
    download_estimated: bool = False


###############################################################################
class DeepLearningOperationRequest(BaseModel):
    action: DeepLearningAction


###############################################################################
class DeepLearningOperationAccepted(BaseModel):
    operation_id: str
    action: DeepLearningAction


###############################################################################
class DeepLearningLogResponse(BaseModel):
    path: str | None = None
    lines: list[str]


__all__ = [
    "DeepLearningAction",
    "DeepLearningActionState",
    "DeepLearningActions",
    "DeepLearningCheck",
    "DeepLearningEnvironment",
    "DeepLearningError",
    "DeepLearningLogResponse",
    "DeepLearningOperation",
    "DeepLearningOperationAccepted",
    "DeepLearningOperationRequest",
    "DeepLearningOperationStatus",
    "DeepLearningPlanResponse",
    "DeepLearningStatusName",
    "DeepLearningStatusResponse",
    "DeepLearningVerification",
]
