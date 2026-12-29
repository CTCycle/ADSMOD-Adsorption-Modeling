# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from time import monotonic
from typing import Any, get_args

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from server.common.units import UnitRegistry
from server.common.utils.logger import close_file_logging, configure_logging, logger
from server.common.version import __version__
from server.configurations.settings import AdsmodConfig, UserSettings
from server.configurations.store import ApplicationSettingsStore
from server.domain.capabilities import CapabilitiesResponse, FeatureCapabilities
from server.domain.configuration import (
    DisplayUnitCapabilities,
    FittingConfigurationResponse,
    NumericBounds,
)
from server.domain.fitting import FittingSessionRequest
from server.domain.system import SystemStatusResponse
from server.api.entrypoint import health_router, register_root_routes
from server.api.frontend import register_frontend_routes
from server.api.database import create_database_router
from server.api.routes import register_core_routes, register_ml_routes
from server.common.constants import FASTAPI_DESCRIPTION, FASTAPI_TITLE
from server.common.path import resolve_storage_root
from server.repositories.database.initializer import prepare_database_for_startup
from server.repositories.database.migrator import DatabaseMigrationError
from server.services.container import CoreServiceContainer
from server.services.jobs import ServiceShuttingDown
from server.services.system_status import SystemStatusSampler
from server.services.training_data import TrainingDataService
from server.api.settings import create_settings_router
from server.api.deep_learning import create_deep_learning_router
from server.services.deep_learning import DeepLearningManager
from server.services.ml_bootstrap import configure_environment
from server.services.ml_lazy import LazyMlContainer


###############################################################################
class DatabaseRequestGate:
    """Drain ordinary HTTP work before a live database connection swap."""

    # -------------------------------------------------------------------------
    def __init__(self) -> None:
        self._condition = asyncio.Condition()
        self._accepting = True
        self._active = 0

    # -------------------------------------------------------------------------
    async def enter(self) -> bool:
        async with self._condition:
            if not self._accepting:
                return False
            self._active += 1
            return True

    # -------------------------------------------------------------------------
    async def leave(self) -> None:
        async with self._condition:
            self._active -= 1
            self._condition.notify_all()

    # -------------------------------------------------------------------------
    async def close(self, timeout: float) -> bool:
        async with self._condition:
            self._accepting = False
            try:
                await asyncio.wait_for(
                    self._condition.wait_for(lambda: self._active == 0), timeout=timeout
                )
                return True
            except TimeoutError:
                self._accepting = True
                self._condition.notify_all()
                return False

    # -------------------------------------------------------------------------
    async def open(self) -> None:
        async with self._condition:
            self._accepting = True
            self._condition.notify_all()


DATABASE_INDEPENDENT_PREFIXES = (
    "/api/v1/database",
    "/api/v1/deep-learning",
    "/api/v1/settings",
    "/api/v1/system",
)


###############################################################################
@dataclass
class ApplicationRuntime:
    config: AdsmodConfig
    container: CoreServiceContainer
    training_data: TrainingDataService
    settings_store: ApplicationSettingsStore
    startup_settings: UserSettings
    deep_learning: DeepLearningManager
    database_ready: bool = False
    database_error: str = "The configured database is unavailable."
    ml_container: LazyMlContainer | None = None


###############################################################################
def capabilities(request: Request) -> CapabilitiesResponse:
    runtime: ApplicationRuntime = request.app.state.runtime
    available, _ = runtime.deep_learning.availability()
    return CapabilitiesResponse(
        version=__version__,
        features=FeatureCapabilities(
            datasets=True,
            nist=True,
            fitting=True,
            machine_learning=available,
            training=available,
            checkpoints=available,
        ),
    )


###############################################################################
def configuration(request: Request) -> FittingConfigurationResponse:
    config: AdsmodConfig = request.app.state.runtime.config
    fitting = config.application.fitting
    return FittingConfigurationResponse(
        supported_optimizers=tuple(
            get_args(FittingSessionRequest.model_fields["optimizer"].annotation)
        ),
        default_optimizer="trf",
        default_max_evaluations=fitting.default_max_iterations,
        max_evaluations_bounds=NumericBounds(
            minimum=10, maximum=fitting.max_iterations_upper_bound
        ),
        weighting_options=tuple(
            get_args(FittingSessionRequest.model_fields["weighting"].annotation)
        ),
        default_weighting="unweighted",
        display_units=DisplayUnitCapabilities(
            pressure=tuple(UnitRegistry.PRESSURE_TO_PA),
            uptake=UnitRegistry.display_uptake_units(),
            default_pressure="bar",
            default_uptake="mmol/g",
        ),
    )


###############################################################################
async def system_status(request: Request) -> SystemStatusResponse:
    runtime: ApplicationRuntime = request.app.state.runtime
    config = runtime.config
    return await asyncio.to_thread(
        request.app.state.system_sampler.sample,
        config.application.database,
        runtime.container.database,
        resolve_storage_root(config),
    )


###############################################################################
def _build_system_router() -> APIRouter:
    router = APIRouter()
    router.add_api_route(
        "/system/status",
        system_status,
        methods=["GET"],
        response_model=SystemStatusResponse,
        tags=["system"],
    )
    router.add_api_route(
        "/system/capabilities",
        capabilities,
        methods=["GET"],
        response_model=CapabilitiesResponse,
        tags=["system"],
    )
    router.add_api_route(
        "/system/configuration",
        configuration,
        methods=["GET"],
        response_model=FittingConfigurationResponse,
        tags=["system"],
    )
    return router


###############################################################################
def _register_ml(application: FastAPI, runtime: ApplicationRuntime) -> None:
    # Routes are always mounted; only those that start work are gated on the
    # verified deep learning installation.
    configure_environment()
    ml_container = LazyMlContainer(
        runtime.config,
        snapshot_access=runtime.training_data,
        devices=runtime.deep_learning.devices,
    )
    register_ml_routes(application, ml_container, prefix="/api/v1")
    runtime.ml_container = ml_container
    application.state.ml_container = ml_container


###############################################################################
# One budget covers the whole shutdown sequence so the launcher's own wait can
# be sized above it; each step also has its own bound so one hang cannot starve
# the steps after it (the database and log handles are always released).
SHUTDOWN_BUDGET_SECONDS = 12.0
SHUTDOWN_STEP_TIMEOUT_SECONDS = 5.0


###############################################################################
async def _run_shutdown_step(name: str, work: Awaitable[Any], timeout: float) -> None:
    try:
        await asyncio.wait_for(work, timeout=timeout)
    except TimeoutError:
        logger.warning(
            "Shutdown step '%s' did not finish within %.0f s.", name, timeout
        )
    except Exception:  # noqa: BLE001
        logger.warning("Shutdown step '%s' failed.", name, exc_info=True)


###############################################################################
async def shutdown_application(application: FastAPI) -> None:
    """Stop work, then release resources in dependency order; safe to call twice."""
    state = application.state
    if state.shutdown_started:
        return
    state.shutdown_started = True
    state.stopping = True
    state.ready = False
    started = monotonic()
    deadline = started + SHUTDOWN_BUDGET_SECONDS

    def remaining() -> float:
        return max(1.0, deadline - monotonic())

    core: CoreServiceContainer = state.core_container
    ml_container = getattr(state, "ml_container", None)
    managers = [core.job_manager]
    if ml_container is not None and ml_container.job_manager is not None:
        managers.append(ml_container.job_manager)
    logger.info("Shutting down: stopping background work.")
    # Signal every job first so they all wind down in parallel, then wait.
    for manager in managers:
        manager.begin_shutdown()
    await asyncio.gather(
        _run_shutdown_step(
            "public data sync",
            core.public_data_sync.close(),
            SHUTDOWN_STEP_TIMEOUT_SECONDS,
        ),
        *(
            _run_shutdown_step(
                "background jobs",
                asyncio.to_thread(manager.wait_stopped, remaining()),
                remaining() + 2.0,
            )
            for manager in managers
        ),
        _run_shutdown_step(
            "deep learning operation",
            asyncio.to_thread(
                state.deep_learning.shutdown, SHUTDOWN_STEP_TIMEOUT_SECONDS
            ),
            SHUTDOWN_STEP_TIMEOUT_SECONDS + 1.0,
        ),
    )
    if state.runtime.database_ready:
        await _run_shutdown_step(
            "interrupted fitting sessions",
            asyncio.to_thread(core.fitting_service.fail_interrupted_sessions),
            SHUTDOWN_STEP_TIMEOUT_SECONDS,
        )
    await _run_shutdown_step(
        "HTTP clients", core.close_http_services(), SHUTDOWN_STEP_TIMEOUT_SECONDS
    )
    await _run_shutdown_step(
        "database",
        asyncio.to_thread(core.database.dispose),
        SHUTDOWN_STEP_TIMEOUT_SECONDS,
    )
    logger.info("Shutdown complete in %.1f s.", monotonic() - started)
    close_file_logging()
    state.shutdown_complete.set()


###############################################################################
@asynccontextmanager
async def app_lifespan(application: FastAPI) -> AsyncIterator[None]:
    config: AdsmodConfig = application.state.config
    storage_root = resolve_storage_root(config)
    storage_root.mkdir(parents=True, exist_ok=True)
    configure_logging(storage_root / "logs")
    try:
        prepare_database_for_startup(
            config.application.database,
            storage_root=storage_root,
        )
        settings = application.state.settings_store.initialize(config.user_settings())
        config = AdsmodConfig.assemble(
            database=config.application.database,
            storage_root=storage_root,
            settings=settings,
            runtime=config.runtime,
        )
        application.state.config = config
        application.state.runtime.config = config
        application.state.runtime.startup_settings = settings
        application.state.core_container.apply_settings(config)
        application.state.core_container.public_data_service.ensure_sources()
        application.state.core_container.fitting_service.fail_interrupted_sessions()
        application.state.runtime.database_ready = True
        # A shutdown requested while starting skips the remaining steps; the
        # shutdown sequence below still runs and releases what exists.
        if not application.state.stopping:
            await application.state.core_container.public_data_sync.start()
    except Exception as exc:  # noqa: BLE001
        application.state.runtime.database_ready = False
        if isinstance(exc, DatabaseMigrationError):  # its messages are for the user
            application.state.runtime.database_error = str(exc)
        logger.warning(
            "Configured database is unavailable during startup (%s); database-dependent services are paused.",
            type(exc).__name__,
        )
    if not application.state.stopping:
        try:
            application.state.deep_learning.start()
        except Exception:  # noqa: BLE001 - an optional feature never stops the core
            logger.warning("Deep learning startup checks failed.", exc_info=True)
        application.state.ready = True
    try:
        yield
    finally:
        await shutdown_application(application)


###############################################################################
async def database_switch_admission(
    request: Request, call_next: RequestResponseEndpoint
) -> Response:
    path = request.url.path
    if request.app.state.stopping and path.startswith("/api/v1/"):
        return JSONResponse(
            status_code=503, content={"detail": "ADSMOD is shutting down."}
        )
    if path.startswith("/api/v1/database"):
        return await call_next(request)
    if (
        path.startswith("/api/v1/")
        and not path.startswith(DATABASE_INDEPENDENT_PREFIXES)
        and not request.app.state.runtime.database_ready
    ):
        return JSONResponse(
            status_code=503,
            content={
                "detail": f"{request.app.state.runtime.database_error} "
                "Open Settings > Database to switch or repair it."
            },
        )
    gate: DatabaseRequestGate = request.app.state.database_request_gate
    if not await gate.enter():
        return JSONResponse(
            status_code=503,
            content={"detail": "Database is switching; retry the request shortly."},
        )
    try:
        return await call_next(request)
    finally:
        await gate.leave()


###############################################################################
def create_app(
    config: AdsmodConfig,
    *,
    settings_store: ApplicationSettingsStore | None = None,
) -> FastAPI:
    database_manager = settings_store.database if settings_store is not None else None
    container = CoreServiceContainer(config, database_manager=database_manager)
    store = settings_store or ApplicationSettingsStore(container.database)

    def is_busy() -> bool:
        # Dataset builds and training are the only jobs that use the ML stack.
        ml_jobs = (
            runtime.ml_container.job_manager
            if runtime.ml_container is not None
            else None
        )
        return ml_jobs is not None and ml_jobs.is_job_running()

    runtime = ApplicationRuntime(
        config=config,
        container=container,
        training_data=TrainingDataService(container),
        settings_store=store,
        startup_settings=config.user_settings(),
        deep_learning=DeepLearningManager(config, is_busy=is_busy),
    )
    application = FastAPI(
        title=FASTAPI_TITLE,
        description=FASTAPI_DESCRIPTION,
        version=__version__,
        lifespan=app_lifespan,
    )
    application.state.config = config
    application.state.ready = False
    # ``stopping`` is set as soon as shutdown is requested (by a signal or the
    # lifespan); ``shutdown_complete`` lets a console-close handler wait for it.
    application.state.stopping = False
    application.state.shutdown_started = False
    application.state.shutdown_complete = threading.Event()
    application.state.core_container = container
    application.state.runtime = runtime
    application.state.deep_learning = runtime.deep_learning
    application.state.system_sampler = SystemStatusSampler()
    application.state.settings_store = store
    application.state.settings_update_lock = asyncio.Lock()
    application.state.database_switch_lock = asyncio.Lock()
    application.state.database_request_gate = DatabaseRequestGate()

    application.add_exception_handler(
        ServiceShuttingDown,
        lambda _request, exc: JSONResponse(
            status_code=503, content={"detail": str(exc)}
        ),
    )
    application.add_middleware(BaseHTTPMiddleware, dispatch=database_switch_admission)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            *config.runtime.cors_origins,
        ],
        allow_credentials=config.runtime.cors_allow_credentials,
        allow_methods=list(config.runtime.cors_allow_methods),
        allow_headers=list(config.runtime.cors_allow_headers),
    )
    application.include_router(health_router)
    application.include_router(_build_system_router(), prefix="/api/v1")
    application.include_router(create_settings_router(), prefix="/api/v1")
    application.include_router(create_database_router(), prefix="/api/v1")
    application.include_router(create_deep_learning_router(), prefix="/api/v1")
    register_core_routes(application, container, prefix="/api/v1")
    _register_ml(application, runtime)
    if not register_frontend_routes(application):
        register_root_routes(application)
    return application


__all__ = ["app_lifespan", "create_app"]
