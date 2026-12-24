# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

import hashlib
import math
import threading
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np

from server.configurations.settings import AdsmodConfig, MINIMIZE_MODEL_METRICS
from server.domain.fitting import (
    ExperimentCurvesResponse,
    FittedCurve,
    ExperimentFitRequest,
    ExperimentFitResponse,
    FitMetrics,
    FittedParameter,
    FittingDatasetReadiness,
    FittingExperimentSummary,
    FittingSessionDetail,
    FittingSessionListResponse,
    FittingSessionRequest,
    FittingSessionStartResponse,
    FittingSessionSummary,
    ModelCatalogResponse,
    ModelDefinition,
    ModelSettingsUpdate,
    ParameterBounds,
    SessionModelResult,
)
from server.services.modeling.fitting import (
    FittingCancelledError,
    MODEL_VERSION,
    FitComputation,
    FittingPipeline,
    converts_through_exponent,
    display_parameter_value,
    display_standard_error,
    parameter_unit,
    pressure_factor,
    raise_if_cancelled,
    related_exponent,
)
from server.services.modeling.models import AdsorptionModels, ModelSpec
from server.common.units import UnitRegistry
from server.common.utils.logger import logger
from server.domain.jobs import (
    JobCancelResponse,
    JobListResponse,
    JobStatusResponse,
)
from server.repositories.datasets import DatasetRepository
from server.repositories.fitting import FittingRepository, SessionQuery
from server.repositories.model_settings import ModelSettingsRepository
from server.repositories.schemas.models import FitResult, FittingSession
from server.services.job_responses import JobResponseFactory
from server.services.jobs import JobManager

METRIC_NAMES = (
    "sse",
    "rmse",
    "mae",
    "r_squared",
    "adjusted_r_squared",
    "chi_square",
    "aic",
    "aicc",
    "bic",
)
TERMINAL_JOB_STATES = {"completed", "failed", "cancelled"}
INTERRUPTED_MESSAGE = "Interrupted by application restart."


###############################################################################
@dataclass(frozen=True)
class DatasetExperiment:
    isotherm_id: int
    name: str
    series: dict[str, Any] | None
    reason: str | None


###############################################################################
class FittingService:
    JOB_TYPE = "fitting"

    # -------------------------------------------------------------------------
    def __init__(
        self,
        *,
        config: AdsmodConfig,
        datasets: DatasetRepository,
        results: FittingRepository,
        model_settings: ModelSettingsRepository,
        job_manager: JobManager | None = None,
        pipeline: FittingPipeline | None = None,
    ) -> None:
        self.config = config
        self.datasets = datasets
        self.results = results
        self.model_settings = model_settings
        self.job_manager = job_manager or JobManager(logger=logger)
        self.pipeline = pipeline or FittingPipeline()
        self._start_lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._session_ids_by_job_id: dict[str, int] = {}
        self._job_ids_by_session_id: dict[int, str] = {}

    # Global model catalog ----------------------------------------------------
    # -------------------------------------------------------------------------
    @staticmethod
    def _spec(model_key: str) -> ModelSpec:
        try:
            return AdsorptionModels.get_spec(model_key)
        except ValueError as exc:
            raise LookupError(str(exc)) from exc

    # -------------------------------------------------------------------------
    def _stored_bounds(
        self,
    ) -> tuple[dict[str, bool], dict[str, dict[str, ParameterBounds]]]:
        stored = self.model_settings.all()
        enabled = {key: item.enabled for key, item in stored.items()}
        bounds = {
            key: {
                name: ParameterBounds.model_validate(values)
                for name, values in item.parameter_bounds.items()
            }
            for key, item in stored.items()
        }
        return enabled, bounds

    # -------------------------------------------------------------------------
    def model_catalog(self) -> ModelCatalogResponse:
        enabled, bounds = self._stored_bounds()
        return ModelCatalogResponse(
            models=self.pipeline.catalog(enabled=enabled, bounds=bounds)
        )

    # -------------------------------------------------------------------------
    def _catalog_entry(self, model_key: str) -> ModelDefinition:
        return next(
            item for item in self.model_catalog().models if item.key == model_key
        )

    # -------------------------------------------------------------------------
    @staticmethod
    def _validate_bounds(
        spec: ModelSpec,
        parameters: dict[str, ParameterBounds],
        *,
        prune_canonical: bool = True,
    ) -> dict[str, dict[str, float]]:
        known = {parameter.name: parameter for parameter in spec.parameters}
        unknown = sorted(set(parameters) - set(known))
        if unknown:
            raise ValueError(
                f"{spec.name} has no parameter(s) named {', '.join(unknown)}."
            )
        customized: dict[str, dict[str, float]] = {}
        for name, bounds in parameters.items():
            if bounds.lower <= 0:
                raise ValueError(
                    f"{spec.name} parameter '{name}' requires a strictly positive lower bound."
                )
            canonical = known[name]
            if (
                prune_canonical
                and math.isclose(bounds.lower, canonical.lower)
                and math.isclose(bounds.upper, canonical.upper)
            ):
                continue
            customized[name] = {"lower": bounds.lower, "upper": bounds.upper}
        return customized

    # -------------------------------------------------------------------------
    def update_model(
        self, model_key: str, update: ModelSettingsUpdate
    ) -> ModelDefinition:
        spec = self._spec(model_key)
        self.model_settings.save(
            spec.key,
            enabled=update.enabled,
            parameter_bounds=self._validate_bounds(spec, update.parameters),
        )
        return self._catalog_entry(spec.key)

    # -------------------------------------------------------------------------
    def reset_model(self, model_key: str) -> ModelDefinition:
        spec = self._spec(model_key)
        enabled, _ = self._stored_bounds()
        self.model_settings.save(
            spec.key, enabled=enabled.get(spec.key, True), parameter_bounds={}
        )
        return self._catalog_entry(spec.key)

    # Dataset readiness -------------------------------------------------------
    # -------------------------------------------------------------------------
    def _load_dataset(self, dataset_id: int) -> tuple[str, list[DatasetExperiment]]:
        dataset_name, identities = self.datasets.experiment_identities(dataset_id)
        experiments: list[DatasetExperiment] = []
        for isotherm_id, name in identities:
            try:
                series = self.datasets.fitting_series(dataset_id, isotherm_id)
            except ValueError as exc:
                experiments.append(DatasetExperiment(isotherm_id, name, None, str(exc)))
                continue
            experiments.append(DatasetExperiment(isotherm_id, name, series, None))
        return dataset_name, experiments

    # -------------------------------------------------------------------------
    @staticmethod
    def _model_incompatibility(
        experiments: list[DatasetExperiment],
    ) -> dict[str, str]:
        """Explain which models cannot be fitted to every eligible experiment."""
        loaded = [item for item in experiments if item.series is not None]
        reasons: dict[str, str] = {}
        for key in AdsorptionModels.model_names:
            spec = AdsorptionModels.get_spec(key)
            for item in loaded:
                series = item.series or {}
                pressure = series["pressure"]
                reason = None
                if len(pressure) <= len(spec.parameters):
                    reason = (
                        f"Needs more than {len(spec.parameters)} measurements per "
                        f"experiment; '{item.name}' has {len(pressure)}."
                    )
                elif key in {"freundlich", "temkin"} and any(
                    value <= 0 for value in pressure
                ):
                    reason = (
                        f"Requires strictly positive pressure; '{item.name}' "
                        "contains a zero-pressure point."
                    )
                elif key == "dubinin_radushkevich" and not (
                    series["pressure_basis"] == "relative"
                    or (series.get("saturation_pressure_pa") or 0) > 0
                ):
                    reason = (
                        "Requires relative pressure or a saturation pressure; "
                        f"'{item.name}' has neither."
                    )
                if reason is not None:
                    reasons[key] = reason
                    break
        return reasons

    # -------------------------------------------------------------------------
    @staticmethod
    def _uncertainty_complete(series: dict[str, Any]) -> bool:
        values = series.get("uptake_stddev") or []
        return bool(values) and all(value is not None and value > 0 for value in values)

    # -------------------------------------------------------------------------
    def dataset_readiness(self, dataset_id: int) -> FittingDatasetReadiness:
        dataset_name, experiments = self._load_dataset(dataset_id)
        eligible = [item for item in experiments if item.series is not None]
        return FittingDatasetReadiness(
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            experiment_count=len(experiments),
            eligible_count=len(eligible),
            ready=bool(experiments) and len(eligible) == len(experiments),
            inverse_sigma_available=bool(eligible)
            and all(self._uncertainty_complete(item.series or {}) for item in eligible),
            model_incompatibility=self._model_incompatibility(experiments),
            experiments=[
                FittingExperimentSummary(
                    isotherm_id=item.isotherm_id,
                    name=item.name,
                    eligible=item.series is not None,
                    reason=item.reason,
                )
                for item in experiments
            ],
        )

    # Session execution -------------------------------------------------------
    # -------------------------------------------------------------------------
    def _resolve_models(
        self, payload: FittingSessionRequest
    ) -> tuple[
        list[str],
        dict[str, dict[str, ParameterBounds]],
        dict[str, dict[str, ParameterBounds]],
    ]:
        enabled, global_bounds = self._stored_bounds()
        keys: list[str] = []
        for model in payload.models:
            spec = self._spec(model)
            if not enabled.get(spec.key, True):
                raise ValueError(
                    f"{spec.name} is disabled in the adsorption model catalog."
                )
            if spec.key not in keys:
                keys.append(spec.key)
        overrides: dict[str, dict[str, ParameterBounds]] = {}
        for model, parameters in payload.parameter_overrides.items():
            spec = self._spec(model)
            if spec.key not in keys:
                raise ValueError(
                    f"Parameter overrides were given for {spec.name}, which is not selected."
                )
            # Session overrides are explicit: keep them even when they equal canonical bounds.
            validated = self._validate_bounds(spec, parameters, prune_canonical=False)
            overrides[spec.key] = {
                name: ParameterBounds(**values) for name, values in validated.items()
            }
        effective: dict[str, dict[str, ParameterBounds]] = {}
        for key in keys:
            spec = AdsorptionModels.get_spec(key)
            effective[key] = {
                parameter.name: overrides.get(key, {}).get(parameter.name)
                or global_bounds.get(key, {}).get(parameter.name)
                or ParameterBounds(lower=parameter.lower, upper=parameter.upper)
                for parameter in spec.parameters
            }
        return keys, effective, overrides

    # -------------------------------------------------------------------------
    def start_session(
        self, payload: FittingSessionRequest
    ) -> FittingSessionStartResponse:
        fitting_config = self.config.application.fitting
        poll_interval = self.config.application.jobs.polling_interval
        if payload.max_evaluations > fitting_config.max_iterations_upper_bound:
            raise ValueError(
                "max_evaluations exceeds the configured maximum iteration ceiling."
            )
        # Relative-pressure results are always shown as p/p0, so the pressure unit
        # only ever applies to absolute pressures.
        pressure_factor(payload.display_units.pressure, "absolute")
        UnitRegistry.uptake_factor_to_mol_kg(payload.display_units.uptake)
        keys, effective, overrides = self._resolve_models(payload)
        with self._start_lock:
            if self.job_manager.is_job_running(self.JOB_TYPE):
                raise ValueError("A fitting session is already running.")
            dataset_name, experiments = self._load_dataset(payload.dataset_id)
            if not experiments:
                raise ValueError("The selected dataset has no experiments to fit.")
            ineligible = [item for item in experiments if item.series is None]
            if ineligible and not payload.skip_ineligible:
                details = "; ".join(
                    f"{item.name}: {item.reason}" for item in ineligible
                )
                raise ValueError(
                    f"{len(ineligible)} experiment(s) cannot be fitted. {details}"
                )
            if len(ineligible) == len(experiments):
                raise ValueError("No experiment in the dataset can be fitted.")
            incompatible = self._model_incompatibility(experiments)
            blocked = [key for key in keys if key in incompatible]
            if blocked:
                raise ValueError(
                    "; ".join(
                        f"{AdsorptionModels.get_spec(key).name}: {incompatible[key]}"
                        for key in blocked
                    )
                )
            series_list = [
                item.series for item in experiments if item.series is not None
            ]
            if payload.weighting == "inverse_sigma" and not all(
                self._uncertainty_complete(series) for series in series_list
            ):
                raise ValueError(
                    "Inverse-sigma weighting requires complete positive uncertainties "
                    "for every experiment in the dataset."
                )
            hashes = [self.pipeline.input_hash(series) for series in series_list]
            configuration = {
                "models": keys,
                "optimizer": payload.optimizer,
                "weighting": payload.weighting,
                "max_evaluations": payload.max_evaluations,
                "model_bounds": {
                    key: {name: bounds.model_dump() for name, bounds in values.items()}
                    for key, values in effective.items()
                },
                "session_overrides": {
                    key: {name: bounds.model_dump() for name, bounds in values.items()}
                    for key, values in overrides.items()
                },
                "bounds_unit_system": {"pressure": "Pa", "uptake": "mol/kg"},
                "display_units": payload.display_units.model_dump(),
                "best_model_metric": fitting_config.best_model_metric,
                "model_version": MODEL_VERSION,
                "experiments": [
                    {
                        "isotherm_id": series["isotherm_id"],
                        "name": series["isotherm_name"],
                        "input_sha256": digest,
                    }
                    for series, digest in zip(series_list, hashes, strict=True)
                ],
                "skipped_experiments": [
                    {
                        "isotherm_id": item.isotherm_id,
                        "name": item.name,
                        "reason": item.reason,
                    }
                    for item in ineligible
                ],
            }
            session_id = self.results.create_session(
                name=payload.name,
                dataset_id=payload.dataset_id,
                dataset_name=dataset_name,
                isotherm_ids=[series["isotherm_id"] for series in series_list],
                models=keys,
                input_sha256=hashlib.sha256(
                    "".join(hashes).encode("ascii")
                ).hexdigest(),
                optimizer=payload.optimizer,
                weighting=payload.weighting,
                max_evaluations=payload.max_evaluations,
                pressure_display_unit=payload.display_units.pressure,
                uptake_display_unit=payload.display_units.uptake,
                configuration=configuration,
            )
            try:
                job_id = self.job_manager.start_job(
                    job_type=self.JOB_TYPE,
                    runner=self._run_session_sync,
                    args=(session_id, configuration, series_list),
                )
            except Exception as exc:
                self.results.fail_session(session_id, str(exc))
                raise
            with self._lifecycle_lock:
                self._session_ids_by_job_id[job_id] = session_id
                self._job_ids_by_session_id[session_id] = job_id
            return FittingSessionStartResponse(
                session_id=session_id, job_id=job_id, poll_interval=poll_interval
            )

    # -------------------------------------------------------------------------
    @staticmethod
    def _persistence_record(
        computation: FitComputation, series: dict[str, Any]
    ) -> dict[str, Any]:
        metrics = computation.metrics.values
        pressure_basis = series["pressure_basis"]
        parameters: list[dict[str, Any]] = []
        if computation.parameters is not None:
            related_value = related_exponent(computation.spec, computation.parameters)
            for index, parameter in enumerate(computation.spec.parameters):
                parameters.append(
                    {
                        "name": parameter.name,
                        "position": index,
                        "value_canonical": float(computation.parameters[index]),
                        "standard_error_canonical": (
                            float(computation.standard_errors[index])
                            if computation.standard_errors is not None
                            else None
                        ),
                        "ci95_low_canonical": (
                            float(computation.ci95_low[index])
                            if computation.ci95_low is not None
                            else None
                        ),
                        "ci95_high_canonical": (
                            float(computation.ci95_high[index])
                            if computation.ci95_high is not None
                            else None
                        ),
                        "lower_bound_canonical": float(computation.lower_bounds[index]),
                        "upper_bound_canonical": float(computation.upper_bounds[index]),
                        "unit_canonical": parameter_unit(
                            parameter,
                            pressure_unit="1" if pressure_basis == "relative" else "Pa",
                            uptake_unit="mol/kg",
                            related_value=related_value,
                        ),
                    }
                )
        return {
            "isotherm_id": series["isotherm_id"],
            "isotherm_name": series["isotherm_name"],
            "model_name": computation.spec.key,
            "model_version": MODEL_VERSION,
            "status": computation.status,
            "convergence_message": computation.message,
            "function_evaluations": computation.function_evaluations,
            "jacobian_rank": computation.jacobian_rank,
            "condition_number": computation.condition_number,
            "observation_count": len(series["pressure"]),
            "parameter_count": len(computation.spec.parameters),
            **metrics,
            "predicted_observations": [float(value) for value in computation.predicted],
            "predicted_curve": [
                {
                    "pressure": float(pressure),
                    "pressure_unit": "1" if pressure_basis == "relative" else "Pa",
                    "uptake_mol_kg": float(uptake),
                }
                for pressure, uptake in zip(
                    computation.curve_pressure,
                    computation.curve_uptake,
                    strict=True,
                )
            ],
            "warnings": computation.warnings,
            "rank": computation.rank,
            "parameter_covariance": (
                None
                if computation.covariance is None
                else computation.covariance.tolist()
            ),
            "parameters": parameters,
        }

    # -------------------------------------------------------------------------
    @staticmethod
    def _rank(computations: list[FitComputation], metric: str) -> str:
        """Rank by `metric`, falling back to RMSE then R² when it is undefined for all models.

        Returns the metric actually used so the caller can note a fallback.
        """
        for item in computations:
            item.rank = None
        for candidate in dict.fromkeys((metric, "rmse", "r_squared")):
            ranked = [
                item
                for item in computations
                if item.status != "failed"
                and item.metrics.values.get(candidate) is not None
                and np.isfinite(float(item.metrics.values[candidate]))
            ]
            if ranked:
                break
        else:
            return metric
        ranked.sort(
            key=lambda item: float(item.metrics.values[candidate]),
            reverse=candidate not in MINIMIZE_MODEL_METRICS,
        )
        for rank, item in enumerate(ranked, start=1):
            item.rank = rank
        return candidate

    # -------------------------------------------------------------------------
    def _publish_progress(
        self, job_id: str | None, session_id: int, log: list[str], progress: float
    ) -> None:
        if job_id is None:
            return
        self.job_manager.update_progress(job_id, progress)
        self.job_manager.update_result(
            job_id, {"session_id": session_id, "log": list(log)}
        )

    # -------------------------------------------------------------------------
    def _run_session_sync(
        self,
        session_id: int,
        configuration: dict[str, Any],
        series_list: list[dict[str, Any]],
        stop_event: Any | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        request = ExperimentFitRequest.model_validate(
            {
                key: configuration[key]
                for key in (
                    "models",
                    "optimizer",
                    "max_evaluations",
                    "weighting",
                    "model_bounds",
                    "display_units",
                )
            }
        )
        metric = configuration["best_model_metric"]
        log: list[str] = [
            f"[INFO] Fitting {len(request.models)} model(s) to {len(series_list)} experiment(s)."
        ]

        self._publish_progress(job_id, session_id, log, 0.0)
        # Arrays are several times smaller than the records stored for them, which
        # are therefore built one at a time while saving.
        fits: list[tuple[FitComputation, dict[str, Any]]] = []
        statuses: list[str] = []
        try:
            for index, series in enumerate(series_list, start=1):
                raise_if_cancelled(stop_event)
                log.append(
                    f"[INFO] ({index}/{len(series_list)}) {series['isotherm_name']}"
                )
                self._publish_progress(
                    job_id, session_id, log, 100.0 * (index - 1) / len(series_list)
                )
                computations = self.pipeline.run(series, request, stop_event=stop_event)
                used_metric = self._rank(computations, metric)
                if used_metric != metric:
                    log.append(
                        f"[WARN]   {metric.upper()} is undefined for every model "
                        f"(too few measurements); best model chosen by {used_metric}."
                    )
                for item in computations:
                    statuses.append(item.status)
                    if item.status == "failed":
                        log.append(f"[WARN]   {item.spec.name}: {item.message}")
                best = next(
                    (item.spec.name for item in computations if item.rank == 1), None
                )
                log.append(f"[INFO]   Best model: {best or 'none'}")
                fits.extend((item, series) for item in computations)
            status, summary = self._session_outcome(statuses, len(series_list))
            log.append(f"[{'ERROR' if status == 'failed' else 'INFO'}] {summary}")
            with self._lifecycle_lock:
                raise_if_cancelled(stop_event)
                self.results.complete_session(
                    session_id,
                    status=status,
                    message=summary,
                    results=(self._persistence_record(*fit) for fit in fits),
                    log=log,
                )
            self._publish_progress(job_id, session_id, log, 100.0)
            return {
                "session_id": session_id,
                "status": status,
                "summary": summary,
                "log": log,
            }
        except FittingCancelledError as exc:
            log.append(f"[WARN] {exc}")
            log.extend(self._discarded_fits_log(fits))
            with self._lifecycle_lock:
                self.results.cancel_session(session_id, log=log)
            raise
        except Exception as exc:
            log.append(f"[ERROR] {exc}")
            with self._lifecycle_lock:
                if stop_event is not None and stop_event.is_set():
                    log.extend(self._discarded_fits_log(fits))
                    self.results.cancel_session(session_id, log=log)
                else:
                    self.results.fail_session(session_id, str(exc), log)
            raise

    # -------------------------------------------------------------------------
    @staticmethod
    def _discarded_fits_log(
        fits: list[tuple[FitComputation, dict[str, Any]]],
    ) -> list[str]:
        """A cancelled session stores no results, though the log names best models."""
        finished = len({series["isotherm_id"] for _, series in fits})
        if not finished:
            return []
        return [
            f"[WARN] Discarded the fits of {finished} finished experiment(s). "
            "No results were saved, including the best models listed above."
        ]

    # -------------------------------------------------------------------------
    @staticmethod
    def _session_outcome(statuses: list[str], experiment_count: int) -> tuple[str, str]:
        fitted = sum(status != "failed" for status in statuses)
        warned = statuses.count("warning")
        status = (
            "failed"
            if fitted == 0
            else "warning"
            if warned or fitted < len(statuses)
            else "completed"
        )
        summary = (
            f"{fitted} of {len(statuses)} model fits succeeded across "
            f"{experiment_count} experiment(s)"
            + (f", {warned} with warnings." if warned else ".")
        )
        return status, summary

    # -------------------------------------------------------------------------
    def fail_interrupted_sessions(self) -> int:
        return self.results.fail_interrupted_sessions(INTERRUPTED_MESSAGE)

    # Jobs ----------------------------------------------------------------------
    # -------------------------------------------------------------------------
    def _forget_job(self, job_id: str) -> None:
        session_id = self._session_ids_by_job_id.pop(job_id, None)
        if session_id is not None:
            self._job_ids_by_session_id.pop(session_id, None)

    # -------------------------------------------------------------------------
    def get_job_status(self, job_id: str) -> JobStatusResponse:
        job_status = self.job_manager.get_job_status(job_id)
        if job_status is None:
            raise LookupError(f"Job {job_id} not found.")
        if job_status["status"] in TERMINAL_JOB_STATES:
            with self._lifecycle_lock:
                self._forget_job(job_id)
        return JobResponseFactory.status(
            job_status=job_status,
            poll_interval=self.config.application.jobs.polling_interval,
        )

    # -------------------------------------------------------------------------
    def list_jobs(self) -> JobListResponse:
        return JobResponseFactory.list(
            job_statuses=self.job_manager.list_jobs(self.JOB_TYPE),
            poll_interval=self.config.application.jobs.polling_interval,
        )

    # -------------------------------------------------------------------------
    def cancel_job(self, job_id: str) -> JobCancelResponse:
        with self._lifecycle_lock:
            session_id = self._session_ids_by_job_id.get(job_id)
            if session_id is not None and not self.results.is_session_running(
                session_id
            ):
                raise ValueError(
                    f"Job {job_id} cannot be cancelled (not found or already completed)."
                )
            if not self.job_manager.cancel_job(job_id):
                raise ValueError(
                    f"Job {job_id} cannot be cancelled (not found or already completed)."
                )
            if session_id is not None:
                self.results.cancel_session(session_id)
                self._forget_job(job_id)
            return JobResponseFactory.cancelled(job_id)

    # Session reads -------------------------------------------------------------
    # -------------------------------------------------------------------------
    @staticmethod
    def _best_models(record: FittingSession) -> dict[str, str | None]:
        best: dict[str, str | None] = {}
        for result in record.results:
            best.setdefault(result.isotherm_name, None)
            if result.rank == 1:
                best[result.isotherm_name] = result.model_name
        return best

    # -------------------------------------------------------------------------
    def _summary_fields(
        self,
        record: FittingSession,
        best_models: dict[str, str | None] | None = None,
    ) -> dict[str, Any]:
        duration = (
            (record.completed_at - record.created_at).total_seconds()
            if record.completed_at is not None
            else None
        )
        return {
            "id": record.id,
            "name": record.name,
            "dataset_id": record.dataset_id,
            "dataset_name": record.dataset_name,
            "status": record.status,
            "message": record.message,
            "models": [item.model_key for item in record.models],
            "experiment_count": len(record.isotherm_ids),
            "optimizer": record.optimizer,
            "weighting": record.weighting,
            "max_evaluations": record.max_evaluations,
            "created_at": record.created_at.isoformat(),
            "completed_at": record.completed_at.isoformat()
            if record.completed_at
            else None,
            "duration_seconds": duration,
            "best_models": self._best_models(record)
            if best_models is None
            else best_models,
        }

    # -------------------------------------------------------------------------
    def list_sessions(self, query: SessionQuery) -> FittingSessionListResponse:
        records, total = self.results.list_sessions(query)
        best_models = self.results.best_models([item.id for item in records])
        return FittingSessionListResponse(
            items=[
                FittingSessionSummary(
                    **self._summary_fields(item, best_models[item.id]),
                    stale=item.status != "running" and self._session_staleness(item)[0],
                )
                for item in records
            ],
            total=total,
            page=query.page,
            page_size=query.page_size,
        )

    # -------------------------------------------------------------------------
    @staticmethod
    def _display_result(
        result: FitResult, pressure_unit: str, uptake_unit: str
    ) -> SessionModelResult:
        spec = AdsorptionModels.get_spec(result.model_name)
        # Without a pascal in any canonical unit the pressures were relative, or no
        # parameter depends on pressure and the basis makes no difference.
        relative = not any("Pa" in item.unit_canonical for item in result.parameters)
        shown_pressure = "1" if relative else pressure_unit
        p_factor = pressure_factor(
            shown_pressure, "relative" if relative else "absolute"
        )
        _, q_factor, _ = UnitRegistry.uptake_factor_to_mol_kg(uptake_unit, None)
        stored = {item.name: item for item in result.parameters}
        items = [stored[item.name] for item in spec.parameters if item.name in stored]
        values = np.array([item.value_canonical for item in items])
        related = related_exponent(spec, values) if items else 1.0
        parameters: list[FittedParameter] = []
        warnings = list(result.warnings)
        for index, (parameter, item) in enumerate(zip(spec.parameters, items)):
            shown = partial(
                display_parameter_value,
                parameter=parameter,
                pressure_factor_value=p_factor,
                uptake_factor_value=q_factor,
                related_value=related,
            )
            value = float(shown(item.value_canonical) or 0.0)
            unit = parameter_unit(
                parameter,
                pressure_unit=shown_pressure,
                uptake_unit=uptake_unit,
                related_value=related,
            )
            error = shown(item.standard_error_canonical)
            low = shown(item.ci95_low_canonical)
            high = shown(item.ci95_high_canonical)
            if error and converts_through_exponent(parameter, p_factor):
                if result.parameter_covariance is None:
                    error = low = high = None
                    warnings.append(
                        f"The uncertainty of '{parameter.name}' cannot be given in "
                        f"{unit} for a fit saved by an earlier version; fit it again "
                        "to obtain it."
                    )
                else:
                    # The interval keeps the quantile used when it was fitted.
                    quantile = (high - low) / (2.0 * error)
                    error = display_standard_error(
                        spec,
                        index,
                        values,
                        np.array(result.parameter_covariance),
                        pressure_factor_value=p_factor,
                        uptake_factor_value=q_factor,
                    )
                    low, high = value - quantile * error, value + quantile * error
            parameters.append(
                FittedParameter(
                    name=parameter.name,
                    label=parameter.label,
                    value=value,
                    standard_error=error,
                    ci95_low=low,
                    ci95_high=high,
                    lower_bound=shown(item.lower_bound_canonical),
                    upper_bound=shown(item.upper_bound_canonical),
                    unit=unit,
                )
            )
        return SessionModelResult(
            model=result.model_name,
            name=spec.name,
            status=result.status,  # type: ignore[arg-type]
            convergence_message=result.convergence_message,
            rank=result.rank,
            observation_count=result.observation_count,
            parameters=parameters,
            metrics=FitMetrics(
                **{name: getattr(result, name) for name in METRIC_NAMES}
            ),
            warnings=warnings,
        )

    # -------------------------------------------------------------------------
    def get_session(self, session_id: int) -> FittingSessionDetail:
        record = self.results.get_session(session_id)
        grouped: dict[str, list[FitResult]] = {}
        identities: dict[str, int | None] = {}
        fitted_order: dict[str, int] = {}
        for item in record.configuration.get("experiments", []):
            fitted_order.setdefault(item.get("name"), len(fitted_order))
        for result in sorted(
            record.results,
            key=lambda item: (
                fitted_order.get(item.isotherm_name, len(fitted_order)),
                item.id,
            ),
        ):
            grouped.setdefault(result.isotherm_name, []).append(result)
            identities[result.isotherm_name] = result.isotherm_id
        experiments = [
            ExperimentFitResponse(
                isotherm_id=identities[name],
                experiment_name=name,
                pressure_unit=record.pressure_display_unit,
                uptake_unit=record.uptake_display_unit,
                observation_count=results[0].observation_count,
                best_model=next(
                    (item.model_name for item in results if item.rank == 1), None
                ),
                results=[
                    self._display_result(
                        item, record.pressure_display_unit, record.uptake_display_unit
                    )
                    for item in sorted(
                        results,
                        key=lambda item: (
                            item.rank is None,
                            item.rank or 0,
                            item.model_name,
                        ),
                    )
                ],
            )
            for name, results in grouped.items()
        ]
        # As in the list: a running session has no results to be stale against,
        # and loading every experiment would compete with the fit thread.
        stale, stale_reason = (
            (False, None)
            if record.status == "running"
            else self._session_staleness(record)
        )
        return FittingSessionDetail(
            **self._summary_fields(record),
            configuration=record.configuration,
            log=list(record.log),
            experiments=experiments,
            job_id=self._job_ids_by_session_id.get(record.id),
            stale=stale,
            stale_reason=stale_reason,
        )

    # -------------------------------------------------------------------------
    def _session_staleness(self, record: FittingSession) -> tuple[bool, str | None]:
        """Compare stored experiment fingerprints with the current dataset content."""
        stored_experiments = record.configuration.get("experiments", [])
        current = self.datasets.fitting_fingerprint_inputs(
            record.dataset_id, [int(item["isotherm_id"]) for item in stored_experiments]
        )
        for stored in stored_experiments:
            reason = self._experiment_staleness(
                stored, current.get(int(stored["isotherm_id"]))
            )
            if reason is not None:
                return True, reason
        return False, None

    # -------------------------------------------------------------------------
    def _experiment_staleness(
        self, stored: dict[str, Any], series: dict[str, Any] | None
    ) -> str | None:
        name = stored.get("name")
        if series is None:
            return f"Experiment '{name}' is no longer available or fittable."
        if self.pipeline.input_hash(series) != stored.get("input_sha256"):
            return (
                f"Experiment '{name}' changed after this session was fitted; "
                "results may no longer match the dataset."
            )
        return None

    # -------------------------------------------------------------------------
    def experiment_curves(
        self, session_id: int, experiment: str
    ) -> ExperimentCurvesResponse:
        record, results = self.results.get_curves(session_id, experiment)
        stored = next(
            (
                item
                for item in record.configuration.get("experiments", [])
                if item.get("name") == experiment
            ),
            None,
        )
        if stored is None or not results:
            raise LookupError(
                f"Session {session_id} has no fitted curves for experiment "
                f"'{experiment}'."
            )
        isotherm_id = int(stored["isotherm_id"])
        series = self.datasets.fitting_fingerprint_inputs(
            record.dataset_id, [isotherm_id]
        ).get(isotherm_id)
        stale_reason = self._experiment_staleness(stored, series)
        measured = None if stale_reason or series is None else series
        relative = results[0].predicted_curve[0]["pressure_unit"] == "1"
        pressure_unit = "1" if relative else record.pressure_display_unit
        p_factor = pressure_factor(
            pressure_unit, "relative" if relative else "absolute"
        )
        _, q_factor, _ = UnitRegistry.uptake_factor_to_mol_kg(
            record.uptake_display_unit
        )
        return ExperimentCurvesResponse(
            experiment_name=experiment,
            pressure_unit=pressure_unit,
            uptake_unit=record.uptake_display_unit,
            measured=[]
            if measured is None
            else [
                (pressure / p_factor, uptake / q_factor)
                for pressure, uptake in zip(
                    measured["pressure"], measured["uptake"], strict=True
                )
            ],
            fits=[
                FittedCurve(
                    model=item.model_name,
                    name=AdsorptionModels.get_spec(item.model_name).name,
                    points=[
                        (
                            point["pressure"] / p_factor,
                            point["uptake_mol_kg"] / q_factor,
                        )
                        for point in item.predicted_curve
                    ],
                    residuals=None
                    if measured is None
                    else [
                        (observed - predicted) / q_factor
                        for observed, predicted in zip(
                            measured["uptake"], item.predicted_observations, strict=True
                        )
                    ],
                )
                for item in results
            ],
            stale_reason=stale_reason,
        )

    # -------------------------------------------------------------------------
    def delete_session(self, session_id: int) -> None:
        self.results.delete_session(session_id)
