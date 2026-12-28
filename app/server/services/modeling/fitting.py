# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from server.domain.fitting import (
    DisplayUnits,
    ExperimentFitRequest,
    ModelDefinition,
    ModelParameterDefinition,
    ParameterBounds,
)
from server.common.units import UnitConversionError, UnitRegistry
from server.services.modeling.models import (
    AdsorptionModels,
    ModelSpec,
    ParameterSpec,
)


# Beyond this condition number of the column-scaled Jacobian, the weakest direction
# is within the finite-difference error (sqrt of machine epsilon) of the Jacobian.
CONDITION_WARNING = 1.0 / math.sqrt(np.finfo(np.float64).eps)
CURVE_POINT_COUNT = 200
MODEL_VERSION = "2.2"
# SciPy's default 1e-8 can stop measurably short of the optimum on the nearly
# linear part of a saturating isotherm, where the objective is almost flat.
SOLVER_TOLERANCE = 1e-12
# Relative objective difference below which two solutions count as equally good.
COST_TOLERANCE = 1e-6
# SciPy's least_squares status for termination on the step size alone.
XTOL_REACHED = 3


###############################################################################
class FittingCancelledError(RuntimeError):
    """Raised when a fitting job receives a cooperative cancellation request."""


###############################################################################
def raise_if_cancelled(stop_event: Any | None) -> None:
    if stop_event is not None and stop_event.is_set():
        raise FittingCancelledError("Fitting cancelled.")


###############################################################################
@dataclass
class MetricResult:
    values: dict[str, float | None]
    warnings: list[str] = field(default_factory=list)


###############################################################################
@dataclass
class FitComputation:
    spec: ModelSpec
    status: str
    message: str
    parameters: np.ndarray | None
    covariance: np.ndarray | None
    standard_errors: np.ndarray | None
    ci95_low: np.ndarray | None
    ci95_high: np.ndarray | None
    lower_bounds: np.ndarray | None
    upper_bounds: np.ndarray | None
    metrics: MetricResult
    predicted: np.ndarray
    curve_pressure: np.ndarray
    curve_uptake: np.ndarray
    function_evaluations: int | None
    jacobian_rank: int | None
    condition_number: float | None
    warnings: list[str] = field(default_factory=list)
    rank: int | None = None


###############################################################################
def finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


###############################################################################
def information_criteria(
    log_likelihood: float | None, likelihood_k: int, n: int, warnings: list[str]
) -> tuple[float | None, float | None, float | None]:
    if log_likelihood is None:
        return None, None, None
    aic = -2.0 * log_likelihood + 2.0 * likelihood_k
    bic = -2.0 * log_likelihood + likelihood_k * math.log(n) if n > 0 else None
    aicc = (
        aic + (2.0 * likelihood_k * (likelihood_k + 1.0)) / (n - likelihood_k - 1.0)
        if n > likelihood_k + 1
        else None
    )
    if aicc is None:
        warnings.append(
            "AICc is undefined because the sample size is too small for the likelihood parameter count."
        )
    return aic, aicc, bic


###############################################################################
def compute_metrics(
    observed: np.ndarray,
    predicted: np.ndarray,
    parameter_count: int,
    uncertainty: np.ndarray | None = None,
    weighting: str = "unweighted",
) -> MetricResult:
    residuals = observed - predicted
    n = int(observed.size)
    k = int(parameter_count)
    warnings: list[str] = []
    sse = float(np.sum(residuals**2, dtype=np.float64))
    rmse = math.sqrt(sse / n) if n > 0 else None
    mae = float(np.mean(np.abs(residuals))) if n > 0 else None

    centered = observed - float(np.mean(observed)) if n else observed
    tss = float(np.sum(centered**2, dtype=np.float64))
    # Identical values can leave a rounding-sized variance around their mean,
    # which would turn R² into an arbitrary huge negative number.
    rounding = 1e-12 * float(np.max(np.abs(observed))) if n else 0.0
    if tss <= n * rounding**2:
        r_squared = None
        warnings.append(
            "R² and adjusted R² are undefined because the observed uptake has zero variance."
        )
    else:
        r_squared = 1.0 - sse / tss

    if r_squared is None:
        adjusted_r_squared = None
    elif n <= k + 1:
        adjusted_r_squared = None
        warnings.append(
            "Adjusted R² is undefined because there are insufficient residual degrees of freedom."
        )
    else:
        adjusted_r_squared = 1.0 - (1.0 - r_squared) * (n - 1) / (n - k - 1)

    if uncertainty is None:
        chi_square = None
    elif (
        uncertainty.size != n
        or np.any(~np.isfinite(uncertainty))
        or np.any(uncertainty <= 0)
    ):
        chi_square = None
        warnings.append(
            "Chi-square is undefined because uptake uncertainties are incomplete or invalid."
        )
    else:
        chi_square = float(np.sum((residuals / uncertainty) ** 2))

    if (
        weighting == "inverse_sigma"
        and uncertainty is not None
        and uncertainty.size == n
        and np.all(np.isfinite(uncertainty))
        and np.all(uncertainty > 0)
    ):
        # Known-sigma Gaussian likelihood; model parameters only are counted.
        chi_square = float(np.sum((residuals / uncertainty) ** 2))
        log_likelihood = float(
            -0.5 * (chi_square + np.sum(np.log(2.0 * math.pi * uncertainty**2)))
        )
        likelihood_k = k
    elif n > 0 and sse > 0:
        # Unknown common variance estimated from residuals; count that variance parameter.
        log_likelihood = float(-0.5 * n * (math.log(2.0 * math.pi * sse / n) + 1.0))
        likelihood_k = k + 1
    else:
        log_likelihood = None
        likelihood_k = k + 1
        warnings.append(
            "Information criteria are undefined for an empty or exact-zero-residual fit."
        )
    aic, aicc, bic = information_criteria(log_likelihood, likelihood_k, n, warnings)

    return MetricResult(
        values={
            "sse": finite_or_none(sse),
            "rmse": finite_or_none(rmse) if rmse is not None else None,
            "mae": finite_or_none(mae) if mae is not None else None,
            "r_squared": finite_or_none(r_squared) if r_squared is not None else None,
            "adjusted_r_squared": finite_or_none(adjusted_r_squared)
            if adjusted_r_squared is not None
            else None,
            "chi_square": finite_or_none(chi_square)
            if chi_square is not None
            else None,
            "aic": finite_or_none(aic) if aic is not None else None,
            "aicc": finite_or_none(aicc) if aicc is not None else None,
            "bic": finite_or_none(bic) if bic is not None else None,
        },
        warnings=warnings,
    )


###############################################################################
def critical_value(degrees_of_freedom: int, *, known_sigma: bool) -> float:
    """Two-sided 95% quantile; Student t only when the variance is estimated."""
    from scipy.stats import norm, t  # deferred: scipy loads on first fit

    return float(norm.ppf(0.975) if known_sigma else t.ppf(0.975, degrees_of_freedom))


###############################################################################
def pressure_factor(unit: str, pressure_basis: str) -> float:
    resolved = UnitRegistry.pressure_unit(unit)
    if pressure_basis == "relative":
        if resolved == "1":
            return 1.0
        if resolved == "%":
            return 0.01
        raise UnitConversionError(
            "Relative-pressure results can be displayed only as p/p0 or percent."
        )
    if resolved not in UnitRegistry.PRESSURE_TO_PA:
        raise UnitConversionError("A dimensional pressure display unit is required.")
    return UnitRegistry.PRESSURE_TO_PA[resolved]


###############################################################################
def parameter_unit(
    parameter: ParameterSpec,
    *,
    pressure_unit: str,
    uptake_unit: str,
    related_value: float | None = None,
) -> str:
    kind = parameter.unit_kind
    if kind == "pressure^-1":
        return f"{pressure_unit}⁻¹"
    if kind == "uptake":
        return uptake_unit
    if kind == "dimensionless":
        return "1"
    if kind == "energy^-2":
        return "mol²/J²"
    if kind == "uptake/pressure":
        return f"{uptake_unit}/{pressure_unit}"
    if kind == "pressure^-beta":
        exponent = related_value if related_value is not None else "β"
        return (
            f"{pressure_unit}^(-{exponent:g})"
            if isinstance(exponent, float)
            else f"{pressure_unit}^(-β)"
        )
    if kind == "freundlich":
        exponent = related_value if related_value is not None else "n"
        return (
            f"{uptake_unit}·{pressure_unit}^(-1/{exponent:g})"
            if isinstance(exponent, float)
            else f"{uptake_unit}·{pressure_unit}^(-1/n)"
        )
    return "1"


###############################################################################
def parameter_to_display(
    parameter: ParameterSpec,
    value: float,
    *,
    pressure_factor_value: float,
    uptake_factor_value: float,
    related_value: float | None,
) -> float:
    kind = parameter.unit_kind
    if kind == "pressure^-1":
        return value * pressure_factor_value
    if kind == "uptake":
        return value / uptake_factor_value
    if kind in {"dimensionless", "energy^-2"}:
        return value
    if kind == "uptake/pressure":
        return value * pressure_factor_value / uptake_factor_value
    if kind == "pressure^-beta":
        return value * pressure_factor_value ** float(related_value or 1.0)
    if kind == "freundlich":
        return (
            value
            * pressure_factor_value ** (1.0 / float(related_value or 1.0))
            / uptake_factor_value
        )
    return value


###############################################################################
def _exponent_index(spec: ModelSpec) -> int | None:
    names = [parameter.name for parameter in spec.parameters]
    return next((names.index(name) for name in ("n", "beta") if name in names), None)


###############################################################################
def related_exponent(spec: ModelSpec, values: np.ndarray) -> float:
    """The fitted exponent that a coefficient's unit depends on, or 1."""
    index = _exponent_index(spec)
    return 1.0 if index is None else float(values[index])


###############################################################################
def converts_through_exponent(
    parameter: ParameterSpec, pressure_factor_value: float
) -> bool:
    """Whether the display conversion itself depends on a fitted exponent."""
    return pressure_factor_value != 1.0 and parameter.unit_kind in {
        "freundlich",
        "pressure^-beta",
    }


###############################################################################
def display_standard_error(
    spec: ModelSpec,
    index: int,
    values: np.ndarray,
    covariance: np.ndarray,
    *,
    pressure_factor_value: float,
    uptake_factor_value: float,
) -> float:
    """Delta-method standard error of one parameter in display units.

    With K' = K f^(1/n) / u the gradient has a term in n as well as in K, so the
    covariance of the two enters. Scaling the canonical standard error of K alone
    ignores it, and K and n are strongly correlated.
    """
    parameter = spec.parameters[index]
    exponent_index = _exponent_index(spec)
    exponent = related_exponent(spec, values)
    unit_scale = parameter_to_display(
        parameter,
        1.0,
        pressure_factor_value=pressure_factor_value,
        uptake_factor_value=uptake_factor_value,
        related_value=exponent,
    )
    gradient = np.zeros(len(spec.parameters))
    gradient[index] = unit_scale
    if exponent_index is not None and converts_through_exponent(
        parameter, pressure_factor_value
    ):
        slope = -1.0 / exponent**2 if parameter.unit_kind == "freundlich" else 1.0
        gradient[exponent_index] = (
            float(values[index]) * unit_scale * math.log(pressure_factor_value) * slope
        )
    return math.sqrt(max(float(gradient @ covariance @ gradient), 0.0))


###############################################################################
def display_parameter_value(
    value: float | None,
    parameter: ParameterSpec,
    *,
    pressure_factor_value: float,
    uptake_factor_value: float,
    related_value: float,
) -> float | None:
    if value is None:
        return None
    return parameter_to_display(
        parameter,
        float(value),
        pressure_factor_value=pressure_factor_value,
        uptake_factor_value=uptake_factor_value,
        related_value=related_value,
    )


###############################################################################
def _fit_residual(
    parameters: np.ndarray,
    models: AdsorptionModels,
    model_name: str,
    pressure: np.ndarray,
    uptake: np.ndarray,
    temperature_k: float,
    pressure_basis: str,
    saturation_pressure_pa: float | None,
    scale: np.ndarray | float,
) -> np.ndarray:
    predicted = models.evaluate(
        model_name,
        pressure,
        parameters,
        temperature_k=temperature_k,
        pressure_basis=pressure_basis,  # type: ignore[arg-type]
        saturation_pressure_pa=saturation_pressure_pa,
    )
    return (uptake - predicted) / scale


###############################################################################
class ModelSolver:
    # -------------------------------------------------------------------------
    def __init__(self) -> None:
        self.models = AdsorptionModels()

    # -------------------------------------------------------------------------
    def initial_configuration(
        self,
        spec: ModelSpec,
        pressure: np.ndarray,
        uptake: np.ndarray,
        temperature_k: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        positive_p = pressure[pressure > 0]
        p_min = float(np.min(positive_p)) if positive_p.size else 1.0
        p_median = float(np.median(positive_p)) if positive_p.size else 1.0
        p_max = float(np.max(positive_p)) if positive_p.size else 1.0
        q_max = max(float(np.max(uptake)), np.finfo(float).eps)
        q_median = max(float(np.median(uptake)), np.finfo(float).eps)

        bounds = {item.name: (item.lower, item.upper) for item in spec.parameters}
        initial: list[float] = []
        lower: list[float] = []
        upper: list[float] = []
        for parameter in spec.parameters:
            if parameter.unit_kind == "pressure^-1":
                guess = 1.0 / p_median
                low = max(parameter.lower, 1.0 / (p_max * 1e6))
                high = min(parameter.upper, 1e3 / p_min)
                if spec.key == "temkin":
                    low = max(low, 1.0 / p_min)
                    guess = max(guess, low * 1.05)
            elif parameter.unit_kind == "uptake":
                guess = q_max * (
                    0.55
                    if "qsat" in parameter.name and spec.key == "dual_site_langmuir"
                    else 1.1
                )
                low = max(parameter.lower, q_max * 1e-8)
                high = min(parameter.upper, q_max * 100.0)
            elif parameter.unit_kind == "freundlich":
                guess = q_median / p_median
                # K = q p^(-1/n), so its plausible range follows the allowed
                # exponents, with three decades of margin for the data spread.
                with np.errstate(over="ignore", under="ignore"):
                    scales = q_median * np.float_power(
                        p_median, [-1.0 / value for value in bounds["n"]]
                    )
                low = max(parameter.lower, float(np.min(scales)) * 1e-3)
                high = min(parameter.upper, float(np.max(scales)) * 1e3)
            elif parameter.unit_kind == "energy^-2":
                span = (
                    UnitRegistry.GAS_CONSTANT_J_MOL_K
                    * temperature_k
                    * max(1.0, math.log(max(p_max / p_min, 1.0)))
                )
                guess = 1.0 / (span * span)
                low = parameter.lower
                high = min(parameter.upper, max(guess * 1e6, parameter.lower * 10))
            elif parameter.name == "beta" and spec.key == "redlich_peterson":
                low = max(parameter.lower, 0.05)
                high = min(parameter.upper, 1.0)
                guess = 0.8
            else:
                guess, low, high = 1.0, parameter.lower, parameter.upper
            if high <= low:
                # The data-scale window misses the explicit interval: never widen
                # beyond the requested bounds, search them as given instead.
                low, high = parameter.lower, parameter.upper
            initial.append(float(np.clip(guess, low, high)))
            lower.append(low)
            upper.append(high)

        starts = self._model_starts(spec, initial, p_median, q_median)
        for index, start in starts.items():
            initial[index] = float(np.clip(start, lower[index], upper[index]))
        return np.asarray(initial), np.asarray(lower), np.asarray(upper)

    # -------------------------------------------------------------------------
    @staticmethod
    def _model_starts(
        spec: ModelSpec, initial: list[float], p_median: float, q_median: float
    ) -> dict[int, float]:
        """Starting values, by parameter index, that depend on the model form."""
        if spec.key == "dual_site_langmuir":
            return {0: 10.0 / p_median, 2: 0.1 / p_median}
        if spec.key == "redlich_peterson":
            # The denominator term equals 1 at the median pressure.
            return {0: 2.0 * q_median / p_median, 1: p_median ** -initial[2]}
        return {}

    # -------------------------------------------------------------------------
    @staticmethod
    def _solve_starts(
        spec: ModelSpec,
        starts: list[np.ndarray],
        residual_arguments: tuple[Any, ...],
        *,
        bounds: tuple[np.ndarray, np.ndarray],
        optimizer: str,
        max_evaluations: int,
        stop_event: Any | None,
    ) -> list[Any]:
        """Optimize from every start; one start leaving the model's domain is skipped."""
        from scipy.optimize import least_squares  # deferred: loads on first fit

        def solve(start: np.ndarray, method: str, evaluations: int) -> Any:
            return least_squares(
                _fit_residual,
                start,
                args=residual_arguments,
                bounds=bounds,
                method=method,
                loss="linear",
                x_scale="jac",
                ftol=SOLVER_TOLERANCE,
                xtol=SOLVER_TOLERANCE,
                gtol=SOLVER_TOLERANCE,
                # The default step is absolute below 1, far larger than
                # coefficients such as a D-R beta near 1e-9 mol^2/J^2.
                diff_step=float(np.sqrt(np.finfo(np.float64).eps)),
                max_nfev=evaluations,
                callback=(
                    lambda _result: (
                        raise_if_cancelled(stop_event)
                        if stop_event is not None
                        else None
                    )
                ),
            )

        candidates = []
        start_error: ValueError | None = None
        for start in starts:
            raise_if_cancelled(stop_event)
            try:
                result = solve(start, optimizer, max_evaluations)
                # A step below xtol can also mean that the trust region collapsed in
                # a flat valley or beside a bound, and the same algorithm stalls there
                # again. Only a point the other algorithm cannot improve counts.
                method = optimizer
                while result.success and result.status == XTOL_REACHED:
                    used, cost = int(result.nfev), result.cost
                    if used >= max_evaluations:
                        result.success = False
                        break
                    method = "dogbox" if method == "trf" else "trf"
                    result = solve(result.x, method, max_evaluations - used)
                    result.nfev += used
                    if result.cost >= cost * (1.0 - COST_TOLERANCE):
                        break
                candidates.append(result)
            except ValueError as exc:
                start_error = exc
            raise_if_cancelled(stop_event)
        if not candidates:
            raise start_error or ValueError(f"{spec.name} has no usable start.")
        return candidates

    # -------------------------------------------------------------------------
    @staticmethod
    def _best_candidate(candidates: list[Any]) -> Any:
        """Lowest objective, taking a converged start over an equally good stalled one.

        A stalled start that is materially better is still returned, so the fit is
        reported as unconverged rather than as a converged worse local minimum.
        """
        best = min(candidates, key=lambda item: item.cost)
        limit = best.cost * (1.0 + COST_TOLERANCE) + np.finfo(np.float64).eps
        converged = [item for item in candidates if item.success and item.cost <= limit]
        return min(converged, key=lambda item: item.cost) if converged else best

    # -------------------------------------------------------------------------
    @staticmethod
    def _bound_warnings(
        spec: ModelSpec,
        optimal: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        *,
        pressure_basis: str,
        display_units: DisplayUnits | None,
    ) -> list[str]:
        """Flag fitted parameters that ended on a search bound.

        Bounds are quoted in the units the fitted values are displayed in.
        """
        relative = pressure_basis == "relative"
        pressure_unit = "Pa" if display_units is None else display_units.pressure
        pressure_unit = "1" if relative else pressure_unit
        uptake_unit = "mol/kg" if display_units is None else display_units.uptake
        p_factor = pressure_factor(
            pressure_unit, "relative" if relative else "absolute"
        )
        _, q_factor, _ = UnitRegistry.uptake_factor_to_mol_kg(uptake_unit, None)
        related = related_exponent(spec, optimal)
        warnings: list[str] = []
        for parameter, value, low, high in zip(
            spec.parameters, optimal, lower, upper, strict=True
        ):
            # Affinity intervals span many decades, so closeness is judged
            # relative to the bound itself, not to the interval width.
            span = max(abs(high - low), np.finfo(float).tiny)
            for side, bound in (("lower", low), ("upper", high)):
                scale = abs(bound) if bound != 0 else span
                if abs(value - bound) <= 1e-6 * scale:
                    shown = parameter_to_display(
                        parameter,
                        float(bound),
                        pressure_factor_value=p_factor,
                        uptake_factor_value=q_factor,
                        related_value=related,
                    )
                    unit = parameter_unit(
                        parameter,
                        pressure_unit=pressure_unit,
                        uptake_unit=uptake_unit,
                        related_value=related,
                    )
                    quoted = f"{shown:.6g}" if unit == "1" else f"{shown:.6g} {unit}"
                    # Temkin's affinity floor comes from the data, not the catalog.
                    if (
                        spec.key == "temkin"
                        and parameter.unit_kind == "pressure^-1"
                        and side == "lower"
                        and bound > parameter.lower
                    ):
                        quoted += (
                            ", the reciprocal of the smallest pressure, "
                            "which keeps uptake non-negative"
                        )
                    warnings.append(
                        f"Parameter '{parameter.name}' reached its {side} search "
                        f"bound ({quoted}); the estimate is constrained by "
                        "the search interval."
                    )
                    break
        return warnings

    # -------------------------------------------------------------------------
    @staticmethod
    def _covariance(
        jacobian: np.ndarray, residuals: np.ndarray, *, known_sigma: bool
    ) -> tuple[list[str], np.ndarray | None, int, float]:
        """Return warnings, the covariance or None, and the Jacobian rank and condition.

        Columns are scaled to unit length first, so rank and conditioning describe
        the identifiability of the parameters and not the units they are fitted in,
        and the SVD avoids forming JᵀJ, which would square the condition number.
        """
        norms = np.linalg.norm(jacobian, axis=0)
        norms = np.where(norms > 0, norms, 1.0)
        _, singular, basis = np.linalg.svd(jacobian / norms, full_matrices=False)
        cutoff = singular[0] * max(jacobian.shape) * np.finfo(np.float64).eps
        rank = int(np.sum(singular > cutoff))
        condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else math.inf
        if rank < jacobian.shape[1]:
            return (
                [
                    "Parameter uncertainty is unavailable because the Jacobian is rank deficient."
                ],
                None,
                rank,
                condition,
            )
        if condition > CONDITION_WARNING:
            return (
                [
                    "The fit is poorly conditioned; parameter estimates may not be identifiable."
                ],
                None,
                rank,
                condition,
            )
        covariance = (basis.T / singular**2) @ basis / np.outer(norms, norms)
        if not known_sigma:
            dof = jacobian.shape[0] - jacobian.shape[1]
            covariance = covariance * float(np.sum(residuals**2)) / dof
        return [], covariance, rank, condition

    # -------------------------------------------------------------------------
    def fit(
        self,
        *,
        spec: ModelSpec,
        pressure: np.ndarray,
        uptake: np.ndarray,
        uncertainty: np.ndarray | None,
        temperature_k: float,
        pressure_basis: str,
        saturation_pressure_pa: float | None,
        optimizer: str,
        max_evaluations: int,
        weighting: str = "unweighted",
        display_units: DisplayUnits | None = None,
        stop_event: Any | None = None,
    ) -> FitComputation:
        raise_if_cancelled(stop_event)
        parameter_count = len(spec.parameters)
        if pressure.size <= parameter_count:
            return self.failure(
                spec,
                pressure,
                f"{spec.name} has {parameter_count} fitted parameters but only "
                f"{pressure.size} observations; n must be greater than k.",
            )
        largest_uptake = float(np.max(uptake))
        if largest_uptake <= 0:
            return self.failure(
                spec, pressure, "All uptake values are zero; there is nothing to fit."
            )

        try:
            initial, lower, upper = self.initial_configuration(
                spec, pressure, uptake, temperature_k
            )
            if (
                np.any(lower >= upper)
                or np.any(initial < lower)
                or np.any(initial > upper)
            ):
                raise ValueError(
                    f"{spec.name} parameter bounds or initial values are invalid."
                )

            sigma = (
                uncertainty
                if uncertainty is not None
                and uncertainty.size == pressure.size
                and np.all(np.isfinite(uncertainty))
                and np.all(uncertainty > 0)
                else None
            )
            if weighting == "inverse_sigma" and sigma is None:
                raise ValueError(
                    "Inverse-sigma weighting requires a complete positive uncertainty series."
                )
            # Uncertainties shape the objective only when weighting is requested.
            fit_sigma = sigma if weighting == "inverse_sigma" else None
            # The optimizer's gradient tolerance is absolute. A dimensionless
            # objective keeps convergence independent of the uptake magnitude; a
            # constant scale leaves the least-squares optimum unchanged.
            scale = fit_sigma if fit_sigma is not None else largest_uptake

            starts = [initial]
            if parameter_count >= 3 or spec.key == "dubinin_radushkevich":
                starts.extend(
                    [
                        np.clip(initial * 0.5, lower, upper),
                        np.clip(initial * 2.0, lower, upper),
                    ]
                )
            candidates = self._solve_starts(
                spec,
                starts,
                (
                    self.models,
                    spec.key,
                    pressure,
                    uptake,
                    temperature_k,
                    pressure_basis,
                    saturation_pressure_pa,
                    scale,
                ),
                bounds=(lower, upper),
                optimizer=optimizer,
                max_evaluations=max_evaluations,
                stop_event=stop_event,
            )
            result = self._best_candidate(candidates)
            predicted = self.models.evaluate(
                spec.key,
                pressure,
                result.x,
                temperature_k=temperature_k,
                pressure_basis=pressure_basis,  # type: ignore[arg-type]
                saturation_pressure_pa=saturation_pressure_pa,
            )

            if not result.success:
                return self.failure(
                    spec,
                    pressure,
                    f"The fit did not converge within {max_evaluations} iterations. "
                    "Raise the maximum iterations, or use a model with fewer "
                    "parameters: these data may not determine all of them.",
                    function_evaluations=int(result.nfev),
                )
            optimal = np.asarray(result.x, dtype=np.float64)
            jacobian = np.asarray(result.jac, dtype=np.float64)
            if spec.key == "dual_site_langmuir" and optimal[0] < optimal[2]:
                # Site 1 is always reported as the higher-affinity site.
                order = np.array([2, 3, 0, 1])
                optimal, jacobian = optimal[order], jacobian[:, order]
                lower, upper = lower[order], upper[order]
            warnings, covariance, rank, condition = self._covariance(
                jacobian,
                np.asarray(result.fun, dtype=np.float64),
                known_sigma=fit_sigma is not None,
            )
            standard_errors = ci_low = ci_high = None
            if covariance is not None:
                standard_errors = np.sqrt(np.diag(covariance))
                half_width = standard_errors * critical_value(
                    pressure.size - parameter_count, known_sigma=fit_sigma is not None
                )
                ci_low, ci_high = optimal - half_width, optimal + half_width
            warnings.extend(
                self._bound_warnings(
                    spec,
                    optimal,
                    lower,
                    upper,
                    pressure_basis=pressure_basis,
                    display_units=display_units,
                )
            )

            metrics = compute_metrics(
                uptake,
                predicted,
                parameter_count,
                uncertainty=sigma,
                weighting=weighting,
            )
            curve_pressure = self.curve_grid(pressure, spec)
            curve_uptake = self.models.evaluate(
                spec.key,
                curve_pressure,
                optimal,
                temperature_k=temperature_k,
                pressure_basis=pressure_basis,  # type: ignore[arg-type]
                saturation_pressure_pa=saturation_pressure_pa,
            )
            warnings.extend(metrics.warnings)
            status = "warning" if warnings else "success"
            return FitComputation(
                spec=spec,
                status=status,
                message=str(result.message),
                parameters=optimal,
                covariance=covariance,
                standard_errors=standard_errors,
                ci95_low=ci_low,
                ci95_high=ci_high,
                lower_bounds=lower,
                upper_bounds=upper,
                metrics=metrics,
                predicted=predicted,
                curve_pressure=curve_pressure,
                curve_uptake=curve_uptake,
                function_evaluations=int(result.nfev),
                jacobian_rank=rank,
                condition_number=finite_or_none(condition),
                warnings=warnings,
            )
        except (ValueError, UnitConversionError, FloatingPointError) as exc:
            return self.failure(spec, pressure, str(exc))

    # -------------------------------------------------------------------------
    @staticmethod
    def curve_grid(pressure: np.ndarray, spec: ModelSpec) -> np.ndarray:
        """Pressures within the measured range that draw well on linear and log axes."""
        maximum = float(np.max(pressure))
        positive = pressure[pressure > 0]
        start = float(np.min(pressure))
        if start == 0 and positive.size and spec.key in {"freundlich", "temkin"}:
            start = float(np.min(positive))
        if maximum == start:
            return np.asarray([start])
        half = CURVE_POINT_COUNT // 2
        return np.union1d(
            np.linspace(start, maximum, half),
            np.geomspace(float(np.min(positive)), maximum, half),
        )

    # -------------------------------------------------------------------------
    @staticmethod
    def failure(
        spec: ModelSpec,
        pressure: np.ndarray,
        message: str,
        *,
        function_evaluations: int | None = None,
    ) -> FitComputation:
        return FitComputation(
            spec=spec,
            status="failed",
            message=message,
            parameters=None,
            covariance=None,
            standard_errors=None,
            ci95_low=None,
            ci95_high=None,
            lower_bounds=None,
            upper_bounds=None,
            metrics=MetricResult(
                values={
                    key: None
                    for key in (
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
                }
            ),
            predicted=np.asarray([], dtype=np.float64),
            curve_pressure=np.asarray([], dtype=np.float64),
            curve_uptake=np.asarray([], dtype=np.float64),
            function_evaluations=function_evaluations,
            jacobian_rank=None,
            condition_number=None,
            warnings=[message],
        )


###############################################################################
class FittingPipeline:
    # -------------------------------------------------------------------------
    def __init__(self) -> None:
        self.solver = ModelSolver()

    # -------------------------------------------------------------------------
    @staticmethod
    def input_hash(series: dict[str, Any]) -> str:
        payload = {
            key: series[key]
            for key in (
                "dataset_id",
                "isotherm_id",
                "adsorbate_id",
                "observation_ids",
                "pressure",
                "uptake",
                "temperature_k",
                "pressure_basis",
                "saturation_pressure_pa",
                "uptake_stddev",
            )
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    # -------------------------------------------------------------------------
    def run(
        self,
        series: dict[str, Any],
        request: ExperimentFitRequest,
        *,
        stop_event: Any | None = None,
    ) -> list[FitComputation]:
        raise_if_cancelled(stop_event)
        pressure = np.asarray(series["pressure"], dtype=np.float64)
        uptake = np.asarray(series["uptake"], dtype=np.float64)
        if pressure.ndim != 1 or uptake.ndim != 1 or pressure.size != uptake.size:
            raise ValueError(
                "Canonical pressure and uptake arrays must be aligned one-dimensional arrays of equal length."
            )
        if pressure.size < 2:
            raise ValueError("At least two observations are required for fitting.")
        if np.any(~np.isfinite(pressure)) or np.any(pressure < 0):
            raise ValueError(
                "Canonical pressure values must be finite and non-negative."
            )
        if np.any(~np.isfinite(uptake)) or np.any(uptake < 0):
            raise ValueError("Canonical uptake values must be finite and non-negative.")
        uncertainty_values = series.get("uptake_stddev") or []
        uncertainty = (
            np.asarray(uncertainty_values, dtype=np.float64)
            if uncertainty_values
            and all(value is not None for value in uncertainty_values)
            else None
        )

        resolved_specs: list[ModelSpec] = []
        seen: set[str] = set()
        for model in request.models:
            spec = self.solver.models.get_spec(model)
            if spec.key not in seen:
                seen.add(spec.key)
                resolved_specs.append(
                    with_bounds(spec, request.model_bounds.get(spec.key, {}))
                )
        computations = []
        for spec in resolved_specs:
            raise_if_cancelled(stop_event)
            computations.append(
                self.solver.fit(
                    spec=spec,
                    pressure=pressure,
                    uptake=uptake,
                    uncertainty=uncertainty,
                    temperature_k=float(series["temperature_k"]),
                    pressure_basis=series["pressure_basis"],
                    saturation_pressure_pa=series.get("saturation_pressure_pa"),
                    optimizer=request.optimizer,
                    max_evaluations=request.max_evaluations,
                    weighting=request.weighting,
                    display_units=request.display_units,
                    stop_event=stop_event,
                )
            )
        return computations

    # -------------------------------------------------------------------------
    def catalog(
        self,
        *,
        enabled: dict[str, bool],
        bounds: dict[str, dict[str, ParameterBounds]],
    ) -> list[ModelDefinition]:
        """Describe every model with its effective canonical-unit default bounds."""
        definitions: list[ModelDefinition] = []
        for key in self.solver.models.model_names:
            model = self.solver.models.get_spec(key)
            stored = bounds.get(model.key, {})
            definitions.append(
                ModelDefinition(
                    key=model.key,
                    name=model.name,
                    equation_latex=model.equation_latex,
                    assumptions=model.assumptions,
                    pressure_requirement=model.pressure_requirement,
                    requires_temperature=model.requires_temperature,
                    reference=model.reference,
                    enabled=enabled.get(model.key, True),
                    parameters=[
                        ModelParameterDefinition(
                            name=parameter.name,
                            label=parameter.label,
                            lower=stored[parameter.name].lower
                            if parameter.name in stored
                            else parameter.lower,
                            upper=stored[parameter.name].upper
                            if parameter.name in stored
                            else parameter.upper,
                            canonical_lower=parameter.lower,
                            canonical_upper=parameter.upper,
                            unit=parameter_unit(
                                parameter,
                                pressure_unit="Pa",
                                uptake_unit="mol/kg",
                                related_value=1.0,
                            ),
                            customized=parameter.name in stored,
                        )
                        for parameter in model.parameters
                    ],
                )
            )
        return definitions


###############################################################################
def with_bounds(spec: ModelSpec, bounds: dict[str, ParameterBounds]) -> ModelSpec:
    """Return the spec with its canonical search bounds replaced by ``bounds``."""
    if not bounds:
        return spec
    return replace(
        spec,
        parameters=tuple(
            replace(
                parameter,
                lower=bounds[parameter.name].lower,
                upper=bounds[parameter.name].upper,
            )
            if parameter.name in bounds
            else parameter
            for parameter in spec.parameters
        ),
    )
