# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""BET surface area from one adsorption isotherm.

Criteria follow IUPAC (Thommes et al., Pure Appl. Chem. 87, 2015, 1051-1069,
DOI 10.1515/pac-2014-1117); the automatic range follows BETSI (Osterrieth et al.,
Adv. Mater. 2022, 2201502, DOI 10.1002/adma.202201502). See
`assets/docs/architecture/bet_analysis.md`.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from server.common.units import UnitRegistry, normalize_token
from server.domain.bet import (
    BetAdsorbate,
    BetConfiguration,
    BetCriterion,
    BetCurve,
    BetEstimate,
    BetMetrics,
    BetPoint,
    BetRangeSearch,
    BetRegression,
    BetResult,
    BetVerdict,
)
from server.services.modeling.fitting import compute_metrics, critical_value

BET_METHOD_VERSION = "1.0"
# Avogadro constant (exact, SI) times 1 nm2 in m2, per mol/kg expressed per gram.
AREA_FACTOR = 6.02214076e23 * 1e-18 * 1e-3
MINIMUM_MANUAL_POINTS = 3
PREFERRED_POINTS = 10
FALLBACK_POINTS = 5
MINIMUM_R_SQUARED = 0.995
MONOLAYER_TOLERANCE = 0.20
MINIMUM_C = 2.0
LOW_C, HIGH_C = 50.0, 150.0
AREA_SPREAD_CAUTION = 0.10
TEMPERATURE_TOLERANCE_K = 2.0
# BET theory puts the uptake at p/p0 = 0.4 near 1.7 monolayers; an isotherm that
# has barely passed one monolayer there is on a micropore (Type I) plateau.
PLATEAU_PRESSURE = 0.4
PLATEAU_RATIO = 1.25
INTERPOLATION_POINTS = 10_000
CURVE_POINT_COUNT = 100

_IUPAC = "IUPAC 2015 (10.1515/pac-2014-1117)"
_NO_AGREED_VALUE = "Published values disagree; enter the one you want to use."

# Critical temperatures: NIST Chemistry WebBook, rounded to 0.1 K.
BET_ADSORBATES: dict[str, BetAdsorbate] = {
    item.key: item
    for item in (
        BetAdsorbate(
            key="nitrogen",
            name="Nitrogen (N₂)",
            aliases=("n2", "nitrogen", "dinitrogen"),
            cross_section_nm2=0.162,
            temperature_k=77.35,
            critical_temperature_k=126.2,
            source=f"{_IUPAC}, 77 K",
        ),
        BetAdsorbate(
            key="argon",
            name="Argon (Ar)",
            aliases=("ar", "argon"),
            cross_section_nm2=0.142,
            temperature_k=87.3,
            critical_temperature_k=150.7,
            source=f"{_IUPAC}, 87 K",
        ),
        BetAdsorbate(
            key="krypton",
            name="Krypton (Kr)",
            aliases=("kr", "krypton"),
            cross_section_nm2=0.202,
            temperature_k=77.35,
            critical_temperature_k=209.5,
            source="Customary value, 77 K, for the supercooled-liquid p₀",
        ),
        BetAdsorbate(
            key="carbon_dioxide",
            name="Carbon dioxide (CO₂)",
            aliases=("co2", "carbon dioxide"),
            cross_section_nm2=None,
            temperature_k=None,
            critical_temperature_k=304.1,
            source=_NO_AGREED_VALUE,
        ),
        BetAdsorbate(
            key="xenon",
            name="Xenon (Xe)",
            aliases=("xe", "xenon"),
            cross_section_nm2=None,
            temperature_k=None,
            critical_temperature_k=289.7,
            source=_NO_AGREED_VALUE,
        ),
        BetAdsorbate(
            key="other",
            name="Other gas",
            aliases=(),
            cross_section_nm2=None,
            temperature_k=None,
            critical_temperature_k=None,
            source="Enter the value for your gas and temperature.",
        ),
    )
}


###############################################################################
@dataclass(frozen=True)
class _Conditions:
    """Resolved experimental inputs of one analysis."""

    adsorbate: BetAdsorbate
    cross_section_nm2: float
    temperature_k: float
    critical_temperature_k: float | None
    saturation_pressure_pa: float | None
    uptake_unit: str
    # mol/kg per display unit of uptake.
    uptake_factor: float

    # -------------------------------------------------------------------------
    @property
    def area_per_uptake(self) -> float:
        """m2/g per display unit of monolayer capacity."""
        return AREA_FACTOR * self.cross_section_nm2 * self.uptake_factor


###############################################################################
@dataclass(frozen=True)
class _Isotherm:
    """Usable points, ascending in relative pressure, with both BET transforms."""

    x: np.ndarray
    uptake: np.ndarray
    transform: np.ndarray
    rouquerol: np.ndarray
    # Number of leading points over which n(1 - x) keeps rising.
    rising_count: int
    grid_x: np.ndarray
    grid_uptake: np.ndarray

    # -------------------------------------------------------------------------
    def pressure_at(self, uptake: Any) -> Any:
        """Lowest relative pressure at which the isotherm reaches `uptake`."""
        return np.interp(
            uptake, self.grid_uptake, self.grid_x, left=np.nan, right=np.nan
        )


###############################################################################
@dataclass(frozen=True)
class _Search:
    window: tuple[int, int] | None
    report: BetRangeSearch
    blocked_by: str | None


###############################################################################
def adsorbate_for(name: str) -> BetAdsorbate:
    """Match a recorded gas name to its reference properties, else 'other'."""
    token = normalize_token(name)
    for adsorbate in BET_ADSORBATES.values():
        if token in adsorbate.aliases:
            return adsorbate
    return BET_ADSORBATES["other"]


###############################################################################
def analyze_bet(series: dict[str, Any], configuration: BetConfiguration) -> BetResult:
    """Run one BET analysis on a `DatasetRepository.fitting_series` payload."""
    conditions = _resolve_conditions(series, configuration)
    x = np.asarray(series["pressure"], dtype=np.float64)
    if series["pressure_basis"] != "relative":
        x = x / conditions.saturation_pressure_pa
    uptake = np.asarray(series["uptake"], dtype=np.float64) / conditions.uptake_factor
    reasons = [_exclusion_reason(*pair) for pair in zip(x, uptake, strict=True)]
    usable = np.array([reason is None for reason in reasons], dtype=bool)
    if int(usable.sum()) < MINIMUM_MANUAL_POINTS:
        raise ValueError(
            f"A BET analysis needs at least {MINIMUM_MANUAL_POINTS} points with a "
            f"relative pressure between 0 and 1 and a positive uptake; this "
            f"experiment has {int(usable.sum())}."
        )
    isotherm = _prepare(x[usable], uptake[usable])
    search = _search_ranges(isotherm, conditions)
    window = (
        search.window
        if configuration.selection == "automatic"
        else _manual_window(isotherm, configuration)
    )

    notes = _notes(series, reasons)
    cautions: list[str] = []
    regression: BetRegression | None = None
    if window is None:
        criteria = [_blocked_criterion(isotherm, search)]
    else:
        regression = _regress(isotherm, window, conditions)
        criteria = _criteria(isotherm, window, regression)
        cautions = _regression_cautions(isotherm, window, regression, search.report)
    criteria.append(_temperature_criterion(conditions))
    cautions.extend(_condition_cautions(series, conditions))

    verdict: BetVerdict = "valid"
    if not all(item.passed for item in criteria):
        verdict = "invalid"
    elif cautions:
        verdict = "caution"
    area = regression.surface_area_m2_g if regression is not None else None
    return BetResult(
        method_version=BET_METHOD_VERSION,
        verdict=verdict,
        summary=_summary(verdict, criteria),
        surface_area_m2_g=area if verdict != "invalid" else None,
        regression=regression,
        criteria=criteria,
        cautions=cautions,
        notes=notes,
        adsorbate=conditions.adsorbate.key,
        adsorbate_name=conditions.adsorbate.name,
        cross_section_nm2=conditions.cross_section_nm2,
        cross_section_source=(
            conditions.adsorbate.source
            if conditions.cross_section_nm2 == conditions.adsorbate.cross_section_nm2
            else "Entered by the user"
        ),
        temperature_k=conditions.temperature_k,
        saturation_pressure_pa=conditions.saturation_pressure_pa,
        uptake_unit=conditions.uptake_unit,
        bet_transform_unit=f"1/({conditions.uptake_unit})",
        rising_limit=float(isotherm.x[isotherm.rising_count - 1]),
        search=search.report,
        points=_points(x, uptake, reasons, regression, conditions),
        curve=_curve(regression),
    )


###############################################################################
def _resolve_conditions(
    series: dict[str, Any], configuration: BetConfiguration
) -> _Conditions:
    adsorbate = (
        BET_ADSORBATES[configuration.adsorbate]
        if configuration.adsorbate is not None
        else adsorbate_for(series["adsorbate"])
    )
    cross_section = configuration.cross_section_nm2 or adsorbate.cross_section_nm2
    if cross_section is None:
        raise ValueError(
            f"Enter the molecular cross-sectional area for {series['adsorbate']}: "
            "there is no agreed reference value to use by default."
        )
    unit, factor, _ = UnitRegistry.uptake_factor_to_mol_kg(
        configuration.uptake_unit, series.get("adsorbate_molar_mass_g_mol")
    )
    saturation_pressure = series["saturation_pressure_pa"]
    if configuration.saturation_pressure is not None:
        if series["pressure_basis"] == "relative":
            raise ValueError(
                "This experiment is already in relative pressure, so a saturation "
                "pressure does not apply."
            )
        saturation_pressure = UnitRegistry.convert_pressure(
            configuration.saturation_pressure,
            configuration.saturation_pressure_unit,
            "absolute",
        ).canonical_value
    if series["pressure_basis"] != "relative" and not saturation_pressure:
        raise ValueError(
            "This experiment is in absolute pressure and has no saturation pressure. "
            "Enter p₀ at the measuring temperature to calculate p/p₀."
        )
    return _Conditions(
        adsorbate=adsorbate,
        cross_section_nm2=cross_section,
        temperature_k=float(series["temperature_k"]),
        # The recorded gas decides, so another choice cannot skip this check.
        critical_temperature_k=(
            adsorbate_for(series["adsorbate"]).critical_temperature_k
            or adsorbate.critical_temperature_k
        ),
        saturation_pressure_pa=saturation_pressure or None,
        uptake_unit=unit,
        uptake_factor=factor,
    )


###############################################################################
def _exclusion_reason(x: float, uptake: float) -> str | None:
    if x <= 0:
        return "Relative pressure is zero."
    if x >= 1:
        return "Pressure is at or above the saturation pressure."
    if uptake <= 0:
        return "Uptake is not positive."
    return None


###############################################################################
def _prepare(x: np.ndarray, uptake: np.ndarray) -> _Isotherm:
    from scipy.interpolate import PchipInterpolator  # deferred: scipy loads on demand

    rouquerol = uptake * (1.0 - x)
    drops = np.flatnonzero(np.diff(rouquerol) <= 0)
    grid_x = np.linspace(x[0], x[-1], INTERPOLATION_POINTS)
    # A running maximum keeps the inverse single-valued where noisy uptake dips.
    grid_uptake = np.maximum.accumulate(PchipInterpolator(x, uptake)(grid_x))
    return _Isotherm(
        x=x,
        uptake=uptake,
        transform=x / rouquerol,
        rouquerol=rouquerol,
        rising_count=int(drops[0]) + 1 if drops.size else x.size,
        grid_x=grid_x,
        grid_uptake=grid_uptake,
    )


###############################################################################
def _manual_window(
    isotherm: _Isotherm, configuration: BetConfiguration
) -> tuple[int, int]:
    inside = np.flatnonzero(
        (isotherm.x >= configuration.minimum_relative_pressure)
        & (isotherm.x <= configuration.maximum_relative_pressure)
    )
    if inside.size < MINIMUM_MANUAL_POINTS:
        raise ValueError(
            f"The selected range holds {inside.size} usable points; at least "
            f"{MINIMUM_MANUAL_POINTS} are needed."
        )
    return int(inside[0]), int(inside[-1])


###############################################################################
def _search_ranges(isotherm: _Isotherm, conditions: _Conditions) -> _Search:
    search = _search_with(isotherm, conditions, PREFERRED_POINTS)
    if search.window is None:
        return _search_with(isotherm, conditions, FALLBACK_POINTS)
    return search


###############################################################################
def _window_statistics(
    isotherm: _Isotherm, minimum_points: int
) -> Iterator[tuple[int, np.ndarray, dict[str, np.ndarray]]]:
    """Regress every range of rising n(1 - x), one start point at a time.

    Running sums from each start make the whole search quadratic in time but only
    linear in memory. Shifting to the first point keeps the sums well conditioned.
    """
    count = isotherm.rising_count
    for start in range(count - minimum_points + 1):
        x, y = isotherm.x[start:count], isotherm.transform[start:count]
        dx, dy = x - x[0], y - y[0]
        size = np.arange(1, x.size + 1)
        sum_x, sum_y = np.cumsum(dx), np.cumsum(dy)
        sxx = np.cumsum(dx * dx) - sum_x**2 / size
        syy = np.cumsum(dy * dy) - sum_y**2 / size
        sxy = np.cumsum(dx * dy) - sum_x * sum_y / size
        keep = slice(minimum_points - 1, None)
        slope = sxy[keep] / sxx[keep]
        with np.errstate(divide="ignore", invalid="ignore"):
            r_squared = sxy[keep] ** 2 / (sxx[keep] * syy[keep])
        intercept = (
            y[0] + sum_y[keep] / size[keep] - slope * (x[0] + sum_x[keep] / size[keep])
        )
        falling = np.flatnonzero(np.diff(y) <= 0)
        rising_end = int(falling[0]) if falling.size else y.size - 1
        ends = np.arange(start + minimum_points - 1, count)
        yield (
            start,
            ends,
            {
                "slope": slope,
                "intercept": intercept,
                "r_squared": r_squared,
                "transform_rises": ends - start <= rising_end,
            },
        )


###############################################################################
def _search_with(
    isotherm: _Isotherm, conditions: _Conditions, minimum_points: int
) -> _Search:
    """BETSI rule: of the valid ranges ending highest, the most self-consistent one."""
    stages = dict.fromkeys(("c_constant", "linearity", "monolayer", "agreement"), 0)
    evaluated = valid_count = 0
    best: tuple[int, float, int] | None = None
    capacities: list[float] = []
    for start, ends, fit in _window_statistics(isotherm, minimum_points):
        evaluated += ends.size
        total, intercept = fit["slope"] + fit["intercept"], fit["intercept"]
        with np.errstate(divide="ignore", invalid="ignore"):
            capacity = 1.0 / total
            c_constant = total / intercept
            read = isotherm.pressure_at(capacity)
            mismatch = np.abs(read - 1.0 / (np.sqrt(np.abs(c_constant)) + 1.0)) / read
        passing = (intercept > 0) & (total > 0) & (c_constant >= MINIMUM_C)
        for stage, condition in (
            ("c_constant", True),
            (
                "linearity",
                fit["transform_rises"] & (fit["r_squared"] >= MINIMUM_R_SQUARED),
            ),
            (
                "monolayer",
                (capacity >= isotherm.uptake[start])
                & (capacity <= isotherm.uptake[ends]),
            ),
            ("agreement", mismatch < MONOLAYER_TOLERANCE),
        ):
            passing = passing & condition
            stages[stage] += int(np.count_nonzero(passing))
        chosen = np.flatnonzero(passing)
        if not chosen.size:
            continue
        valid_count += chosen.size
        capacities += [float(capacity[chosen].min()), float(capacity[chosen].max())]
        last = int(chosen[-1])
        candidate = (-int(ends[last]), float(mismatch[last]), start)
        best = candidate if best is None else min(best, candidate)
    scale = conditions.area_per_uptake
    blocked_by = next((key for key, survivors in stages.items() if not survivors), None)
    return _Search(
        window=(best[2], -best[0]) if best is not None else None,
        report=BetRangeSearch(
            evaluated_range_count=evaluated,
            valid_range_count=valid_count,
            minimum_points=minimum_points,
            area_min_m2_g=min(capacities) * scale if capacities else None,
            area_max_m2_g=max(capacities) * scale if capacities else None,
        ),
        blocked_by=blocked_by if evaluated else "rising",
    )


###############################################################################
def _estimate(value: float, standard_error: float, half_width: float) -> BetEstimate:
    if not math.isfinite(standard_error):
        return BetEstimate(value=value)
    return BetEstimate(
        value=value,
        standard_error=standard_error,
        ci95_low=value - half_width,
        ci95_high=value + half_width,
    )


###############################################################################
def _metrics(observed: np.ndarray, predicted: np.ndarray) -> BetMetrics:
    values = compute_metrics(observed, predicted, 2).values
    return BetMetrics(**{key: values[key] for key in BetMetrics.model_fields})


###############################################################################
def _regress(
    isotherm: _Isotherm, window: tuple[int, int], conditions: _Conditions
) -> BetRegression:
    used = slice(window[0], window[1] + 1)
    x, y, uptake = isotherm.x[used], isotherm.transform[used], isotherm.uptake[used]
    centered = x - x.mean()
    sxx = float(centered @ centered)
    slope = float(centered @ (y - y.mean())) / sxx
    intercept = float(y.mean() - slope * x.mean())
    predicted = intercept + slope * x
    # Ordinary least squares with an estimated variance.
    variance = float(np.sum((y - predicted) ** 2)) / (x.size - 2)
    var_slope = variance / sxx
    var_intercept = variance * (1.0 / x.size + x.mean() ** 2 / sxx)
    covariance = -x.mean() * var_slope
    quantile = critical_value(x.size - 2, known_sigma=False)

    def estimate(value: float, d_slope: float, d_intercept: float) -> BetEstimate:
        """First-order propagation of the slope and intercept covariance."""
        error = math.sqrt(
            max(
                d_slope**2 * var_slope
                + d_intercept**2 * var_intercept
                + 2.0 * d_slope * d_intercept * covariance,
                0.0,
            )
        )
        return _estimate(value, error, quantile * error)

    intercept_estimate = estimate(intercept, 0.0, 1.0)
    capacity = c_constant = area = uptake_metrics = None
    read = expected = None
    total = slope + intercept
    if total != 0:
        value = 1.0 / total
        capacity = estimate(value, -(value**2), -(value**2))
        scale = conditions.area_per_uptake
        area = estimate(value * scale, -(value**2) * scale, -(value**2) * scale)
        found = float(isotherm.pressure_at(value))
        read = found if math.isfinite(found) else None
    if intercept != 0:
        value = total / intercept
        c_constant = estimate(value, 1.0 / intercept, -slope / intercept**2)
        if intercept_estimate.ci95_low <= 0 <= intercept_estimate.ci95_high:
            # The interval of C is unbounded when the intercept may be zero.
            c_constant = BetEstimate(value=value)
        if value > 0:
            expected = 1.0 / (math.sqrt(value) + 1.0)
    if np.all(predicted > 0):
        uptake_metrics = _metrics(uptake, x / (predicted * (1.0 - x)))
    return BetRegression(
        minimum_relative_pressure=float(x[0]),
        maximum_relative_pressure=float(x[-1]),
        point_count=int(x.size),
        slope=estimate(slope, 1.0, 0.0),
        intercept=intercept_estimate,
        monolayer_capacity=capacity,
        c_constant=c_constant,
        surface_area_m2_g=area,
        monolayer_relative_pressure=read,
        expected_monolayer_relative_pressure=expected,
        linear_metrics=_metrics(y, predicted),
        uptake_metrics=uptake_metrics,
    )


###############################################################################
CRITERION_LABELS = {
    "rising": "n(1 − p/p₀) rises throughout the range",
    "c_constant": "The BET constant C is positive and at least 2",
    "linearity": f"The BET plot is linear (R² ≥ {MINIMUM_R_SQUARED})",
    "monolayer": "The monolayer capacity lies within the range",
    "agreement": "The monolayer pressure agrees with 1/(√C + 1) within 20%",
    "temperature": "The temperature is below the critical temperature",
}


###############################################################################
def _shown(value: float) -> str:
    """Four significant digits, without an exponent for ordinary magnitudes."""
    return f"{float(f'{value:.4g}'):g}"


###############################################################################
def _criterion(key: str, passed: bool, detail: str) -> BetCriterion:
    return BetCriterion(
        key=key, label=CRITERION_LABELS[key], passed=passed, detail=detail
    )


###############################################################################
def _blocked_criterion(isotherm: _Isotherm, search: _Search) -> BetCriterion:
    """Explain which criterion left the automatic selection without a range."""
    key = search.blocked_by or "rising"
    if key == "rising":
        return _criterion(
            key,
            False,
            f"It rises over only {isotherm.rising_count} points before its first "
            f"decrease; at least {FALLBACK_POINTS} are needed.",
        )
    return _criterion(
        key,
        False,
        f"None of the {search.report.evaluated_range_count} ranges tested meets "
        "this together with the criteria before it.",
    )


###############################################################################
def _criteria(
    isotherm: _Isotherm, window: tuple[int, int], regression: BetRegression
) -> list[BetCriterion]:
    first, last = window
    drops = np.flatnonzero(np.diff(isotherm.rouquerol[first : last + 1]) <= 0)
    capacity = (
        regression.monolayer_capacity.value if regression.monolayer_capacity else None
    )
    c_constant = regression.c_constant.value if regression.c_constant else None
    read = regression.monolayer_relative_pressure
    expected = regression.expected_monolayer_relative_pressure
    low, high = float(isotherm.uptake[first]), float(isotherm.uptake[last])
    mismatch = (
        abs(read - expected) / read
        if read is not None and expected is not None
        else None
    )
    return [
        _criterion(
            "c_constant",
            c_constant is not None
            and capacity is not None
            and capacity > 0
            and c_constant >= MINIMUM_C,
            "C cannot be calculated because the intercept is zero."
            if c_constant is None
            else f"C = {_shown(c_constant)}."
            + (
                " The BET method does not apply below 2."
                if c_constant < MINIMUM_C
                else ""
            ),
        ),
        _criterion(
            "rising",
            not drops.size,
            "It rises over every point used."
            if not drops.size
            else f"It decreases after p/p₀ = {isotherm.x[first + int(drops[0])]:.4g}.",
        ),
        _criterion(
            "monolayer",
            capacity is not None and low <= capacity <= high,
            "The monolayer capacity cannot be calculated."
            if capacity is None
            else f"It is {_shown(capacity)}; the uptake in the range runs from "
            f"{_shown(low)} to {_shown(high)}.",
        ),
        _criterion(
            "agreement",
            mismatch is not None and mismatch < MONOLAYER_TOLERANCE,
            "The two pressures cannot be compared for this fit."
            if mismatch is None
            else f"Read from the isotherm: {read:.4g}. Expected from C: "
            f"{expected:.4g}. Difference: {mismatch:.1%}.",
        ),
    ]


###############################################################################
def _temperature_criterion(conditions: _Conditions) -> BetCriterion:
    critical = conditions.critical_temperature_k
    if critical is None:
        return _criterion(
            "temperature", True, "Not checked: the critical temperature is not known."
        )
    return _criterion(
        "temperature",
        conditions.temperature_k < critical,
        f"Measured at {conditions.temperature_k:g} K; the critical temperature is "
        f"{critical:g} K. Above it there is no saturation pressure.",
    )


###############################################################################
def _c_constant_cautions(c_constant: BetEstimate | None) -> list[str]:
    cautions: list[str] = []
    if c_constant is None:
        return cautions
    if MINIMUM_C <= c_constant.value < LOW_C:
        cautions.append(
            f"C is below {LOW_C:g}: monolayer and multilayer adsorption overlap, so "
            "the monolayer capacity is uncertain."
        )
    if c_constant.value > HIGH_C:
        cautions.append(
            f"C is above {HIGH_C:g}: this points to high-energy sites or narrow "
            "micropores, so treat the result as an apparent surface area."
        )
    if c_constant.ci95_low is None:
        cautions.append(
            "The intercept cannot be told apart from zero, so C has no upper limit."
        )
    return cautions


###############################################################################
def _regression_cautions(
    isotherm: _Isotherm,
    window: tuple[int, int],
    regression: BetRegression,
    search: BetRangeSearch,
) -> list[str]:
    cautions = _c_constant_cautions(regression.c_constant)
    if regression.point_count < PREFERRED_POINTS:
        cautions.append(
            f"The fit uses {regression.point_count} points; at least "
            f"{PREFERRED_POINTS} are recommended."
        )
    r_squared = regression.linear_metrics.r_squared
    if r_squared is None or r_squared < MINIMUM_R_SQUARED:
        cautions.append(f"R² of the BET plot is below {MINIMUM_R_SQUARED}.")
    if window[1] >= isotherm.rising_count and window[0] >= isotherm.rising_count - 1:
        cautions.append(
            "n(1 − p/p₀) already decreases below this range, so the range may lie "
            "beyond the monolayer region."
        )
    if regression.monolayer_capacity is not None and isotherm.x[-1] >= PLATEAU_PRESSURE:
        plateau = float(np.interp(PLATEAU_PRESSURE, isotherm.x, isotherm.uptake))
        if 0 < plateau < PLATEAU_RATIO * regression.monolayer_capacity.value:
            cautions.append(
                "The isotherm levels off near the monolayer capacity (Type I), which "
                "is typical of micropore filling: treat the result as an apparent "
                "surface area."
            )
    area = regression.surface_area_m2_g
    if area is not None and area.value > 0 and search.area_min_m2_g is not None:
        low = min(search.area_min_m2_g, area.value)
        high = max(search.area_max_m2_g, area.value)
        if (high - low) / area.value > AREA_SPREAD_CAUTION:
            cautions.append(
                f"The result depends on the range: ranges that pass every criterion "
                f"give {_shown(low)} to {_shown(high)} m²/g."
            )
    return cautions


###############################################################################
def _condition_cautions(series: dict[str, Any], conditions: _Conditions) -> list[str]:
    adsorbate = conditions.adsorbate
    cautions: list[str] = []
    recorded = adsorbate_for(series["adsorbate"])
    if recorded.key != adsorbate.key:
        cautions.append(
            f"The experiment records {series['adsorbate']}, but the analysis uses "
            f"{adsorbate.name}."
        )
    if adsorbate.cross_section_nm2 is None:
        cautions.append(
            "There is no agreed cross-sectional area for this gas; the surface area "
            "scales directly with the value entered."
        )
    elif conditions.cross_section_nm2 != adsorbate.cross_section_nm2:
        cautions.append(
            f"The cross-sectional area is {conditions.cross_section_nm2:g} nm², not "
            f"the reference {adsorbate.cross_section_nm2:g} nm²."
        )
    if adsorbate.key == "krypton":
        cautions.append(
            "Published krypton cross-sectional areas range from 0.17 to 0.23 nm²; "
            "report the value and the p₀ used."
        )
    if (
        adsorbate.temperature_k is not None
        and abs(conditions.temperature_k - adsorbate.temperature_k)
        > TEMPERATURE_TOLERANCE_K
    ):
        cautions.append(
            f"The cross-sectional area applies at {adsorbate.temperature_k:g} K, but "
            f"the isotherm was measured at {conditions.temperature_k:g} K."
        )
    if conditions.critical_temperature_k is None:
        cautions.append(
            "The critical temperature of this gas is not known, so check that the "
            "measurement was made below it."
        )
    return cautions


###############################################################################
def _notes(series: dict[str, Any], reasons: list[str | None]) -> list[str]:
    notes = [
        "Confidence intervals describe the scatter around the fitted line only. They "
        "leave out the choice of range and the cross-sectional area, which for "
        "nitrogen alone may be off by about 20% on some surfaces."
    ]
    excluded = [reason for reason in reasons if reason is not None]
    for reason in dict.fromkeys(excluded):
        count = excluded.count(reason)
        notes.append(f"{count} point{'s' if count > 1 else ''} left out. {reason}")
    return notes


###############################################################################
def _summary(verdict: BetVerdict, criteria: list[BetCriterion]) -> str:
    if verdict == "valid":
        return "The analysis meets every criterion."
    if verdict == "caution":
        return "The analysis meets every criterion, but read the cautions first."
    failed = "; ".join(item.label for item in criteria if not item.passed)
    return f"No surface area can be reported. Not met: {failed}."


###############################################################################
def _points(
    x: np.ndarray,
    uptake: np.ndarray,
    reasons: list[str | None],
    regression: BetRegression | None,
    conditions: _Conditions,
) -> list[BetPoint]:
    points: list[BetPoint] = []
    for pressure, loading, reason in zip(
        x.tolist(), uptake.tolist(), reasons, strict=True
    ):
        usable = reason is None
        rouquerol = loading * (1.0 - pressure) if usable else None
        transform = pressure / rouquerol if rouquerol else None
        point = BetPoint(
            relative_pressure=pressure,
            pressure_pa=pressure * conditions.saturation_pressure_pa
            if conditions.saturation_pressure_pa
            else None,
            uptake=loading,
            bet_transform=transform,
            rouquerol_transform=rouquerol,
            used_in_fit=usable
            and regression is not None
            and regression.minimum_relative_pressure
            <= pressure
            <= regression.maximum_relative_pressure,
            excluded_reason=reason,
        )
        if point.used_in_fit:
            fitted = regression.intercept.value + regression.slope.value * pressure
            point.fitted_bet_transform = fitted
            point.bet_transform_residual = transform - fitted
            if fitted > 0:
                point.fitted_uptake = pressure / (fitted * (1.0 - pressure))
                point.uptake_residual = loading - point.fitted_uptake
        points.append(point)
    return points


###############################################################################
def _curve(regression: BetRegression | None) -> BetCurve | None:
    """BET isotherm over the fitted range; None when the line is not positive there."""
    if regression is None:
        return None
    x = np.linspace(
        regression.minimum_relative_pressure,
        regression.maximum_relative_pressure,
        CURVE_POINT_COUNT,
    )
    line = regression.intercept.value + regression.slope.value * x
    if np.any(line <= 0):
        return None
    return BetCurve(
        relative_pressure=x.tolist(), uptake=(x / (line * (1.0 - x))).tolist()
    )
