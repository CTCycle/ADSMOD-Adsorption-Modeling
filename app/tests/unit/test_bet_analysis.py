# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.stats import linregress, t

from server.common.units import UnitRegistry
from server.domain.bet import BetConfiguration
from server.services.modeling.bet import BET_ADSORBATES, adsorbate_for, analyze_bet

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
AVOGADRO = 6.02214076e23

# Areas in m2/g from Table 1 of Osterrieth et al. 2022 (10.1002/adma.202201502).
BETSI_AREAS = {
    "Al fumarate": 1007,
    "DMOF-1": 1924,
    "HKUST-1": 1556,
    "MCM-41": 1001,
    "MIL-100": 2199,
    "MIL-101": 2446,
    "MOF-5": 3255,
    "Mg-MOF-74": 1010,
    "NU-1000": 2068,
    "NU-1102": 4931,
    "NU-1104": 5684,
    "NU-1105": 3635,
    "PCN-777": 2079,
    "TPB-DMTP-COF": 2875,
    "UiO-66": 1145,
    "UiO-66-NH2": 1424,
    "ZIF-8": 1709,
    "Zeolite-13X": 833,
}
# Areas asserted by the pyGAPS test suite, which allows 10% around them.
PYGAPS_AREAS = {
    "MCM-41": 350,
    "NaY": 700,
    "SiO2": 200,
    "Takeda 5A": 1075,
    "UiO-66(Zr)": 1250,
}


def _series(x, uptake, **overrides):
    return {
        "adsorbate": "N2",
        "adsorbate_molar_mass_g_mol": 28.0134,
        "temperature_k": 77.35,
        "pressure_basis": "relative",
        "saturation_pressure_pa": None,
        "pressure": [float(value) for value in x],
        "uptake": [float(value) for value in uptake],
    } | overrides


def _bet(x, capacity, c_constant):
    return capacity * c_constant * x / ((1 - x) * (1 + (c_constant - 1) * x))


def _manual(low, high, **options):
    return BetConfiguration(
        selection="manual",
        minimum_relative_pressure=low,
        maximum_relative_pressure=high,
        **options,
    )


def _betsi_series(name):
    with (FIXTURES / "betsi" / f"{name}.csv").open(encoding="utf-8-sig") as handle:
        rows = [row for row in list(csv.reader(handle))[1:] if row and row[0].strip()]
    points: dict[float, float] = {}
    for x, uptake in rows:
        points.setdefault(float(x), float(uptake) / UnitRegistry.STP_MOLAR_VOLUME_L_MOL)
    pressures = sorted(points)
    return _series(pressures, [points[x] for x in pressures])


###############################################################################
@pytest.mark.parametrize(("name", "expected"), BETSI_AREAS.items())
def test_automatic_range_reproduces_published_betsi_areas(name, expected) -> None:
    result = analyze_bet(_betsi_series(name), BetConfiguration())

    assert result.verdict != "invalid"
    assert result.surface_area_m2_g.value == pytest.approx(expected, rel=0.01)


###############################################################################
@pytest.mark.parametrize(("name", "expected"), PYGAPS_AREAS.items())
def test_automatic_range_agrees_with_pygaps_reference_areas(name, expected) -> None:
    path = FIXTURES / "pygaps" / f"{name} N2 77K.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    rows = sorted(
        (row["pressure"], row["loading"])
        for row in document["isotherm_data"]
        if "branch" not in row
    )
    absolute = document["pressure_mode"] == "absolute"
    series = _series(
        [pressure * (1e5 if absolute else 1.0) for pressure, _ in rows],
        [uptake for _, uptake in rows],
        pressure_basis="absolute" if absolute else "relative",
        # N2 boils at 77.355 K under one standard atmosphere.
        saturation_pressure_pa=101325.0 if absolute else None,
    )

    area = analyze_bet(series, BetConfiguration()).surface_area_m2_g

    assert area.value == pytest.approx(expected, rel=0.10)


###############################################################################
@pytest.mark.parametrize(
    ("gas", "temperature", "sigma"),
    [("N2", 77.35, 0.162), ("Argon", 87.3, 0.142), ("Kr", 77.35, 0.202)],
)
@pytest.mark.parametrize("saturation_pressure", [None, 101325.0])
@pytest.mark.parametrize("unit", ["mmol/g", "cm3(STP)/g", "mg/g"])
def test_known_parameters_are_recovered(
    gas, temperature, sigma, saturation_pressure, unit
) -> None:
    x = np.linspace(0.01, 0.35, 25)
    capacity, c_constant, molar_mass = 4.2, 110.0, 40.0
    series = _series(
        x if saturation_pressure is None else x * saturation_pressure,
        _bet(x, capacity, c_constant),
        adsorbate=gas,
        adsorbate_molar_mass_g_mol=molar_mass,
        temperature_k=temperature,
        pressure_basis="relative" if saturation_pressure is None else "absolute",
        saturation_pressure_pa=saturation_pressure,
    )

    result = analyze_bet(series, BetConfiguration(uptake_unit=unit))

    regression = result.regression
    expected_area = capacity * 1e-3 * AVOGADRO * sigma * 1e-18
    assert result.surface_area_m2_g.value == pytest.approx(expected_area, rel=1e-9)
    assert regression.c_constant.value == pytest.approx(c_constant, rel=1e-8)
    assert UnitRegistry.convert_uptake(
        regression.monolayer_capacity.value, unit, molar_mass
    ).canonical_value == pytest.approx(capacity, rel=1e-9)
    assert result.verdict == ("caution" if gas == "Kr" else "valid")


###############################################################################
def test_saturation_pressure_entered_by_the_user_replaces_the_stored_one() -> None:
    x = np.linspace(0.01, 0.3, 20)
    series = _series(
        x * 95_000.0,
        _bet(x, 3.0, 100.0),
        pressure_basis="absolute",
        saturation_pressure_pa=101325.0,
    )
    configuration = BetConfiguration(
        saturation_pressure=0.95, saturation_pressure_unit="bar"
    )

    result = analyze_bet(series, configuration)

    assert result.saturation_pressure_pa == pytest.approx(95_000.0)
    assert result.regression.monolayer_capacity.value == pytest.approx(3.0, rel=1e-9)


###############################################################################
def test_regression_and_intervals_match_scipy_and_exact_propagation() -> None:
    x = np.linspace(0.05, 0.3, 14)
    noise = np.random.default_rng(3).normal(0, 0.004, x.size)
    uptake = _bet(x, 5.0, 90.0) * (1 + noise)
    y = x / (uptake * (1 - x))
    reference = linregress(x, y)

    result = analyze_bet(_series(x, uptake), _manual(0.05, 0.3)).regression

    assert result.point_count == x.size
    assert result.slope.value == pytest.approx(reference.slope, rel=1e-10)
    assert result.intercept.value == pytest.approx(reference.intercept, rel=1e-9)
    assert result.slope.standard_error == pytest.approx(reference.stderr, rel=1e-9)
    assert result.intercept.standard_error == pytest.approx(
        reference.intercept_stderr, rel=1e-9
    )
    assert result.linear_metrics.r_squared == pytest.approx(
        reference.rvalue**2, rel=1e-10
    )
    half_width = t.ppf(0.975, x.size - 2) * result.monolayer_capacity.standard_error
    assert result.monolayer_capacity.ci95_high == pytest.approx(
        result.monolayer_capacity.value + half_width
    )


###############################################################################
def test_reported_standard_errors_match_a_monte_carlo_run() -> None:
    x = np.linspace(0.05, 0.3, 14)
    capacity, c_constant, sigma = 5.0, 90.0, 2e-4
    line = x / (_bet(x, capacity, c_constant) * (1 - x))
    generator = np.random.default_rng(11)
    estimates, variances = [], []
    for _ in range(2000):
        # Homoscedastic noise on the BET plot is what least squares assumes.
        y = line + generator.normal(0, sigma, x.size)
        result = analyze_bet(_series(x, x / (y * (1 - x))), _manual(0.05, 0.3))
        found = result.regression
        estimates.append((found.monolayer_capacity.value, found.c_constant.value))
        variances.append(
            (
                found.monolayer_capacity.standard_error**2,
                found.c_constant.standard_error**2,
            )
        )

    observed = np.std(estimates, axis=0, ddof=1)
    reported = np.sqrt(np.mean(variances, axis=0))
    assert reported == pytest.approx(observed, rel=0.08)


###############################################################################
def test_high_r_squared_does_not_make_a_physically_invalid_fit_reliable() -> None:
    # Weak adsorption (C = 1.5, Type III): the BET plot is a perfect straight line.
    x = np.linspace(0.05, 0.3, 15)
    series = _series(x, _bet(x, 5.0, 1.5))

    manual = analyze_bet(series, _manual(0.05, 0.3))
    automatic = analyze_bet(series, BetConfiguration())

    assert manual.regression.linear_metrics.r_squared > 0.999999
    assert manual.verdict == "invalid"
    assert manual.surface_area_m2_g is None
    assert manual.regression.surface_area_m2_g is not None
    assert automatic.verdict == "invalid"
    assert automatic.regression is None
    assert [item.key for item in automatic.criteria if not item.passed] == [
        "c_constant"
    ]


###############################################################################
def test_negative_intercept_is_invalid_despite_high_r_squared() -> None:
    x = np.linspace(0.1, 0.3, 12)
    transform = -0.004 + 0.25 * x
    result = analyze_bet(_series(x, x / (transform * (1 - x))), _manual(0.1, 0.3))

    assert result.regression.linear_metrics.r_squared > 0.999
    assert result.regression.c_constant.value < 0
    assert result.verdict == "invalid"
    assert result.surface_area_m2_g is None


###############################################################################
def test_conventional_range_is_rejected_beyond_the_rouquerol_limit() -> None:
    # On microporous HKUST-1 the customary 0.05-0.30 range still looks linear, but
    # n(1 - x) already falls there and the area comes out about 20% too low.
    result = analyze_bet(_betsi_series("HKUST-1"), _manual(0.05, 0.3))

    failed = {item.key for item in result.criteria if not item.passed}
    assert result.regression.linear_metrics.r_squared > 0.995
    assert result.regression.surface_area_m2_g.value < 0.85 * BETSI_AREAS["HKUST-1"]
    assert "rising" in failed
    assert result.verdict == "invalid"


###############################################################################
@pytest.mark.parametrize("affinity", [10.0, 50.0, 200.0, 1000.0])
def test_langmuir_isotherm_is_never_reported_as_valid(affinity) -> None:
    x = np.linspace(0.005, 0.95, 60)
    uptake = 5.0 * affinity * x / (1 + affinity * x)

    assert analyze_bet(_series(x, uptake), BetConfiguration()).verdict != "valid"


###############################################################################
def test_supercritical_measurement_is_invalid() -> None:
    x = np.linspace(0.01, 0.35, 25)
    result = analyze_bet(
        _series(x, _bet(x, 4.0, 100.0), temperature_k=298.15), BetConfiguration()
    )

    assert [item.key for item in result.criteria if not item.passed] == ["temperature"]
    assert result.surface_area_m2_g is None


###############################################################################
def test_points_without_a_physical_transform_are_left_out_and_listed() -> None:
    x = np.concatenate([[0.0], np.linspace(0.01, 0.35, 25), [1.0, 1.02]])
    uptake = np.concatenate([[0.0], _bet(x[1:-2], 4.0, 100.0), [30.0, 31.0]])

    result = analyze_bet(_series(x, uptake), BetConfiguration())

    excluded = [point for point in result.points if point.excluded_reason]
    assert len(result.points) == x.size
    assert [point.relative_pressure for point in excluded] == [0.0, 1.0, 1.02]
    assert all(point.bet_transform is None for point in excluded)
    assert not any(point.used_in_fit for point in excluded)
    assert any("2 points left out" in note for note in result.notes)
    assert result.regression.monolayer_capacity.value == pytest.approx(4.0)


###############################################################################
def test_noisy_non_monotonic_isotherm_is_never_reported_as_valid() -> None:
    x = np.linspace(0.02, 0.4, 30)
    for seed in range(25):
        noise = np.random.default_rng(seed).normal(0, 0.15, x.size)
        uptake = np.abs(_bet(x, 4.0, 100.0) * (1 + noise))
        result = analyze_bet(_series(x, uptake), BetConfiguration())
        assert result.verdict != "valid"


###############################################################################
def test_short_isotherm_falls_back_to_five_points_with_a_caution() -> None:
    x = np.linspace(0.05, 0.3, 6)
    result = analyze_bet(_series(x, _bet(x, 4.0, 100.0)), BetConfiguration())

    assert result.search.minimum_points == 5
    assert result.verdict == "caution"
    assert any("at least 10 are recommended" in text for text in result.cautions)


###############################################################################
def test_points_carry_the_fit_shown_in_the_plots() -> None:
    result = analyze_bet(_betsi_series("MCM-41"), BetConfiguration())
    used = [point for point in result.points if point.used_in_fit]

    assert len(used) == result.regression.point_count
    residuals = [point.bet_transform_residual for point in used]
    assert math.fsum(value**2 for value in residuals) == pytest.approx(
        result.regression.linear_metrics.sse
    )
    assert math.fsum(point.uptake_residual**2 for point in used) == pytest.approx(
        result.regression.uptake_metrics.sse
    )
    # The BET curve passes through the uptake reconstructed at its end points.
    assert result.curve.uptake[0] == pytest.approx(used[0].fitted_uptake)
    assert result.curve.uptake[-1] == pytest.approx(used[-1].fitted_uptake)


###############################################################################
@pytest.mark.parametrize(
    ("overrides", "options", "message"),
    [
        ({"pressure_basis": "absolute"}, {}, "no saturation pressure"),
        ({}, {"saturation_pressure": 1.0}, "already in relative pressure"),
        ({"adsorbate": "CO2"}, {}, "cross-sectional area"),
        ({"adsorbate": "propane"}, {}, "cross-sectional area"),
        ({"uptake": [0.0] * 20}, {}, "at least 3 points"),
    ],
)
def test_missing_inputs_are_reported_and_never_guessed(
    overrides, options, message
) -> None:
    x = np.linspace(0.01, 0.35, 20)
    with pytest.raises(ValueError, match=message):
        analyze_bet(
            _series(x, _bet(x, 4.0, 100.0)) | overrides, BetConfiguration(**options)
        )


###############################################################################
def test_manual_range_needs_three_points_and_ordered_limits() -> None:
    x = np.linspace(0.01, 0.35, 20)
    with pytest.raises(ValueError, match="holds 1 usable points"):
        analyze_bet(_series(x, _bet(x, 4.0, 100.0)), _manual(0.05, 0.07))
    with pytest.raises(ValidationError, match="below the maximum"):
        _manual(0.3, 0.1)
    with pytest.raises(ValidationError, match="needs a minimum and a maximum"):
        BetConfiguration(selection="manual", minimum_relative_pressure=0.1)


###############################################################################
def test_cross_section_scales_the_area_and_is_flagged_when_not_the_reference() -> None:
    x = np.linspace(0.01, 0.35, 25)
    series = _series(x, _bet(x, 4.0, 100.0))
    reference = analyze_bet(series, BetConfiguration())
    changed = analyze_bet(series, BetConfiguration(cross_section_nm2=0.135))

    assert changed.surface_area_m2_g.value == pytest.approx(
        reference.surface_area_m2_g.value * 0.135 / 0.162
    )
    assert reference.verdict == "valid"
    assert changed.verdict == "caution"
    assert changed.cross_section_source == "Entered by the user"


###############################################################################
def test_recorded_gas_names_resolve_to_reference_properties() -> None:
    assert adsorbate_for("Nitrogen").key == "nitrogen"
    assert adsorbate_for(" CO2 ").key == "carbon_dioxide"
    assert adsorbate_for("methane").key == "other"
    assert all(
        (item.cross_section_nm2 is None) == (item.temperature_k is None)
        for item in BET_ADSORBATES.values()
    )
