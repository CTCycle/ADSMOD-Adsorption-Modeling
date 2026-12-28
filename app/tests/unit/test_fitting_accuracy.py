# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

import numpy as np
import pytest

from server.domain.fitting import DisplayUnits, ParameterBounds
from server.services.modeling.fitting import (
    FittingPipeline,
    ModelSolver,
    compute_metrics,
    display_standard_error,
    parameter_to_display,
    related_exponent,
    with_bounds,
)
from server.services.modeling.models import MODEL_SPECS, langmuir

PRESSURE_PA = np.array([2e2, 1e3, 5e3, 2e4, 6e4, 1.5e5, 4e5, 1e6])


def _fit(
    spec, pressure, uptake, *, sigma=None, weighting="unweighted", basis="absolute"
):
    return ModelSolver().fit(
        spec=spec,
        pressure=pressure,
        uptake=uptake,
        uncertainty=sigma,
        temperature_k=298.15,
        pressure_basis=basis,
        saturation_pressure_pa=None,
        optimizer="trf",
        max_evaluations=2000,
        weighting=weighting,
    )


###############################################################################
def test_weighting_mode_controls_objective_not_uncertainty_availability() -> None:
    # Heterogeneous misfit with strongly heterogeneous sigma separates the objectives.
    uptake = langmuir(PRESSURE_PA, 2e-5, 4.0) * np.array(
        [1.15, 0.9, 1.1, 0.95, 1.2, 0.85, 1.0, 1.1]
    )
    sigma = np.array([0.01, 0.02, 0.05, 0.1, 0.4, 0.8, 1.5, 3.0])
    spec = MODEL_SPECS["langmuir"]

    unweighted = _fit(spec, PRESSURE_PA, uptake, sigma=sigma)
    unweighted_no_sigma = _fit(spec, PRESSURE_PA, uptake)
    weighted = _fit(spec, PRESSURE_PA, uptake, sigma=sigma, weighting="inverse_sigma")

    np.testing.assert_allclose(
        unweighted.parameters, unweighted_no_sigma.parameters, rtol=1e-4
    )
    assert not np.allclose(unweighted.parameters, weighted.parameters, rtol=1e-3)
    assert unweighted.metrics.values["sse"] < weighted.metrics.values["sse"]
    assert (
        weighted.metrics.values["chi_square"] < unweighted.metrics.values["chi_square"]
    )


###############################################################################
def test_explicit_bounds_are_never_widened() -> None:
    spec = with_bounds(
        MODEL_SPECS["langmuir"], {"k": ParameterBounds(lower=0.1, upper=0.2)}
    )
    pressure = np.array([1.0, 10.0, 100.0, 1000.0])

    _, lower, upper = ModelSolver().initial_configuration(
        spec, pressure, np.array([0.5, 1.0, 1.5, 2.0]), 298.15
    )

    assert lower[0] >= 0.1 and upper[0] <= 0.2


###############################################################################
def test_default_bounds_recover_high_affinity_on_relative_pressure() -> None:
    relative = np.array([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 0.9])
    uptake = langmuir(relative, 100.0, 3.0)

    result = _fit(MODEL_SPECS["langmuir"], relative, uptake, basis="relative")

    assert result.parameters is not None
    np.testing.assert_allclose(result.parameters, [100.0, 3.0], rtol=1e-3)


###############################################################################
def test_input_hash_covers_uncertainty_and_species() -> None:
    series = {
        "dataset_id": 1,
        "isotherm_id": 1,
        "adsorbate_id": 1,
        "observation_ids": [1, 2],
        "pressure": [1.0, 2.0],
        "uptake": [1.0, 2.0],
        "uptake_stddev": [0.1, 0.1],
        "temperature_k": 298.15,
        "pressure_basis": "absolute",
        "saturation_pressure_pa": None,
    }
    base = FittingPipeline.input_hash(series)

    assert FittingPipeline.input_hash({**series, "uptake_stddev": [0.1, 0.2]}) != base
    assert FittingPipeline.input_hash({**series, "adsorbate_id": 2}) != base


###############################################################################
def test_parameter_on_bound_is_reported() -> None:
    spec = with_bounds(
        MODEL_SPECS["langmuir"], {"qsat": ParameterBounds(lower=0.1, upper=1.0)}
    )
    uptake = langmuir(PRESSURE_PA, 2e-5, 4.0)

    result = _fit(spec, PRESSURE_PA, uptake)

    assert any("qsat" in warning and "bound" in warning for warning in result.warnings)


###############################################################################
def test_interior_affinity_far_above_a_decades_wide_bound_is_not_flagged() -> None:
    # k = 0.15 bar^-1 sits many decades above its ~1e-12 lower bound.
    uptake = langmuir(PRESSURE_PA, 2e-5, 1.5e-6)

    result = _fit(MODEL_SPECS["langmuir"], PRESSURE_PA, uptake)

    assert not any("bound" in warning for warning in result.warnings)


###############################################################################
def test_temkin_warning_states_the_effective_data_derived_bound() -> None:
    # Temkin affinity is raised to 1/p_min, a bound the model catalog never shows.
    pressure = np.array([2e2, 1e3, 5e3, 2e4, 6e4, 1.5e5, 4e5, 1e6])
    uptake = 0.4 * np.log1p(1e-6 * pressure) + 0.05

    result = _fit(MODEL_SPECS["temkin"], pressure, uptake)
    shown = ModelSolver().fit(
        spec=MODEL_SPECS["temkin"],
        pressure=pressure,
        uptake=uptake,
        uncertainty=None,
        temperature_k=298.15,
        pressure_basis="absolute",
        saturation_pressure_pa=None,
        optimizer="trf",
        max_evaluations=2000,
        display_units=DisplayUnits(pressure="bar", uptake="mmol/g"),
    )

    for fit, quoted in (
        (result, f"({1 / pressure.min():.6g} Pa⁻¹, the reciprocal"),
        (shown, f"({1e5 / pressure.min():.6g} bar⁻¹, the reciprocal"),
    ):
        assert any(quoted in warning for warning in fit.warnings), fit.warnings


###############################################################################
@pytest.mark.parametrize("optimizer", ["trf", "dogbox"])
@pytest.mark.parametrize(
    ("key", "true"),
    [
        # Coefficients far below 1 in canonical units (Pa, J/mol).
        ("dubinin_radushkevich", [6.0, 5e-9]),
        ("redlich_peterson", [1e-4, 3e-5, 0.9]),
    ],
)
def test_small_coefficients_are_recovered(
    key: str, true: list[float], optimizer: str
) -> None:
    pressure = np.geomspace(1e3, 1e6, 18)
    saturation = 2e6
    uptake = ModelSolver().models.evaluate(
        key,
        pressure,
        np.array(true),
        temperature_k=298.15,
        pressure_basis="absolute",
        saturation_pressure_pa=saturation,
    )
    # A deterministic 1% misfit keeps the covariance meaningful.
    uptake = uptake * (1 + 0.01 * np.cos(np.arange(pressure.size)))

    fit = ModelSolver().fit(
        spec=MODEL_SPECS[key],
        pressure=pressure,
        uptake=uptake,
        uncertainty=None,
        temperature_k=298.15,
        pressure_basis="absolute",
        saturation_pressure_pa=saturation,
        optimizer=optimizer,
        max_evaluations=10_000,
    )

    assert fit.status == "success"
    np.testing.assert_allclose(fit.parameters, true, rtol=0.1)
    if key == "dubinin_radushkevich":
        # Analytic Jacobian of q = qsat * exp(-beta * eps^2).
        qsat, beta = fit.parameters
        energy = (8.31446261815324 * 298.15 * np.log(saturation / pressure)) ** 2
        shape = np.exp(-beta * energy)
        jacobian = np.column_stack([shape, -qsat * energy * shape])
        variance = np.sum((uptake - qsat * shape) ** 2) / (pressure.size - 2)
        scale = np.array([qsat, beta])
        scaled = jacobian * scale
        expected = scale * np.sqrt(np.diag(np.linalg.inv(scaled.T @ scaled)) * variance)
        np.testing.assert_allclose(fit.standard_errors, expected, rtol=1e-3)


###############################################################################
# Reference parameters per model in canonical units (Pa, mol/kg, J/mol) and the
# exponent of the uptake scale carried by each parameter.
GROUND_TRUTH = {
    "langmuir": ([2e-5, 4.0], [0, 1]),
    "sips": ([2e-5, 4.0, 0.7], [0, 1, 0]),
    "freundlich": ([0.01, 2.5], [1, 0]),
    "temkin": ([2e-3, 0.6], [0, 1]),
    "toth": ([3e-5, 4.0, 0.6], [0, 1, 0]),
    "dubinin_radushkevich": ([6.0, 5e-9], [1, 0]),
    "dual_site_langmuir": ([2e-4, 1.5, 2e-6, 3.0], [0, 1, 0, 1]),
    "redlich_peterson": ([1e-4, 3e-5, 0.9], [1, 0, 0]),
    "jovanovic": ([1e-5, 4.0], [0, 1]),
}


@pytest.mark.parametrize("optimizer", ["trf", "dogbox"])
@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e3])
@pytest.mark.parametrize("key", list(GROUND_TRUTH))
def test_known_parameters_are_recovered_at_any_uptake_scale(
    key: str, scale: float, optimizer: str
) -> None:
    # The optimizer's gradient tolerance is absolute, so an unscaled objective
    # stops early on small uptakes and still reports convergence.
    values, exponents = GROUND_TRUTH[key]
    true = np.array(values) * np.power(scale, exponents)
    pressure = np.geomspace(1e3, 1e6, 20)
    options = {
        "temperature_k": 298.15,
        "pressure_basis": "absolute",
        "saturation_pressure_pa": 2e6,
    }
    uptake = ModelSolver().models.evaluate(key, pressure, true, **options)

    fit = ModelSolver().fit(
        spec=MODEL_SPECS[key],
        pressure=pressure,
        uptake=uptake,
        uncertainty=None,
        optimizer=optimizer,
        max_evaluations=2000,
        **options,
    )

    assert fit.parameters is not None, fit.message
    np.testing.assert_allclose(fit.parameters, true, rtol=1e-5)


###############################################################################
@pytest.mark.parametrize(("k", "n"), [(0.667, 9.0), (0.465, 8.0), (0.798, 9.9)])
def test_freundlich_coefficient_window_covers_the_allowed_exponents(
    k: float, n: float
) -> None:
    pressure = np.linspace(1e7, 3e7, 12)

    fit = _fit(MODEL_SPECS["freundlich"], pressure, k * pressure ** (1 / n))

    assert not any("bound" in warning for warning in fit.warnings), fit.warnings
    np.testing.assert_allclose(fit.parameters, [k, n], rtol=1e-4)


###############################################################################
def test_temkin_tolerates_rounding_at_its_affinity_floor() -> None:
    # (1/p) * p rounds just below 1 for some pressures, making B ln(Kp) < 0.
    pressure = next(p for p in np.linspace(100.0, 200.0, 1001) if (1.0 / p) * p < 1.0)

    def evaluate(affinity: float) -> np.ndarray:
        return ModelSolver().models.evaluate(
            "temkin",
            np.array([pressure, 1e5]),
            [affinity, 0.5],
            temperature_k=298.15,
            pressure_basis="absolute",
            saturation_pressure_pa=None,
        )

    assert evaluate(1.0 / pressure)[0] == 0.0
    with pytest.raises(ValueError, match="negative uptake"):
        evaluate(0.99 / pressure)


###############################################################################
def test_one_failing_start_does_not_fail_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scipy.optimize

    solve = scipy.optimize.least_squares
    calls: list[int] = []

    def fail_first(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("Residuals are not finite in the initial point.")
        return solve(*args, **kwargs)

    monkeypatch.setattr(scipy.optimize, "least_squares", fail_first)
    uptake = 4.0 * (3e-5 * PRESSURE_PA) / (1.0 + 3e-5 * PRESSURE_PA)

    fit = _fit(MODEL_SPECS["toth"], PRESSURE_PA, uptake)

    assert fit.parameters is not None, fit.message
    np.testing.assert_allclose(fit.parameters, [3e-5, 4.0, 1.0], rtol=1e-4)


###############################################################################
def test_converged_start_is_used_when_an_equal_start_ran_out_of_evaluations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scipy.optimize

    solve = scipy.optimize.least_squares
    calls: list[int] = []

    def stall_first(*args, **kwargs):  # type: ignore[no-untyped-def]
        result = solve(*args, **kwargs)
        calls.append(1)
        if len(calls) == 1:
            # Marginally the lowest objective, but unconverged.
            result.success, result.message = False, "Maximum evaluations reached."
        else:
            result.x = result.x * (1 + 1e-7)
        return result

    monkeypatch.setattr(scipy.optimize, "least_squares", stall_first)
    uptake = langmuir(PRESSURE_PA, 3e-5, 4.0) * (1 + 0.01 * np.cos(np.arange(8)))

    assert _fit(MODEL_SPECS["toth"], PRESSURE_PA, uptake).status != "failed"


###############################################################################
def test_undetermined_model_is_never_a_converged_worse_fit() -> None:
    # Experiment B of sample_adsorption.csv: a single step cannot determine two
    # sites. Rounding decides whether a start gets stuck in the flat valley, so the
    # pressures are perturbed far below measurement precision to cover the outcomes.
    pressure = np.array([196.0, 225.0, 254.0, 283.0, 305.0, 327.0, 414.0])
    uptake = np.array([125.0, 223.0, 445.0, 589.0, 662.0, 669.0, 860.0])
    one_site = _fit(MODEL_SPECS["langmuir"], pressure, uptake).metrics.values["sse"]
    rng = np.random.default_rng(1)

    for _ in range(4):
        result = _fit(
            MODEL_SPECS["dual_site_langmuir"],
            pressure * (1 + 1e-13 * rng.standard_normal(pressure.size)),
            uptake,
        )
        if result.status == "failed":
            assert "did not converge within 2000 iterations" in result.message
        else:
            # The one-site model is a special case, so two sites cannot fit worse.
            assert result.metrics.values["sse"] <= one_site * (1 + 1e-3)


###############################################################################
def test_a_step_size_stop_is_confirmed_by_the_other_algorithm(monkeypatch) -> None:
    import scipy.optimize

    real, methods = scipy.optimize.least_squares, []

    def collapse_first(*args, **kwargs):
        methods.append(kwargs["method"])
        if len(methods) == 1:
            result = real(*args, **{**kwargs, "max_nfev": 1})
            result.success, result.status = True, 3
            return result
        return real(*args, **kwargs)

    monkeypatch.setattr(scipy.optimize, "least_squares", collapse_first)

    result = _fit(
        MODEL_SPECS["langmuir"], PRESSURE_PA, langmuir(PRESSURE_PA, 3e-5, 4.0)
    )

    assert methods[:2] == ["trf", "dogbox"]
    np.testing.assert_allclose(result.parameters, [3e-5, 4.0], rtol=1e-6)


###############################################################################
@pytest.mark.parametrize("weighting", ["unweighted", "inverse_sigma"])
@pytest.mark.parametrize("with_zeros", [False, True])
def test_metrics_match_an_independent_reference(
    weighting: str, with_zeros: bool
) -> None:
    from scipy.stats import norm

    rng = np.random.default_rng(5)
    observed = np.sort(rng.uniform(0.2, 5.0, 12))
    if with_zeros:
        observed[:2] = 0.0
    predicted = observed + rng.normal(0, 0.1, observed.size)
    sigma = rng.uniform(0.05, 0.2, observed.size)
    n, k = observed.size, 3

    values = compute_metrics(
        observed, predicted, k, uncertainty=sigma, weighting=weighting
    ).values

    residual = observed - predicted
    if weighting == "inverse_sigma":
        likelihood, count = norm.logpdf(residual, scale=sigma).sum(), k
    else:
        spread = np.sqrt(np.mean(residual**2))
        likelihood, count = norm.logpdf(residual, scale=spread).sum(), k + 1
    r_squared = 1 - np.sum(residual**2) / (n * np.var(observed))
    expected = {
        "sse": residual @ residual,
        "rmse": np.linalg.norm(residual) / np.sqrt(n),
        "mae": np.abs(residual).mean(),
        "r_squared": r_squared,
        "adjusted_r_squared": 1 - (1 - r_squared) * (n - 1) / (n - k - 1),
        "chi_square": np.sum((residual / sigma) ** 2),
        "aic": 2 * count - 2 * likelihood,
        "aicc": 2 * count - 2 * likelihood + 2 * count * (count + 1) / (n - count - 1),
        "bic": count * np.log(n) - 2 * likelihood,
    }
    assert values == pytest.approx(expected, rel=1e-10)


###############################################################################
def test_constant_uptake_has_no_r_squared() -> None:
    # The mean of these identical values rounds, leaving a tiny non-zero variance.
    observed = np.full(7, 0.7)
    assert np.sum((observed - observed.mean()) ** 2) > 0

    result = compute_metrics(observed, observed + 0.01, 2)

    assert result.values["r_squared"] is None
    assert result.values["adjusted_r_squared"] is None
    assert result.values["rmse"] == pytest.approx(0.01)
    assert not any("degrees of freedom" in warning for warning in result.warnings)


###############################################################################
def test_small_real_variation_keeps_its_r_squared() -> None:
    observed = 5.0 + 1e-6 * np.arange(8)

    assert compute_metrics(observed, observed, 2).values["r_squared"] == 1.0


###############################################################################
def test_all_zero_uptake_is_a_failed_fit() -> None:
    fit = _fit(MODEL_SPECS["langmuir"], PRESSURE_PA, np.zeros(PRESSURE_PA.size))

    assert fit.status == "failed"
    assert "zero" in fit.message
    assert fit.parameters is None


###############################################################################
def _noisy_uptake(key: str, pressure: np.ndarray) -> np.ndarray:
    uptake = MODEL_SPECS[key].function(pressure, *GROUND_TRUTH[key][0])
    return uptake * (1 + 0.02 * np.cos(3 * np.arange(pressure.size)))


@pytest.mark.parametrize(
    "key", ["langmuir", "sips", "freundlich", "toth", "redlich_peterson"]
)
def test_displayed_uncertainty_matches_a_fit_made_in_display_units(key: str) -> None:
    # Freundlich K and Redlich-Peterson a convert through a fitted exponent, so
    # their uncertainty in bar depends on the covariance with that exponent.
    bar, spec = 1e5, MODEL_SPECS[key]
    pressure = np.geomspace(1e3, 1e6, 15)
    uptake = _noisy_uptake(key, pressure)
    fit = _fit(spec, pressure, uptake)
    direct = _fit(spec, pressure / bar, uptake)

    for index, parameter in enumerate(spec.parameters):
        shown = parameter_to_display(
            parameter,
            fit.parameters[index],
            pressure_factor_value=bar,
            uptake_factor_value=1.0,
            related_value=related_exponent(spec, fit.parameters),
        )
        error = display_standard_error(
            spec,
            index,
            fit.parameters,
            fit.covariance,
            pressure_factor_value=bar,
            uptake_factor_value=1.0,
        )
        assert shown == pytest.approx(direct.parameters[index], rel=1e-3)
        assert error == pytest.approx(direct.standard_errors[index], rel=1e-2)


###############################################################################
def test_conditioning_does_not_depend_on_the_pressure_unit() -> None:
    uptake = langmuir(PRESSURE_PA, 1e-11, 4e5) * (1 + 0.01 * np.cos(np.arange(8)))
    in_pascal = _fit(MODEL_SPECS["langmuir"], PRESSURE_PA, uptake)
    rescaled = _fit(MODEL_SPECS["langmuir"], PRESSURE_PA / 1e5, uptake)
    assert in_pascal.condition_number == pytest.approx(
        rescaled.condition_number, rel=0.05
    )

    uptake = _noisy_uptake("langmuir", PRESSURE_PA)
    condition = _fit(MODEL_SPECS["langmuir"], PRESSURE_PA, uptake).condition_number
    assert condition is not None and condition < 100


###############################################################################
def test_known_uncertainties_use_the_normal_quantile() -> None:
    uptake = _noisy_uptake("langmuir", PRESSURE_PA)
    sigma = np.full(PRESSURE_PA.size, 0.05)
    spec = MODEL_SPECS["langmuir"]
    known = _fit(spec, PRESSURE_PA, uptake, sigma=sigma, weighting="inverse_sigma")
    estimated = _fit(spec, PRESSURE_PA, uptake)

    # Two-sided 95% quantiles: normal, and Student t with 8 - 2 degrees of freedom.
    for fit, quantile in ((known, 1.959964), (estimated, 2.446912)):
        half_width = (fit.ci95_high - fit.ci95_low) / 2
        np.testing.assert_allclose(half_width / fit.standard_errors, quantile, 1e-6)


###############################################################################
def test_dual_site_bound_warning_names_the_reported_site() -> None:
    # Site 1 is capped below the weak site, so the sites are swapped on output.
    spec = with_bounds(
        MODEL_SPECS["dual_site_langmuir"],
        {
            "k1": ParameterBounds(lower=1e-7, upper=5e-6),
            "qsat1": ParameterBounds(lower=0.1, upper=1.0),
            "k2": ParameterBounds(lower=5e-5, upper=1e-2),
        },
    )
    pressure = np.geomspace(1e3, 1e6, 20)
    uptake = langmuir(pressure, 2e-4, 1.5) + langmuir(pressure, 2e-6, 3.0)

    fit = _fit(spec, pressure, uptake)

    assert fit.parameters[3] == pytest.approx(1.0)
    assert any("'qsat2' reached its upper" in item for item in fit.warnings)
    assert not any("'qsat1' reached its upper" in item for item in fit.warnings)
    # The reported limits belong to the reported sites as well.
    assert fit.upper_bounds[3] == 1.0
    assert np.all(fit.lower_bounds <= fit.parameters)
    assert np.all(fit.parameters <= fit.upper_bounds)


###############################################################################
@pytest.mark.parametrize("zero", [False, True])
def test_sampled_curve_follows_the_model_on_linear_and_log_axes(zero: bool) -> None:
    """A site that saturates early must not be drawn as a few straight segments."""
    spec = MODEL_SPECS["dual_site_langmuir"]
    measured = np.geomspace(0.02, 19.0, 20)
    grid = ModelSolver.curve_grid(
        np.insert(measured, 0, 0.0) if zero else measured, spec
    )
    assert grid[0] == (0.0 if zero else 0.02)
    assert grid[-1] == 19.0
    assert np.all(np.diff(grid) > 0)

    def uptake(pressure: np.ndarray) -> np.ndarray:
        return 100 * pressure / (1 + 50 * pressure) + 2 * pressure / (1 + pressure)

    fine = np.geomspace(0.02, 19.0, 5000)
    drawn = grid[grid > 0]
    linear = np.interp(fine, grid, uptake(grid))
    logarithmic = np.interp(np.log(fine), np.log(drawn), uptake(drawn))
    for shown in (linear, logarithmic):
        assert np.max(np.abs(shown - uptake(fine))) < 0.005 * uptake(fine)[-1]
