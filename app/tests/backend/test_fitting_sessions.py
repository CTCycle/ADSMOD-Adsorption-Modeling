# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""Global adsorption model defaults and dataset-level fitting sessions."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from server.app import create_app
from server.configurations.settings import AdsmodConfig, DatabaseConfig, UserSettings

CSV = (
    "experiment,adsorbent,adsorbate,temperature [K],pressure [bar],uptake [mol/kg]\n"
    + "".join(
        f"{name},{adsorbent},CO2,298.15,{p},{q * p / (1 + p):.6f}\n"
        for name, adsorbent, q in (("A", "Zeolite 13X", 4.0), ("B", "ZIF-8", 2.0))
        for p in (0.1, 0.3, 0.6, 1.0, 2.0, 4.0)
    )
)
MAPPING: dict[str, Any] = {
    "structure": "atomic",
    "column_roles": {
        "experiment": "experiment_name",
        "adsorbent": "adsorbent",
        "adsorbate": "adsorbate",
        "temperature [K]": "temperature",
        "pressure [bar]": "pressure",
        "uptake [mol/kg]": "uptake",
    },
    "grouping_columns": ["experiment"],
    "unit_overrides": {"pressure": "bar", "uptake": "mol/kg", "temperature": "K"},
    "pressure_basis": "absolute",
    "duplicate_policy": "reject",
}

# Langmuir uptakes with K = 5 and q = 3 mol/kg over relative pressures.
RELATIVE_IMPORT: tuple[str, dict[str, Any]] = (
    CSV.splitlines()[0].replace("[bar]", "[p/p0]")
    + "\n"
    + "".join(
        f"R,Carbon,N2,77.35,{p},{3.0 * 5.0 * p / (1 + 5.0 * p):.8f}\n"
        for p in (0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 0.9)
    ),
    {
        "column_roles": {
            key.replace("[bar]", "[p/p0]"): role
            for key, role in MAPPING["column_roles"].items()
        },
        "unit_overrides": {**MAPPING["unit_overrides"], "pressure": "p/p0"},
        "pressure_basis": "relative",
    },
)


###############################################################################
@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    config = AdsmodConfig.assemble(
        database=DatabaseConfig(embedded_database=True, sqlite_path="data/test.db"),
        storage_root=tmp_path,
        settings=UserSettings(),
    )
    with TestClient(create_app(config)) as test_client:
        yield test_client


###############################################################################
def _import(
    client: TestClient,
    name: str = "Two zeolites",
    csv: str = CSV,
    overrides: dict[str, Any] | None = None,
) -> int:
    mapping = {**MAPPING, **(overrides or {}), "dataset_name": name}
    files = {"file": ("fit.csv", csv.encode("utf-8"), "text/csv")}
    validation = client.post(
        "/api/v1/datasets/import/validate",
        data={"mapping": json.dumps(mapping)},
        files=files,
    ).json()
    mapping["confirmed_issue_codes"] = sorted(
        {
            issue["code"]
            for issue in validation["issues"]
            if issue["severity"] == "confirmation"
        }
    )
    response = client.post(
        "/api/v1/datasets/import/commit",
        data={"mapping": json.dumps(mapping)},
        files=files,
    )
    assert response.status_code == 201, response.text
    return int(response.json()["dataset"]["id"])


###############################################################################
def _model(client: TestClient, key: str) -> dict[str, Any]:
    models = client.get("/api/v1/fitting/models").json()["models"]
    return next(model for model in models if model["key"] == key)


###############################################################################
def _run(client: TestClient, payload: dict[str, Any]) -> dict[str, Any]:
    response = client.post("/api/v1/fitting/sessions", json=payload)
    assert response.status_code == 200, response.text
    started = response.json()
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        job = client.get(f"/api/v1/fitting/jobs/{started['job_id']}").json()
        if job["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    detail = client.get(f"/api/v1/fitting/sessions/{started['session_id']}")
    assert detail.status_code == 200, detail.text
    return detail.json()


###############################################################################
def test_global_model_defaults_validate_persist_and_restore(client: TestClient) -> None:
    langmuir = _model(client, "langmuir")
    assert langmuir["enabled"] is True
    assert all(not parameter["customized"] for parameter in langmuir["parameters"])

    invalid = client.put(
        "/api/v1/fitting/models/langmuir",
        json={"enabled": True, "parameters": {"k": {"lower": 0.0, "upper": 1.0}}},
    )
    assert invalid.status_code == 400
    inverted = client.put(
        "/api/v1/fitting/models/langmuir",
        json={"enabled": True, "parameters": {"k": {"lower": 2.0, "upper": 1.0}}},
    )
    assert inverted.status_code == 422
    unknown = client.put(
        "/api/v1/fitting/models/langmuir",
        json={"enabled": True, "parameters": {"zeta": {"lower": 1.0, "upper": 2.0}}},
    )
    assert unknown.status_code == 400
    assert _model(client, "langmuir") == langmuir

    saved = client.put(
        "/api/v1/fitting/models/langmuir",
        json={"enabled": False, "parameters": {"k": {"lower": 1e-9, "upper": 1e-3}}},
    )
    assert saved.status_code == 200, saved.text
    stored = _model(client, "langmuir")
    k = next(
        parameter for parameter in stored["parameters"] if parameter["name"] == "k"
    )
    assert stored["enabled"] is False
    assert (k["lower"], k["upper"], k["customized"]) == (1e-9, 1e-3, True)

    restored = client.post("/api/v1/fitting/models/langmuir/reset").json()
    assert restored["enabled"] is False
    assert restored["parameters"] == langmuir["parameters"]


###############################################################################
def test_session_fits_every_experiment_with_snapshot_and_lifecycle(  # noqa: PLR0915
    client: TestClient,
) -> None:
    dataset_id = _import(client)
    readiness = client.get(f"/api/v1/fitting/datasets/{dataset_id}/readiness").json()
    assert readiness["ready"] is True
    assert readiness["experiment_count"] == 2
    assert readiness["inverse_sigma_available"] is False
    assert "dubinin_radushkevich" in readiness["model_incompatibility"]

    client.put(
        "/api/v1/fitting/models/langmuir",
        json={"enabled": True, "parameters": {"qsat": {"lower": 0.5, "upper": 50.0}}},
    )
    client.put("/api/v1/fitting/models/sips", json={"enabled": False, "parameters": {}})
    base = {"dataset_id": dataset_id, "max_evaluations": 2000}

    disabled = client.post(
        "/api/v1/fitting/sessions",
        json={**base, "name": "Disabled", "models": ["langmuir", "sips"]},
    )
    assert disabled.status_code == 400
    assert "disabled" in disabled.json()["detail"]
    incompatible = client.post(
        "/api/v1/fitting/sessions",
        json={**base, "name": "DR", "models": ["dubinin_radushkevich"]},
    )
    assert incompatible.status_code == 400

    detail = _run(
        client,
        {
            **base,
            "name": "  Zeolite screening  ",
            "models": ["langmuir", "toth"],
            "parameter_overrides": {"toth": {"t": {"lower": 0.2, "upper": 3.0}}},
        },
    )
    assert detail["name"] == "Zeolite screening"
    assert detail["status"] in {"completed", "warning"}
    assert detail["experiment_count"] == 2
    assert sorted(item["experiment_name"] for item in detail["experiments"]) == [
        "A",
        "B",
    ]
    for experiment in detail["experiments"]:
        assert {result["model"] for result in experiment["results"]} == {
            "langmuir",
            "toth",
        }
        assert experiment["best_model"] in {"langmuir", "toth"}
        # The range searched for each parameter, in the session's display units:
        # the affinity limits come from the pressures (0.1 to 4 bar), the
        # capacity limits are the global ones set above.
        fits = {item["model"]: item["parameters"] for item in experiment["results"]}
        searched = {
            (model, item["name"]): (item["lower_bound"], item["upper_bound"])
            for model, parameters in fits.items()
            for item in parameters
        }
        assert searched["langmuir", "k"] == pytest.approx((2.5e-7, 1e4))
        assert searched["langmuir", "qsat"] == pytest.approx((0.5, 50.0))
        assert searched["toth", "t"] == pytest.approx((0.2, 3.0))
    snapshot = detail["configuration"]["model_bounds"]
    assert snapshot["langmuir"]["qsat"] == {"lower": 0.5, "upper": 50.0}
    assert snapshot["toth"]["t"] == {"lower": 0.2, "upper": 3.0}
    assert detail["configuration"]["session_overrides"] == {
        "toth": {"t": {"lower": 0.2, "upper": 3.0}}
    }
    assert not any(
        parameter["customized"] for parameter in _model(client, "toth")["parameters"]
    )
    assert detail["log"][-1].startswith("[INFO]")
    assert detail["stale"] is False

    service = client.app.state.core_container.fitting_service
    record = service.results.get_session(detail["id"])
    stored = record.configuration["experiments"]
    tampered = SimpleNamespace(
        dataset_id=record.dataset_id,
        configuration={"experiments": [{**stored[0], "input_sha256": "0" * 64}]},
    )
    missing = SimpleNamespace(
        dataset_id=record.dataset_id,
        configuration={"experiments": [{**stored[0], "isotherm_id": 999_999}]},
    )
    assert service._session_staleness(tampered)[0] is True
    assert service._session_staleness(missing)[0] is True
    # The lean staleness read must fingerprint exactly what the fit consumed.
    ids = [int(item["isotherm_id"]) for item in stored]
    lean = service.datasets.fitting_fingerprint_inputs(record.dataset_id, ids)
    assert sorted(lean) == sorted(ids)
    for isotherm_id in ids:
        full = service.datasets.fitting_series(record.dataset_id, isotherm_id)
        assert service.pipeline.input_hash(lean[isotherm_id]) == (
            service.pipeline.input_hash(full)
        )

    _run(client, {**base, "name": "Freundlich only", "models": ["freundlich"]})
    listing = client.get(
        "/api/v1/fitting/sessions",
        params={"page_size": 1, "sort": "name", "direction": "asc"},
    ).json()
    assert listing["total"] == 2
    assert [item["name"] for item in listing["items"]] == ["Freundlich only"]
    filtered = client.get(
        "/api/v1/fitting/sessions", params={"model": "toth", "query": "zeolite"}
    ).json()
    assert [item["id"] for item in filtered["items"]] == [detail["id"]]
    assert filtered["items"][0]["best_models"] == detail["best_models"]
    assert set(detail["best_models"]) == {"A", "B"}
    assert (
        client.get("/api/v1/fitting/sessions", params={"status": "failed"}).json()[
            "total"
        ]
        == 0
    )

    assert client.delete(f"/api/v1/fitting/sessions/{detail['id']}").status_code == 204
    assert client.get(f"/api/v1/fitting/sessions/{detail['id']}").status_code == 404
    assert client.get(f"/api/v1/datasets/{dataset_id}").status_code == 200
    assert client.get("/api/v1/fitting/sessions").json()["total"] == 1


###############################################################################
def test_uncertainties_that_need_a_missing_covariance_are_hidden(
    client: TestClient,
) -> None:
    dataset_id = _import(client)
    detail = _run(
        client,
        {"dataset_id": dataset_id, "name": "F", "models": ["freundlich", "langmuir"]},
    )

    def parameters(payload: dict[str, Any], model: str) -> dict[str, dict[str, Any]]:
        result = next(
            item
            for item in payload["experiments"][0]["results"]
            if item["model"] == model
        )
        return {item["name"]: item for item in result["parameters"]}

    shown = parameters(detail, "freundlich")["k"]
    assert shown["standard_error"] > 0
    half_width = (shown["ci95_high"] - shown["ci95_low"]) / 2
    n = parameters(detail, "freundlich")["n"]
    assert half_width / shown["standard_error"] == pytest.approx(
        (n["ci95_high"] - n["ci95_low"]) / 2 / n["standard_error"]
    )

    # Fits stored by 4.0.x have no covariance.
    database = client.app.state.core_container.fitting_service.results.database
    with database.transaction() as session:
        session.execute(text("UPDATE fit_results SET parameter_covariance = NULL"))
    old = client.get(f"/api/v1/fitting/sessions/{detail['id']}").json()

    k = parameters(old, "freundlich")["k"]
    assert k["value"] == shown["value"]
    assert (k["standard_error"], k["ci95_low"], k["ci95_high"]) == (None, None, None)
    assert parameters(old, "freundlich")["n"] == n
    assert parameters(old, "langmuir") == parameters(detail, "langmuir")
    warnings = {
        item["model"]: item["warnings"] for item in old["experiments"][0]["results"]
    }
    assert any("fit it again" in item for item in warnings["freundlich"])
    assert not any("fit it again" in item for item in warnings["langmuir"])


###############################################################################
def test_ineligible_experiments_can_be_skipped_explicitly(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_id = _import(client)
    service = client.app.state.core_container.fitting_service
    original = service.datasets.fitting_series

    def fitting_series(dataset: int, isotherm_id: int) -> dict[str, Any]:
        series = original(dataset, isotherm_id)
        if series["isotherm_name"] == "B":
            raise ValueError("mixture experiment")
        return series

    monkeypatch.setattr(service.datasets, "fitting_series", fitting_series)
    readiness = client.get(f"/api/v1/fitting/datasets/{dataset_id}/readiness").json()
    assert readiness["ready"] is False
    assert readiness["eligible_count"] == 1

    base = {
        "dataset_id": dataset_id,
        "name": "Skip",
        "models": ["langmuir"],
        "max_evaluations": 500,
    }
    blocked = client.post("/api/v1/fitting/sessions", json=base)
    assert blocked.status_code == 400
    assert "cannot be fitted" in blocked.json()["detail"]

    detail = _run(client, {**base, "skip_ineligible": True})
    assert [item["experiment_name"] for item in detail["experiments"]] == ["A"]
    skipped = detail["configuration"]["skipped_experiments"]
    assert [item["name"] for item in skipped] == ["B"]
    assert detail["stale"] is False


###############################################################################
def test_only_displayable_units_are_advertised_and_accepted(
    client: TestClient,
) -> None:
    dataset_id = _import(client)
    base = {"dataset_id": dataset_id, "name": "Units", "models": ["freundlich"]}
    for units, message in (
        ({"pressure": "furlong"}, "Unsupported pressure unit 'furlong'"),
        ({"pressure": "p/p0"}, "dimensional pressure display unit"),
        ({"uptake": "furlong"}, "Unsupported uptake unit 'furlong'"),
        ({"uptake": "mg/g"}, "molar mass"),
    ):
        response = client.post(
            "/api/v1/fitting/sessions", json={**base, "display_units": units}
        )
        assert response.status_code == 400, units
        assert message in response.json()["detail"]
    assert client.get("/api/v1/fitting/sessions").json()["total"] == 0

    advertised = client.get("/api/v1/system/configuration").json()["display_units"]
    assert set(advertised["pressure"]).isdisjoint({"1", "%"})
    assert set(advertised["uptake"]).isdisjoint({"mg/g", "g/g", "wt%"})
    detail = _run(
        client, {**base, "display_units": {"pressure": "kPa", "uptake": "mmol/kg"}}
    )
    parameters = detail["experiments"][0]["results"][0]["parameters"]
    assert "mmol/kg" in parameters[0]["unit"]
    assert "kPa" in parameters[0]["unit"]


###############################################################################
def test_relative_pressure_results_are_shown_without_a_pressure_unit(
    client: TestClient,
) -> None:
    dataset_id = _import(client, "Relative", *RELATIVE_IMPORT)
    detail = _run(
        client,
        {
            "dataset_id": dataset_id,
            "name": "Relative",
            "models": ["langmuir", "freundlich"],
        },
    )
    results = {
        item["model"]: {p["name"]: p for p in item["parameters"]}
        for item in detail["experiments"][0]["results"]
    }
    # The pressures already are p/p0, so K must not be scaled by the default bar.
    assert results["langmuir"]["k"]["value"] == pytest.approx(5.0, rel=1e-3)
    assert results["langmuir"]["k"]["unit"] == "1⁻¹"
    assert "bar" not in results["freundlich"]["k"]["unit"]
    assert results["freundlich"]["k"]["standard_error"] > 0
    curves = client.get(
        f"/api/v1/fitting/sessions/{detail['id']}/curves", params={"experiment": "R"}
    ).json()
    assert curves["pressure_unit"] == "1"
    assert curves["measured"][-1][0] == pytest.approx(0.9)
    assert curves["fits"][0]["points"][-1][0] == pytest.approx(0.9)


###############################################################################
def test_curves_match_the_measurements_and_metrics_they_belong_to(
    client: TestClient,
) -> None:
    dataset_id = _import(client)
    detail = _run(
        client,
        {
            "dataset_id": dataset_id,
            "name": "Curves",
            "models": ["langmuir", "freundlich"],
            "display_units": {"pressure": "kPa", "uptake": "mmol/kg"},
        },
    )
    url = f"/api/v1/fitting/sessions/{detail['id']}/curves"
    curves = client.get(url, params={"experiment": "A"}).json()
    assert (curves["pressure_unit"], curves["uptake_unit"]) == ("kPa", "mmol/kg")
    assert curves["stale_reason"] is None
    pressures = (0.1, 0.3, 0.6, 1.0, 2.0, 4.0)
    assert [p for p, _ in curves["measured"]] == pytest.approx(
        [100 * p for p in pressures]
    )
    assert [q for _, q in curves["measured"]] == pytest.approx(
        [4000 * p / (1 + p) for p in pressures], rel=1e-5
    )
    ranked = [item["model"] for item in detail["experiments"][0]["results"]]
    assert (
        [fit["model"] for fit in curves["fits"]]
        == ranked
        == [
            "langmuir",
            "freundlich",
        ]
    )
    metrics = {
        item["model"]: item["metrics"] for item in detail["experiments"][0]["results"]
    }
    for fit in curves["fits"]:
        # Residuals are in mmol/kg here and RMSE is always in mol/kg.
        residuals = [value / 1000 for value in fit["residuals"]]
        rmse = (sum(value**2 for value in residuals) / len(residuals)) ** 0.5
        assert rmse == pytest.approx(metrics[fit["model"]]["rmse"], rel=1e-9)
        assert fit["points"][0][0] == pytest.approx(10.0)
        assert fit["points"][-1][0] == pytest.approx(400.0)
    langmuir = curves["fits"][0]["points"]
    assert [q for _, q in langmuir] == pytest.approx(
        [4000 * p / (100 + p) for p, _ in langmuir], rel=1e-4
    )

    # Residuals against data that changed after the fit would be meaningless.
    service = client.app.state.core_container.fitting_service
    with service.results.database.transaction() as session:
        session.execute(text("UPDATE observations SET uptake_mol_kg = 1.5"))
    stale = client.get(url, params={"experiment": "A"}).json()
    assert "changed after this session was fitted" in stale["stale_reason"]
    assert stale["measured"] == []
    assert [fit["residuals"] for fit in stale["fits"]] == [None, None]
    assert stale["fits"][0]["points"] == langmuir

    assert client.get(url, params={"experiment": "missing"}).status_code == 404
    unknown = client.get(
        "/api/v1/fitting/sessions/999/curves", params={"experiment": "A"}
    )
    assert unknown.status_code == 404


###############################################################################
def test_a_failure_while_saving_stores_no_partial_results(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_id = _import(client)
    service = client.app.state.core_container.fitting_service
    original = service._persistence_record

    def record(computation: Any, series: dict[str, Any]) -> dict[str, Any]:
        if series["isotherm_name"] == "B":
            raise RuntimeError("disk full")
        return original(computation, series)

    monkeypatch.setattr(service, "_persistence_record", record)
    detail = _run(
        client, {"dataset_id": dataset_id, "name": "Broken", "models": ["langmuir"]}
    )
    assert detail["status"] == "failed"
    assert detail["message"] == "disk full"
    assert detail["experiments"] == []


###############################################################################
def test_cancelling_says_that_finished_fits_were_discarded(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_id = _import(client)
    service = client.app.state.core_container.fitting_service
    original = service.pipeline.run
    second_started = threading.Event()

    def run(series: Any, request: Any, *, stop_event: Any = None) -> Any:
        if series["isotherm_name"] == "B":
            second_started.set()
            assert stop_event.wait(30)
        return original(series, request, stop_event=stop_event)

    monkeypatch.setattr(service.pipeline, "run", run)
    started = client.post(
        "/api/v1/fitting/sessions",
        json={"dataset_id": dataset_id, "name": "Stopped", "models": ["langmuir"]},
    ).json()
    assert second_started.wait(60)
    assert client.delete(f"/api/v1/fitting/jobs/{started['job_id']}").is_success

    url = f"/api/v1/fitting/sessions/{started['session_id']}"
    deadline = time.monotonic() + 30
    while not (detail := client.get(url).json())["log"]:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert detail["status"] == "cancelled"
    assert "discarded" in detail["message"]
    assert detail["experiments"] == []
    assert detail["log"][-1].startswith("[WARN] Discarded the fits of 1 finished")


###############################################################################
def test_sessions_left_running_are_failed_on_restart(client: TestClient) -> None:
    dataset_id = _import(client)
    service = client.app.state.core_container.fitting_service
    session_id = service.results.create_session(
        name="Interrupted",
        dataset_id=dataset_id,
        dataset_name="Two zeolites",
        isotherm_ids=[],
        models=["langmuir"],
        input_sha256="0" * 64,
        optimizer="trf",
        weighting="unweighted",
        max_evaluations=100,
        pressure_display_unit="bar",
        uptake_display_unit="mmol/g",
        configuration={},
    )
    assert client.delete(f"/api/v1/fitting/sessions/{session_id}").status_code == 409
    blocked = client.delete(f"/api/v1/datasets/{dataset_id}")
    assert blocked.status_code == 409
    assert "running" in blocked.json()["detail"]
    assert client.get(f"/api/v1/datasets/{dataset_id}").status_code == 200

    assert service.fail_interrupted_sessions() == 1
    detail = client.get(f"/api/v1/fitting/sessions/{session_id}").json()
    assert detail["status"] == "failed"
    assert detail["message"] == "Interrupted by application restart."
    assert detail["completed_at"] is not None
    assert client.delete(f"/api/v1/datasets/{dataset_id}").status_code == 204


###############################################################################
def test_ranking_falls_back_to_rmse_when_the_chosen_metric_is_undefined() -> None:
    from server.services.fitting import FittingService

    def computation(rmse: float) -> Any:
        return SimpleNamespace(
            status="completed",
            rank=None,
            metrics=SimpleNamespace(values={"aicc": None, "rmse": rmse}),
        )

    items = [computation(0.5), computation(0.1)]
    assert FittingService._rank(items, "aicc") == "rmse"
    assert [item.rank for item in items] == [2, 1]
