# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""BET analyses from an imported file to the exported result."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from server.app import create_app
from server.configurations.settings import AdsmodConfig, DatabaseConfig, UserSettings

SATURATION_PRESSURE_BAR = 1.01325
CAPACITY, C_CONSTANT = 5.0, 100.0
EXPECTED_AREA = CAPACITY * 1e-3 * 6.02214076e23 * 0.162e-18
PRESSURES = [round(0.01 + 0.02 * index, 4) for index in range(20)]


def _uptake(x: float, c_constant: float = C_CONSTANT) -> float:
    return CAPACITY * c_constant * x / ((1 - x) * (1 + (c_constant - 1) * x))


CSV = "experiment,adsorbent,adsorbate,temperature [K],pressure [bar],uptake [mmol/g]\n"
CSV += "".join(
    f"{name},{adsorbent},{gas},{temperature},{x * SATURATION_PRESSURE_BAR!r},"
    f"{_uptake(x, c_constant)!r}\n"
    for name, adsorbent, gas, temperature, c_constant in (
        ("Silica", "=Silica", "N2", 77.35, C_CONSTANT),
        ("Weak", "Polymer", "N2", 77.35, 1.5),
        ("Warm", "Silica", "CO2", 298.15, C_CONSTANT),
    )
    for x in PRESSURES
)
MAPPING: dict[str, Any] = {
    "dataset_name": "Reference silicas",
    "structure": "atomic",
    "column_roles": {
        "experiment": "experiment_name",
        "adsorbent": "adsorbent",
        "adsorbate": "adsorbate",
        "temperature [K]": "temperature",
        "pressure [bar]": "pressure",
        "uptake [mmol/g]": "uptake",
    },
    "grouping_columns": ["experiment"],
    "unit_overrides": {"pressure": "bar", "uptake": "mmol/g", "temperature": "K"},
    "pressure_basis": "absolute",
    "duplicate_policy": "reject",
}
AT_BOILING_POINT = {
    "saturation_pressure": SATURATION_PRESSURE_BAR,
    "saturation_pressure_unit": "bar",
}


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
@pytest.fixture
def imported(client: TestClient) -> tuple[int, dict[str, int]]:
    """Return the dataset id and its experiment ids by name."""
    files = {"file": ("bet.csv", CSV.encode("utf-8"), "text/csv")}
    mapping = dict(MAPPING)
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
    dataset_id = int(response.json()["dataset"]["id"])
    readiness = client.get(f"/api/v1/fitting/datasets/{dataset_id}/readiness").json()
    return dataset_id, {
        item["name"]: item["isotherm_id"] for item in readiness["experiments"]
    }


def _payload(imported, experiment: str, **configuration: Any) -> dict[str, Any]:
    dataset_id, experiments = imported
    return {
        "dataset_id": dataset_id,
        "isotherm_id": experiments[experiment],
        "configuration": configuration,
    }


###############################################################################
def test_analysis_from_import_to_export_and_deletion(client, imported) -> None:
    dataset_id, experiments = imported
    payload = _payload(imported, "Silica", **AT_BOILING_POINT)

    evaluated = client.post("/api/v1/bet/evaluate", json=payload)
    assert evaluated.status_code == 200, evaluated.text
    result = evaluated.json()["result"]
    assert result["verdict"] == "valid"
    assert result["surface_area_m2_g"]["value"] == pytest.approx(EXPECTED_AREA)
    assert client.get("/api/v1/bet/analyses").json()["total"] == 0

    created = client.post("/api/v1/bet/analyses", json={**payload, "name": " Run 1 "})
    assert created.status_code == 201, created.text
    analysis = created.json()
    assert analysis["name"] == "Run 1"
    assert analysis["result"] == result
    assert analysis["stale"] is False
    path = f"/api/v1/bet/analyses/{analysis['id']}"
    assert client.get(path).json() == analysis
    item = client.get("/api/v1/bet/analyses", params={"verdict": "valid"}).json()
    assert item["items"][0]["surface_area_m2_g"] == pytest.approx(EXPECTED_AREA)
    assert item["items"][0]["c_constant"] == pytest.approx(C_CONSTANT)
    impact = client.get(f"/api/v1/datasets/{dataset_id}/delete-impact").json()
    assert impact["bet_analysis_count"] == 1

    # Changing the measurements keeps the result but marks it as out of date.
    edited = client.patch(
        f"/api/v1/datasets/{dataset_id}",
        json={
            "experiments": [
                {
                    "id": experiments["Silica"],
                    "temperature_original": 87.3,
                    "temperature_original_unit": "K",
                }
            ]
        },
    )
    assert edited.status_code == 200, edited.text
    stale = client.get(path).json()
    assert stale["stale"] is True
    assert "changed after" in stale["stale_reason"]
    assert stale["result"] == result
    assert client.get("/api/v1/bet/analyses").json()["items"][0]["stale"] is True

    assert client.delete(path).status_code == 204
    assert client.get(path).status_code == 404
    assert client.delete(path).status_code == 404


###############################################################################
def test_exports_hold_the_parameters_units_and_selected_points(
    client, imported
) -> None:
    payload = _payload(
        imported,
        "Silica",
        **AT_BOILING_POINT,
        selection="manual",
        minimum_relative_pressure=0.05,
        maximum_relative_pressure=0.3,
        uptake_unit="cm3(STP)/g",
    )
    analysis = client.post(
        "/api/v1/bet/analyses", json={**payload, "name": "Export"}
    ).json()
    path = f"/api/v1/bet/analyses/{analysis['id']}/export"
    result = analysis["result"]

    response = client.get(path, params={"format": "csv"})
    assert response.headers["content-type"].startswith("text/csv")
    assert (
        f"bet-analysis-{analysis['id']}.csv" in response.headers["content-disposition"]
    )
    rows = list(csv.reader(io.StringIO(response.content.decode("utf-8-sig"))))
    split = rows.index([])
    fields = {row[0]: row[1:] for row in rows[1:split]}
    assert float(fields["BET surface area"][0]) == pytest.approx(EXPECTED_AREA)
    assert fields["BET surface area"][1] == "m²/g"
    assert fields["Monolayer capacity"][1] == "cm3(STP)/g"
    assert float(fields["Cross-sectional area"][0]) == 0.162
    assert float(fields["Saturation pressure"][0]) == pytest.approx(101325.0)
    # A name that looks like a formula must not run in a spreadsheet.
    assert fields["Adsorbent"][0] == "'=Silica"

    header, points = rows[split + 1], rows[split + 2 :]
    used = [row for row in points if row[header.index("Used in fit")] == "yes"]
    assert len(points) == len(PRESSURES)
    assert [float(row[0]) for row in used] == pytest.approx(
        [x for x in PRESSURES if 0.05 <= x <= 0.3]
    )
    assert len(used) == result["regression"]["point_count"]

    workbook = load_workbook(
        io.BytesIO(client.get(path, params={"format": "xlsx"}).content)
    )
    assert workbook.sheetnames == ["Summary", "Points"]
    summary = {row[0].value: row[1].value for row in workbook["Summary"].iter_rows()}
    assert summary["BET surface area"] == pytest.approx(EXPECTED_AREA)
    assert workbook["Points"].max_row == len(PRESSURES) + 1


###############################################################################
def test_an_invalid_analysis_never_reports_an_area(client, imported) -> None:
    payload = _payload(
        imported,
        "Weak",
        **AT_BOILING_POINT,
        selection="manual",
        minimum_relative_pressure=0.05,
        maximum_relative_pressure=0.3,
    )

    analysis = client.post(
        "/api/v1/bet/analyses", json={**payload, "name": "Weak"}
    ).json()

    result = analysis["result"]
    assert result["regression"]["linear_metrics"]["r_squared"] > 0.999999
    assert analysis["verdict"] == "invalid"
    assert analysis["surface_area_m2_g"] is None
    assert analysis["c_constant"] is None
    assert result["surface_area_m2_g"] is None
    exported = client.get(
        f"/api/v1/bet/analyses/{analysis['id']}/export", params={"format": "csv"}
    ).content.decode("utf-8-sig")
    assert "Invalid - do not report a surface area" in exported
    assert "BET surface area (diagnostic only, not a result)" in exported


###############################################################################
def test_automatic_analysis_without_a_valid_range_can_be_saved_and_exported(
    client, imported
) -> None:
    payload = _payload(imported, "Weak", **AT_BOILING_POINT)

    analysis = client.post(
        "/api/v1/bet/analyses", json={**payload, "name": "Weak"}
    ).json()

    assert analysis["result"]["regression"] is None
    for file_format in ("csv", "xlsx"):
        response = client.get(
            f"/api/v1/bet/analyses/{analysis['id']}/export",
            params={"format": file_format},
        )
        assert response.status_code == 200


###############################################################################
@pytest.mark.parametrize(
    ("experiment", "configuration", "status", "message"),
    [
        ("Silica", {}, 400, "no saturation pressure"),
        ("Warm", AT_BOILING_POINT, 400, "cross-sectional area"),
        ("Silica", {**AT_BOILING_POINT, "uptake_unit": "furlong"}, 400, "furlong"),
        ("Silica", {**AT_BOILING_POINT, "selection": "manual"}, 422, "minimum"),
        ("Silica", {**AT_BOILING_POINT, "surface_area": 1}, 422, "surface_area"),
    ],
)
def test_unusable_requests_are_explained(
    client, imported, experiment, configuration, status, message
) -> None:
    response = client.post(
        "/api/v1/bet/evaluate", json=_payload(imported, experiment, **configuration)
    )

    assert response.status_code == status, response.text
    assert message in response.text


###############################################################################
@pytest.mark.parametrize("chosen", ["carbon_dioxide", "xenon", "other"])
def test_supercritical_gas_stays_invalid_whichever_adsorbate_is_chosen(
    client, imported, chosen
) -> None:
    payload = _payload(
        imported,
        "Warm",
        **AT_BOILING_POINT,
        cross_section_nm2=0.17,
        adsorbate=chosen,
    )
    # 310 K is above the critical temperature of CO2 (304.1 K).
    client.patch(
        f"/api/v1/datasets/{payload['dataset_id']}",
        json={
            "experiments": [
                {
                    "id": payload["isotherm_id"],
                    "temperature_original": 310,
                    "temperature_original_unit": "K",
                }
            ]
        },
    ).raise_for_status()

    result = client.post("/api/v1/bet/evaluate", json=payload).json()["result"]

    assert result["verdict"] == "invalid"
    assert result["surface_area_m2_g"] is None
    failed = [item["key"] for item in result["criteria"] if not item["passed"]]
    assert failed == ["temperature"]
    differs = any("The experiment records" in item for item in result["cautions"])
    assert differs is (chosen != "carbon_dioxide")


###############################################################################
def test_unknown_records_are_not_found(client, imported) -> None:
    payload = _payload(imported, "Silica")
    assert (
        client.post(
            "/api/v1/bet/evaluate", json={**payload, "isotherm_id": 9999}
        ).status_code
        == 404
    )
    assert client.get("/api/v1/bet/analyses/99/export").status_code == 404
    keys = [
        item["key"]
        for item in client.get("/api/v1/bet/adsorbates").json()["adsorbates"]
    ]
    assert keys[:3] == ["nitrogen", "argon", "krypton"]
