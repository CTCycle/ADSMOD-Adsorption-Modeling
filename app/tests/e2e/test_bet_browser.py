# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""Browser coverage of a BET analysis, from a published isotherm file to its export."""

from __future__ import annotations

import csv
import io
import re
import uuid
from pathlib import Path

import openpyxl
import pytest
from playwright.sync_api import APIRequestContext, Page, expect

BETSI_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "betsi"
# Osterrieth et al. (2022), Table 1.
PUBLISHED_AREAS = {"HKUST-1": 1556, "MCM-41": 1001}
ATMOSPHERE_PA = 101325.0


###############################################################################
def _write_absolute_isotherms(path: Path) -> Path:
    """Write the published isotherms in pascal, so the analysis needs p₀."""
    lines = [
        "experiment,adsorbent,adsorbate,temperature [K],pressure [Pa],uptake [cm3(STP)/g]"
    ]
    for name in PUBLISHED_AREAS:
        with (BETSI_DIR / f"{name}.csv").open(encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))[1:]
        lines += [
            f"{name},{name},N2,77.355,{float(x) * ATMOSPHERE_PA!r},{float(uptake)!r}"
            for x, uptake, *_ in rows
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


###############################################################################
@pytest.fixture
def dataset_name(page: Page, api_context: APIRequestContext, tmp_path: Path):  # type: ignore[no-untyped-def]
    """Import the isotherms through the wizard and remove them afterwards."""
    name = f"BET browser {uuid.uuid4().hex[:8]}"
    page.goto("/datasets")
    page.locator("input[type='file']").set_input_files(
        str(_write_absolute_isotherms(tmp_path / "bet.csv"))
    )
    page.get_by_role("button", name="Review mapping").click()
    page.get_by_label("Dataset name").fill(name)
    page.get_by_role("button", name="Validate and preview series").click()
    page.get_by_role("button", name="Save validated dataset").click()
    page.get_by_role("button", name="Done").click()
    yield name
    for dataset in api_context.get("/api/v1/datasets").json()["datasets"]:
        if dataset["name"] == name:
            api_context.delete(f"/api/v1/datasets/{dataset['id']}")


###############################################################################
def _headline(page: Page, label: str):  # type: ignore[no-untyped-def]
    return page.locator(".headline > div").filter(has_text=label).locator("dd")


def _shown_area(page: Page) -> float:
    match = re.match(
        r"([\d.,]+) m²/g", _headline(page, "BET surface area").inner_text()
    )
    assert match, "No area is shown."
    return float(match.group(1).replace(",", ""))


###############################################################################
def _check_exports(page: Page, area: float, tmp_path: Path) -> None:
    with page.expect_download() as download:
        page.get_by_role("link", name="Export CSV").click()
    exported = Path(download.value.path()).read_text(encoding="utf-8-sig")
    rows = list(csv.reader(io.StringIO(exported)))
    areas = [row for row in rows if row and "surface area" in row[0].lower()]
    assert any(cell and _is_close(cell, area) for row in areas for cell in row[1:]), (
        areas
    )

    with page.expect_download() as download:
        page.get_by_role("link", name="Export Excel").click()
    workbook_path = tmp_path / "bet.xlsx"
    download.value.save_as(workbook_path)
    assert openpyxl.load_workbook(workbook_path, read_only=True).sheetnames

    with page.expect_download() as download:
        page.get_by_role("button", name="Save all plots (PNG)").click()
    assert Path(download.value.path()).read_bytes().startswith(b"\x89PNG")


###############################################################################
def test_bet_analysis_from_import_to_export(
    page: Page, dataset_name: str, tmp_path: Path
) -> None:
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))

    page.goto("/modeling")
    page.get_by_role("link", name="BET Surface Area").click()
    page.get_by_role("link", name="New analysis").click()
    page.get_by_role("combobox", name="Dataset", exact=True).select_option(
        label=dataset_name
    )
    experiment = page.get_by_role("combobox", name="Experiment", exact=True)
    option = experiment.locator("option").filter(has_text="HKUST-1")
    experiment.select_option(value=option.get_attribute("value"))

    # Without p₀ there is no relative pressure, and none is guessed.
    save = page.get_by_role("button", name="Save analysis")
    expect(page.locator(".results").get_by_role("alert")).to_contain_text("p₀")
    expect(save).to_be_disabled()

    with page.expect_response("**/api/v1/bet/evaluate") as evaluated:
        page.get_by_label(re.compile("Saturation pressure")).fill(str(ATMOSPHERE_PA))
    area = evaluated.value.json()["result"]["surface_area_m2_g"]["value"]
    assert area == pytest.approx(PUBLISHED_AREAS["HKUST-1"], rel=0.01)
    expect(save).to_be_enabled()
    assert _shown_area(page) == pytest.approx(area, rel=1e-3)

    # The customary range looks linear on this microporous solid but is rejected.
    page.get_by_role("button", name="Manual").click()
    page.get_by_role("spinbutton", name="From").fill("0.05")
    page.get_by_role("spinbutton", name="To", exact=True).fill("0.3")
    expect(_headline(page, "BET surface area")).to_contain_text("Not reported")
    expect(page.locator(".verdict-pill")).to_have_attribute("data-verdict", "invalid")

    page.get_by_role("button", name="Automatic").click()
    expect(_headline(page, "BET surface area")).to_contain_text("m²/g")
    page.get_by_label("Analysis name").fill("HKUST-1 browser")
    expect(save).to_be_enabled()
    save.click()

    expect(page).to_have_url(re.compile(r"/modeling/bet/\d+$"))
    page.reload()
    expect(page.get_by_role("heading", name="HKUST-1 browser")).to_be_visible()
    assert _shown_area(page) == pytest.approx(area, rel=1e-3)

    _check_exports(page, area, tmp_path)

    page.get_by_role("link", name="← BET analyses").click()
    row = page.locator(".session-row").filter(has_text=dataset_name)
    expect(row).to_have_count(1)
    row.get_by_role("button", name="Delete HKUST-1 browser").click()
    page.get_by_role("button", name="Delete analysis", exact=True).last.click()
    expect(row).to_have_count(0)
    assert not errors, "\n".join(errors)


###############################################################################
def _is_close(cell: str, expected: float) -> bool:
    try:
        return float(cell) == pytest.approx(expected, rel=1e-9)
    except ValueError:
        return False
