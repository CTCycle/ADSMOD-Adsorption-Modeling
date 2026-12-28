# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""Tabular exports of a saved BET analysis."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterator

from server.domain.bet import BetAnalysisDetail, BetEstimate, BetMetrics, BetRegression

Cell = str | int | float | bool | None
Row = tuple[Cell, ...]

VERDICT_TEXT = {
    "valid": "Valid",
    "caution": "Valid with cautions",
    "invalid": "Invalid - do not report a surface area from this analysis",
}


###############################################################################
def _text(value: str) -> str:
    """Keep names that look like formulas from being executed by a spreadsheet."""
    return f"'{value}" if value.startswith(("=", "+", "-", "@", "\t", "\r")) else value


###############################################################################
def _estimate_row(label: str, estimate: BetEstimate | None, unit: str) -> Row:
    if estimate is None:
        return (label, None, unit)
    return (
        label,
        estimate.value,
        unit,
        estimate.standard_error,
        estimate.ci95_low,
        estimate.ci95_high,
    )


###############################################################################
def _metric_rows(prefix: str, metrics: BetMetrics | None, unit: str) -> Iterator[Row]:
    if metrics is None:
        return
    yield (f"{prefix}: R²", metrics.r_squared, "1")
    yield (f"{prefix}: RMSE", metrics.rmse, unit)
    yield (f"{prefix}: MAE", metrics.mae, unit)
    yield (f"{prefix}: sum of squared residuals", metrics.sse, f"({unit})²")


###############################################################################
def _regression_rows(
    regression: BetRegression, *, reportable: bool, uptake_unit: str, line_unit: str
) -> Iterator[Row]:
    # An invalid analysis must not look like a result once the file is on its own.
    note = "" if reportable else " (diagnostic only, not a result)"
    yield (
        "Lowest relative pressure used",
        regression.minimum_relative_pressure,
        "p/p₀",
    )
    yield (
        "Highest relative pressure used",
        regression.maximum_relative_pressure,
        "p/p₀",
    )
    yield ("Points used", regression.point_count, "")
    yield _estimate_row(f"BET surface area{note}", regression.surface_area_m2_g, "m²/g")
    yield _estimate_row(
        f"Monolayer capacity{note}", regression.monolayer_capacity, uptake_unit
    )
    yield _estimate_row(f"C constant{note}", regression.c_constant, "1")
    yield _estimate_row("Slope", regression.slope, line_unit)
    yield _estimate_row("Intercept", regression.intercept, line_unit)
    yield (
        "Relative pressure at the monolayer, from the isotherm",
        regression.monolayer_relative_pressure,
        "p/p₀",
    )
    yield (
        "Relative pressure at the monolayer, from C",
        regression.expected_monolayer_relative_pressure,
        "p/p₀",
    )
    yield from _metric_rows("BET plot", regression.linear_metrics, line_unit)
    yield from _metric_rows("Uptake", regression.uptake_metrics, uptake_unit)


###############################################################################
def _summary_rows(analysis: BetAnalysisDetail) -> Iterator[Row]:
    result = analysis.result
    yield ("Field", "Value", "Unit", "Standard error", "95% CI low", "95% CI high")
    yield ("Verdict", VERDICT_TEXT[result.verdict], "")
    yield ("Summary", result.summary, "")
    yield ("Analysis", _text(analysis.name), "")
    yield ("Dataset", _text(analysis.dataset_name), "")
    yield ("Experiment", _text(analysis.isotherm_name), "")
    yield ("Adsorbent", _text(analysis.adsorbent), "")
    yield ("Saved at", analysis.created_at, "")
    yield ("Method version", result.method_version, "")
    if analysis.stale_reason:
        yield ("Out of date", _text(analysis.stale_reason), "")
    yield ("Adsorbate", result.adsorbate_name, "")
    yield ("Temperature", result.temperature_k, "K")
    yield ("Cross-sectional area", result.cross_section_nm2, "nm²")
    yield ("Cross-sectional area source", result.cross_section_source, "")
    if result.saturation_pressure_pa is not None:
        yield ("Saturation pressure", result.saturation_pressure_pa, "Pa")
    yield ("Range selection", analysis.configuration.selection, "")
    if result.regression is not None:
        yield from _regression_rows(
            result.regression,
            reportable=result.surface_area_m2_g is not None,
            uptake_unit=result.uptake_unit,
            line_unit=result.bet_transform_unit,
        )
    yield ("n(1 - p/p₀) rises up to", result.rising_limit, "p/p₀")
    yield ("Ranges tested", result.search.evaluated_range_count, "")
    yield ("Ranges meeting every criterion", result.search.valid_range_count, "")
    yield ("Lowest area of those ranges", result.search.area_min_m2_g, "m²/g")
    yield ("Highest area of those ranges", result.search.area_max_m2_g, "m²/g")
    for item in result.criteria:
        outcome = "Met" if item.passed else "Not met"
        yield (f"Criterion: {item.label}", f"{outcome}. {item.detail}", "")
    for caution in result.cautions:
        yield ("Caution", caution, "")
    for note in result.notes:
        yield ("Note", note, "")


###############################################################################
def _point_rows(analysis: BetAnalysisDetail) -> Iterator[Row]:
    result = analysis.result
    uptake, line = result.uptake_unit, result.bet_transform_unit
    yield (
        "Relative pressure p/p₀",
        "Pressure [Pa]",
        f"Uptake n [{uptake}]",
        f"x/(n(1-x)) [{line}]",
        f"n(1-x) [{uptake}]",
        "Used in fit",
        f"Fitted x/(n(1-x)) [{line}]",
        f"Residual x/(n(1-x)) [{line}]",
        f"Fitted uptake [{uptake}]",
        f"Residual uptake [{uptake}]",
        "Left out because",
    )
    for point in result.points:
        yield (
            point.relative_pressure,
            point.pressure_pa,
            point.uptake,
            point.bet_transform,
            point.rouquerol_transform,
            "yes" if point.used_in_fit else "no",
            point.fitted_bet_transform,
            point.bet_transform_residual,
            point.fitted_uptake,
            point.uptake_residual,
            point.excluded_reason,
        )


###############################################################################
def csv_document(analysis: BetAnalysisDetail) -> bytes:
    """Summary table, an empty line, then one row per measured point."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerows(_summary_rows(analysis))
    writer.writerow(())
    writer.writerows(_point_rows(analysis))
    # The byte order mark lets spreadsheet programs recognise the encoding.
    return buffer.getvalue().encode("utf-8-sig")


###############################################################################
def xlsx_document(analysis: BetAnalysisDetail) -> bytes:
    from openpyxl import Workbook  # deferred: only needed for this export

    workbook = Workbook(write_only=True)
    for title, rows, widths in (
        ("Summary", _summary_rows(analysis), (52, 60, 14, 16, 16, 16)),
        ("Points", _point_rows(analysis), (24,) * 11),
    ):
        sheet = workbook.create_sheet(title)
        for index, width in enumerate(widths):
            sheet.column_dimensions["ABCDEFGHIJK"[index]].width = width
        sheet.freeze_panes = "A2"
        for row in rows:
            sheet.append(row)
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()
