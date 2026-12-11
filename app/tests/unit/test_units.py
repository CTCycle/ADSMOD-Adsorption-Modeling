# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

import pytest

from server.common.units import (
    parse_number,
    BUILT_IN_UNIT_DETAILS,
    AmbiguousUnitError,
    CustomUnit,
    UnitCatalog,
    UnitConversionError,
    UnitRegistry,
    detect_header_unit,
    infer_decimal_separator,
)


###############################################################################
@pytest.mark.parametrize(
    ("unit", "value", "expected"),
    [
        ("µmol/g", 2.0, 0.002),
        ("mmol/kg", 5.0, 0.005),
        ("mol/g", 1.0, 1000.0),
        ("cm³(STP)/g", 22.41396954, 1.0),
        ("cm3(STP)/kg", 22413.96954, 1.0),
    ],
)
def test_catalog_uptake_units_convert_to_mol_per_kg(unit, value, expected) -> None:  # type: ignore[no-untyped-def]
    assert UnitRegistry.convert_uptake(value, unit).canonical_value == pytest.approx(
        expected
    )


###############################################################################
def test_mmhg_is_distinct_from_torr() -> None:
    assert UnitRegistry.pressure_unit("mmHg") == "mmHg"
    assert UnitRegistry.pressure_unit("Torr") == "torr"


###############################################################################
def test_every_catalog_entry_resolves_from_its_label() -> None:
    for detail in BUILT_IN_UNIT_DETAILS:
        assert UnitRegistry.resolve(detail.quantity, detail.label) == detail.symbol


###############################################################################
def test_custom_unit_without_factor_is_a_label_and_never_converts() -> None:
    catalog = UnitCatalog([CustomUnit("uptake", "mmol/cc")])

    assert catalog.custom_unit("uptake", " MMOL/CC ") is not None
    with pytest.raises(UnitConversionError, match="no conversion definition"):
        catalog.check("uptake", "mmol/cc")
    with pytest.raises(UnitConversionError, match="no conversion definition"):
        catalog.convert_uptake(1.0, "mmol/cc")


###############################################################################
def test_custom_unit_with_factor_converts_explicitly() -> None:
    catalog = UnitCatalog([CustomUnit("pressure", "cmHg", 1333.22387415)])

    result = catalog.convert_pressure(2.0, "cmhg", "absolute")

    assert result.canonical_value == pytest.approx(2666.4477483)
    assert "user-defined" in result.rule
    with pytest.raises(UnitConversionError):
        catalog.convert_pressure(0.5, "cmHg", "relative")


###############################################################################
def test_built_in_units_take_precedence_over_custom_labels() -> None:
    catalog = UnitCatalog([CustomUnit("uptake", "MMOL/G", 123.0)])

    assert catalog.convert_uptake(1.0, "mmol/g").canonical_value == 1.0


###############################################################################
def test_scientifically_distinct_units_do_not_merge() -> None:
    assert UnitRegistry.unit_key("mmol/g") != UnitRegistry.unit_key("mmol/kg")
    assert UnitRegistry.unit_key("mmol / g") == UnitRegistry.unit_key("MMOL/G")


###############################################################################
@pytest.mark.parametrize(
    ("unit", "expected"),
    [("MPa", "MPa"), ("Mpa", "MPa"), ("megapascal", "MPa"), ("mbar", "mbar")],
)
def test_prefix_case_selects_milli_or_mega(unit, expected) -> None:  # type: ignore[no-untyped-def]
    assert UnitRegistry.pressure_unit(unit) == expected


###############################################################################
@pytest.mark.parametrize("unit", ["mPa", "mpa", "MPA", "Mbar", "MBAR"])
def test_case_ambiguous_pressure_units_are_rejected(unit) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(AmbiguousUnitError):
        UnitRegistry.convert_pressure(1.0, unit, "absolute")


###############################################################################
@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("Pressure (MPa)", "MPa"),
        ("pressure_MPa", "MPa"),
        ("pressure_mbar", "mbar"),
        ("pressure_kpa", "kPa"),
        ("pressure (mpa)", None),
        ("PRESSURE_MPA", None),
    ],
)
def test_header_units_keep_prefix_case_and_whole_symbols(header, expected) -> None:  # type: ignore[no-untyped-def]
    assert detect_header_unit(header, "pressure") == expected


###############################################################################
@pytest.mark.parametrize(
    ("quantity", "factor"),
    [("pressure", 0.0), ("uptake", -1.0), ("temperature", 1.0)],
)
def test_invalid_custom_unit_definitions_are_rejected(quantity, factor) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(UnitConversionError):
        CustomUnit(quantity, "x", factor)


###############################################################################
def test_leading_zero_group_is_a_decimal_in_auto_detection() -> None:
    assert parse_number("0.100") == 0.1
    assert parse_number("-0,250") == -0.25
    with pytest.raises(ValueError, match="ambiguous"):
        parse_number("1.100")


###############################################################################
def test_one_deciding_value_resolves_the_decimal_separator_for_a_file() -> None:
    # "1.500" alone is ambiguous; "0.364" or "2.6667" prove a decimal point.
    assert infer_decimal_separator(["1.500", "0.364", "2.000"]) == "."
    assert infer_decimal_separator(["1.500", "2.6667"]) == "."
    assert infer_decimal_separator(["1,500", "0,25"]) == ","
    assert infer_decimal_separator(["1.234.567", "2"]) == ","
    assert infer_decimal_separator(["1,234.5", "1.500"]) == "."
    # No evidence, contradictory evidence, or delimited series keep per-value parsing.
    assert infer_decimal_separator(["1.500", "2.000", 3.5, None]) == "auto"
    assert infer_decimal_separator(["0.5", "0,5"]) == "auto"
    assert infer_decimal_separator(["1,5 2,5", "CO2_298"]) == "auto"


###############################################################################
def test_spaces_only_group_thousands() -> None:
    assert parse_number("1 234.5") == 1234.5
    assert parse_number("12 345 678") == 12345678.0
    assert parse_number("5 bar") == 5.0
    for text in ("1 2 3", "300 4", "1 2345", "1234 567"):
        with pytest.raises(ValueError, match="single numerical value"):
            parse_number(text)
