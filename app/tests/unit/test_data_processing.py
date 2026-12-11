# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

import pandas as pd
import pytest
from pandas.api.types import is_string_dtype

from server.common.units import UnitRegistry
from server.common.utils.encoding import sanitize_dataframe_strings
from server.services.data.builder import DatasetBuilder, DatasetBuilderConfig
from server.services.data.conversion import PressureConversion, UptakeConversion
from server.services.data.sanitizer import AggregateDatasets, DataSanitizer


###############################################################################
def test_sanitize_dataframe_strings_handles_pandas_string_dtype() -> None:
    frame = pd.DataFrame({"name": ["zeolite\u200b-a", "na\u00a0y"]}).astype("string")

    sanitized = sanitize_dataframe_strings(frame)

    assert is_string_dtype(sanitized["name"])
    assert sanitized.loc[0, "name"] == "zeolite-a"
    assert sanitized.loc[1, "name"] == "na y"


###############################################################################
def test_pressure_conversion_returns_frame_without_unit_column() -> None:
    converter = PressureConversion()
    frame = pd.DataFrame({"pressure": [1.0], "pressure_units": ["bar"]})

    converted = converter.convert_pressure_units(frame)

    assert "pressure_units" not in converted.columns
    assert converted.loc[0, "pressure"] == 100000.0


###############################################################################
@pytest.mark.parametrize(
    "unit", ["Pa", "kPa", "MPa", "bar", "mbar", "atm", "torr", "mmhg", "psi"]
)
def test_pressure_conversion_uses_canonical_registry(unit: str) -> None:
    resolved = UnitRegistry.pressure_unit(unit)
    frame = pd.DataFrame({"pressure": [2.0], "pressure_units": [unit]})

    converted = PressureConversion().convert_pressure_units(frame)

    assert converted.loc[0, "pressure"] == 2.0 * UnitRegistry.PRESSURE_TO_PA[resolved]


###############################################################################
@pytest.mark.parametrize(
    "unit",
    [
        "mmol/g",
        "mol/kg",
        "mmol/kg",
        "mol/g",
        "mg/g",
        "g/g",
        "wt%",
        "g/100g",
        "g adsorbate / 100g adsorbent",
        "cm3(stp)/g",
        "ml(stp)/g",
    ],
)
def test_uptake_conversion_uses_canonical_registry(unit: str) -> None:
    frame = pd.DataFrame(
        {
            "adsorbed_amount": [2.0],
            "adsorption_units": [unit],
            "adsorbate_molecular_weight": [18.0],
        }
    )

    converted = UptakeConversion().convert_uptake_data(frame)
    expected = UnitRegistry.convert_uptake(2.0, unit, 18.0).canonical_value

    assert converted.loc[0, "adsorbed_amount"] == pytest.approx(expected)
    assert "adsorption_units" not in converted.columns


###############################################################################
def test_exclude_oob_values_uses_copy_safe_assignment() -> None:
    sanitizer = DataSanitizer({"max_pressure": 10, "max_uptake": 20})
    frame = pd.DataFrame(
        {
            "temperature": [300, -1],
            "pressure": [[0.0, 12_000_000.0, 5.0], [1.0]],
            "adsorbed_amount": [[1.0, 2.0, 30.0], [1.0]],
        }
    )

    filtered = sanitizer.exclude_OOB_values(frame)

    assert len(filtered) == 1
    assert filtered.iloc[0]["pressure"] == [0.0]
    assert filtered.iloc[0]["adsorbed_amount"] == [1.0]
    assert frame.loc[0, "pressure"] == [0.0, 12_000_000.0, 5.0]


###############################################################################
def test_aggregate_preserves_uploaded_adsorbate_features() -> None:
    frame = pd.DataFrame(
        {
            "filename": ["uploaded:qa-smiles-298"] * 2,
            "temperature": [298.15, 298.15],
            "adsorbent_name": ["activated carbon"] * 2,
            "adsorbate_name": ["co2"] * 2,
            "adsorbate_molecular_weight": [44.01, 44.01],
            "adsorbate_SMILE": ["O=C=O", "O=C=O"],
            "pressure_units": ["Pa", "Pa"],
            "adsorption_units": ["mol/kg", "mol/kg"],
            "pressure": [10000.0, 20000.0],
            "adsorbed_amount": [0.1, 0.2],
        }
    )

    aggregated = AggregateDatasets({}).aggregate_adsorption_measurements(frame)

    assert aggregated.loc[0, "adsorbate_SMILE"] == "O=C=O"
    assert aggregated.loc[0, "adsorbate_molecular_weight"] == 44.01


###############################################################################
def test_aggregate_excludes_multi_adsorbate_experiments() -> None:
    frame = pd.DataFrame(
        {
            "filename": ["mix"] * 2 + ["pure"] * 2,
            "temperature": [298.15] * 4,
            "adsorbent_name": ["carbon"] * 4,
            "adsorbate_name": ["co2", "n2", "co2", "co2"],
            "adsorbate_molecular_weight": [44.01, 28.0, 44.01, 44.01],
            "adsorbate_SMILE": ["O=C=O", "N#N", "O=C=O", "O=C=O"],
            "pressure_units": ["Pa"] * 4,
            "adsorption_units": ["mol/kg"] * 4,
            "pressure": [1.0, 2.0, 1.0, 2.0],
            "adsorbed_amount": [0.1, 0.2, 0.1, 0.2],
        }
    )

    aggregated = AggregateDatasets({}).aggregate_adsorption_measurements(frame)

    assert aggregated["filename"].tolist() == ["pure"]


###############################################################################
class _UnsavedBuilder(DatasetBuilder):
    def save_training_dataset(
        self, training_data: pd.DataFrame, dataset_hash: str
    ) -> None:
        pass

    def save_training_metadata(self, metadata: object) -> None:  # type: ignore[override]
        pass


###############################################################################
def test_dataset_build_reports_experiments_left_out_by_the_split() -> None:
    # Two experiments share one adsorbate-adsorbent pair; the other two pairs
    # occur once and cannot be stratified, so the split drops them.
    experiments = [
        ("a", "co2", "carbon", "O=C=O"),
        ("b", "co2", "carbon", "O=C=O"),
        ("c", "n2", "13x", "N#N"),
        ("d", "ch4", "mof-5", "C"),
    ]
    rows = [
        {
            "filename": name,
            "temperature": 298.15,
            "adsorbent_name": adsorbent,
            "adsorbate_name": adsorbate,
            "adsorbate_molecular_weight": 44.0,
            "adsorbate_SMILE": smiles,
            "pressure_units": "Pa",
            "adsorption_units": "mol/kg",
            "pressure": pressure,
            "adsorbed_amount": pressure / 1e5,
        }
        for name, adsorbate, adsorbent, smiles in experiments
        for pressure in (1e4, 5e4, 1e5)
    ]
    builder = _UnsavedBuilder(
        DatasetBuilderConfig(),
        serializer=None,  # type: ignore[arg-type]
        dataset_label="qa",
    )

    result = builder.build_training_dataset(pd.DataFrame(rows))

    assert result["success"] is True
    assert result["total_samples"] == 2
    assert result["exclusions"] == (
        "2 of 4 experiments were excluded: 2 with an adsorbate-adsorbent pair "
        "found in no other experiment (the train/validation split needs at least two)."
    )
