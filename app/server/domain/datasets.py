# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from server.domain.canonical import ObservationBranch

BranchAssignment = Literal["explicit", "inferred"]

DatasetStructure = Literal["atomic", "aggregated", "mixed", "ambiguous"]
PressureBasis = Literal["absolute", "partial", "relative"]
UnitQuantity = Literal["pressure", "uptake", "temperature"]
ColumnRole = Literal[
    "experiment_id",
    "experiment_name",
    "pressure",
    "uptake",
    "adsorbate",
    "adsorbate_smiles",
    "adsorbent",
    "temperature",
    "pressure_unit",
    "uptake_unit",
    "temperature_unit",
    "uptake_stddev",
    "gas_mole_fraction",
    "saturation_pressure",
    "branch",
    "metadata",
    "ignore",
]


###############################################################################
class ImportIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    severity: Literal["error", "warning", "confirmation"]
    message: str
    column: str | None = None
    source_row: int | None = None
    experiment: str | None = None
    # Set when a row of a per-species uptake column failed, so the issue is
    # attributed to that species and not to other species of the same row.
    adsorbate: str | None = None
    remediation: str | None = None


###############################################################################
class ColumnDetection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    inferred_type: str
    sample_values: list[Any] = Field(default_factory=list)
    proposed_role: ColumnRole = "ignore"
    confidence: float = Field(ge=0, le=1)
    evidence: list[str] = Field(default_factory=list)
    detected_unit: str | None = None
    array_like: bool = False


###############################################################################
class WidePair(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pressure_column: str
    uptake_column: str


###############################################################################
class SpeciesColumn(BaseModel):
    """A per-species uptake column of a wide multi-species file."""

    model_config = ConfigDict(extra="forbid")

    uptake_column: str = Field(min_length=1)
    adsorbate: str = Field(min_length=1, max_length=255)
    mole_fraction_column: str | None = None


###############################################################################
class CustomUnitDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    quantity: UnitQuantity
    symbol: str = Field(min_length=1, max_length=64)
    factor_to_canonical: float | None = Field(default=None, gt=0, allow_inf_nan=False)


###############################################################################
class ImportMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(min_length=1, max_length=255)
    structure: Literal["atomic", "aggregated", "mixed"]
    column_roles: dict[str, ColumnRole]
    grouping_columns: list[str] = Field(default_factory=list)
    whole_file_grouping: bool = False
    constants: dict[str, str | float] = Field(default_factory=dict)
    unit_overrides: dict[str, str] = Field(default_factory=dict)
    unit_definitions: list[CustomUnitDefinition] = Field(default_factory=list)
    pressure_basis: PressureBasis
    decimal_separator: Literal["auto", ".", ","] = "auto"
    field_delimiter: str | None = None
    series_delimiter: str | None = Field(default=None, min_length=1, max_length=4)
    wide_pairs: list[WidePair] = Field(default_factory=list)
    species_columns: list[SpeciesColumn] = Field(default_factory=list)
    worksheet: str | int | None = None
    header_row: int = Field(default=0, ge=0)
    thousands_separator: str | None = None
    encoding: str = "utf-8"
    duplicate_policy: Literal["reject", "average"] = "reject"
    confirmed_issue_codes: list[str] = Field(default_factory=list)

    # -------------------------------------------------------------------------
    @model_validator(mode="after")
    def validate_unique_roles(self) -> ImportMapping:
        single_roles = {
            "pressure",
            "uptake",
            "temperature",
            "adsorbate_smiles",
            "pressure_unit",
            "uptake_unit",
            "temperature_unit",
            "uptake_stddev",
            "gas_mole_fraction",
            "saturation_pressure",
            "branch",
        }
        used: dict[str, str] = {}
        for column, role in self.column_roles.items():
            if role in single_roles and role in used:
                raise ValueError(
                    f"Columns '{used[role]}' and '{column}' are both mapped to '{role}'."
                )
            if role in single_roles:
                used[role] = column
        if self.species_columns:
            self._validate_species_columns()
        return self

    # -------------------------------------------------------------------------
    def _validate_species_columns(self) -> None:
        if len(self.species_columns) < 2:
            raise ValueError(
                "Wide species columns require at least two uptake columns."
            )
        if self.wide_pairs:
            raise ValueError(
                "Species columns cannot be combined with wide pressure pairs."
            )
        clashing = {"uptake", "adsorbate"} & (
            set(self.column_roles.values()) | set(self.constants)
        )
        if clashing:
            raise ValueError(
                "Species columns replace the uptake and adsorbate mappings; "
                f"remove {sorted(clashing)}."
            )
        columns = [item.uptake_column for item in self.species_columns]
        species = [item.adsorbate.strip().casefold() for item in self.species_columns]
        if len(set(columns)) != len(columns) or len(set(species)) != len(species):
            raise ValueError("Species columns must use distinct columns and species.")


###############################################################################
class ImportPreviewResponse(BaseModel):
    status: Literal["success"] = "success"
    filename: str
    source_sha256: str
    row_count: int
    column_count: int
    detected_structure: DatasetStructure
    structure_confidence: float = Field(ge=0, le=1)
    columns: list[ColumnDetection]
    preview_rows: list[dict[str, Any]]
    proposed_grouping_columns: list[str] = Field(default_factory=list)
    proposed_pressure_basis: PressureBasis | None = None
    proposed_species_columns: list[SpeciesColumn] = Field(default_factory=list)
    issues: list[ImportIssue] = Field(default_factory=list)
    guidance: list[str] = Field(default_factory=list)


###############################################################################
class NormalizedObservationPreview(BaseModel):
    adsorbate: str
    source_row: int | None
    pressure_original: float
    pressure_original_unit: str
    pressure_canonical: float
    pressure_canonical_unit: str
    branch: ObservationBranch
    uptake_original: float
    uptake_original_unit: str
    uptake_mol_kg: float
    gas_mole_fraction: float | None = None


###############################################################################
class NormalizedExperimentPreview(BaseModel):
    external_key: str
    name: str
    adsorbent: str
    adsorbates: list[str]
    temperature_k: float
    temperature_original: float
    temperature_original_unit: str
    pressure_basis: PressureBasis
    observation_count: int
    desorption_count: int = 0
    branch_assignment: BranchAssignment
    observations: list[NormalizedObservationPreview]


###############################################################################
class ImportIdentityPreview(BaseModel):
    kind: Literal["adsorbate", "adsorbent"]
    received_name: str
    canonical_name: str | None = None
    method: str
    identity_status: str
    needs_review: bool = False


###############################################################################
class ImportValidationResponse(BaseModel):
    status: Literal["valid", "invalid", "confirmation_required"]
    source_sha256: str
    structure: Literal["atomic", "aggregated", "mixed"]
    experiment_count: int
    observation_count: int
    experiments: list[NormalizedExperimentPreview]
    issues: list[ImportIssue]
    identities: list[ImportIdentityPreview] = Field(default_factory=list)


###############################################################################
class DatasetSummary(BaseModel):
    id: int
    name: str
    source: Literal["uploaded", "nist"]
    created_at: str
    last_update: str
    experiment_count: int
    observation_count: int
    edited_experiment_count: int = 0
    material_count: int = 0
    species_count: int = 0
    material_names: list[str] = Field(default_factory=list)
    species_names: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    description: str = ""


###############################################################################
class DatasetListResponse(BaseModel):
    status: Literal["success"] = "success"
    datasets: list[DatasetSummary] = Field(default_factory=list)


###############################################################################
class UnitOption(BaseModel):
    quantity: UnitQuantity
    symbol: str
    label: str
    name: str
    group: str
    note: str = ""
    aliases: list[str] = Field(default_factory=list)
    built_in: bool = True
    has_conversion: bool = True
    factor_to_canonical: float | None = None
    id: int | None = None


###############################################################################
class SupportedUnitsResponse(BaseModel):
    pressure: list[UnitOption]
    uptake: list[UnitOption]
    temperature: list[UnitOption]
    allowed_extensions: list[str]


###############################################################################
class CustomUnitRequest(CustomUnitDefinition):
    pass


###############################################################################
class CustomUnitResponse(BaseModel):
    status: Literal["success"] = "success"
    unit: UnitOption


###############################################################################
class DatasetImportResponse(BaseModel):
    status: Literal["success"] = "success"
    dataset: DatasetSummary
    validation: ImportValidationResponse


###############################################################################
class DatasetImportInspectionResponse(BaseModel):
    status: Literal["success"] = "success"
    dataset_id: int
    original_filename: str
    source_sha256: str
    source_structure: Literal["atomic", "aggregated", "mixed"]
    parser_version: str
    mapping: ImportMapping
    validation: ImportValidationResponse
    warnings: list[ImportIssue] = Field(default_factory=list)


###############################################################################
class ExperimentComponent(BaseModel):
    position: int
    adsorbate_id: int
    name: str


###############################################################################
class ExperimentSummary(BaseModel):
    id: int
    dataset_id: int
    external_key: str
    name: str
    adsorbent_id: int
    adsorbent: str
    adsorbates: list[str]
    components: list[ExperimentComponent] = Field(default_factory=list)
    temperature_k: float
    temperature_original: float | None = None
    temperature_original_unit: str | None = None
    pressure_basis: PressureBasis
    saturation_pressure_pa: float | None = None
    observation_count: int
    desorption_count: int = 0
    pressure_min: float | None = None
    pressure_max: float | None = None
    pressure_canonical_unit: str | None = None
    pressure_original_unit: str | None = None
    uptake_original_unit: str | None = None
    edited_at: str | None = None
    fitting_eligible: bool
    ineligibility_reason: str | None = None


###############################################################################
class ExperimentPage(BaseModel):
    status: Literal["success"] = "success"
    dataset_id: int
    offset: int
    limit: int
    total: int
    experiments: list[ExperimentSummary] = Field(default_factory=list)


###############################################################################
class ExperimentProvenance(BaseModel):
    source: str
    external_id: str
    source_url: str | None = None
    doi: list[str] = Field(default_factory=list)


###############################################################################
class ExperimentDetailResponse(BaseModel):
    status: Literal["success"] = "success"
    dataset_name: str
    experiment: ExperimentSummary
    conditions: dict[str, Any] = Field(default_factory=dict)
    provenance: list[ExperimentProvenance] = Field(default_factory=list)


###############################################################################
class DatasetImportSummary(BaseModel):
    original_filename: str
    source_structure: Literal["atomic", "aggregated", "mixed"]
    parser_version: str
    created_at: str


###############################################################################
class DatasetDetailResponse(BaseModel):
    status: Literal["success"] = "success"
    dataset: DatasetSummary
    provenance: dict[str, Any] = Field(default_factory=dict)
    latest_import: DatasetImportSummary | None = None


###############################################################################
class DatasetDeleteImpact(BaseModel):
    status: Literal["success"] = "success"
    dataset_id: int
    experiment_count: int
    observation_count: int
    fitting_session_count: int
    bet_analysis_count: int


###############################################################################
class ComponentUpdate(BaseModel):
    """Replace the species at one position of an experiment."""

    model_config = ConfigDict(extra="forbid")

    position: int = Field(ge=1)
    adsorbate_id: int = Field(ge=1)


###############################################################################
class ExperimentUpdate(BaseModel):
    """Experiment-level changes; omitted fields stay unchanged.

    The nullable `saturation_pressure_pa` is cleared only when sent explicitly
    as null.
    """

    model_config = ConfigDict(extra="forbid")

    id: int = Field(ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=255)
    adsorbent_id: int | None = Field(default=None, ge=1)
    temperature_original: float | None = None
    temperature_original_unit: str | None = Field(default=None, max_length=16)
    pressure_unit: str | None = Field(default=None, max_length=32)
    uptake_unit: str | None = Field(default=None, max_length=32)
    pressure_basis: PressureBasis | None = None
    saturation_pressure_pa: float | None = None
    components: list[ComponentUpdate] = Field(default_factory=list)


###############################################################################
class ObservationUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int = Field(ge=1)
    branch: ObservationBranch | None = None
    pressure_original: float | None = None
    uptake_original: float | None = None
    uptake_stddev_mol_kg: float | None = None
    gas_mole_fraction: float | None = None


###############################################################################
class DatasetUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=2000)
    tags: list[str] | None = Field(default=None, max_length=32)
    experiments: list[ExperimentUpdate] = Field(default_factory=list, max_length=10000)
    observations: list[ObservationUpdate] = Field(
        default_factory=list, max_length=100000
    )


###############################################################################
class DatasetEditIssue(BaseModel):
    scope: Literal["dataset", "experiment", "observation"]
    field: str
    message: str
    experiment_id: int | None = None
    observation_id: int | None = None


###############################################################################
class DatasetEditErrorDetail(BaseModel):
    message: str
    issues: list[DatasetEditIssue]


###############################################################################
class DatasetMutationResponse(BaseModel):
    status: Literal["success"] = "success"
    dataset: DatasetSummary


###############################################################################
class ObservationRow(BaseModel):
    id: int
    adsorbate_id: int
    source_row: int | None = None
    branch: ObservationBranch
    pressure_original: float
    pressure_original_unit: str
    pressure_canonical: float
    pressure_canonical_unit: str
    uptake_original: float
    uptake_original_unit: str
    uptake_mol_kg: float
    uptake_stddev_mol_kg: float | None = None
    gas_mole_fraction: float | None = None


###############################################################################
class ObservationPage(BaseModel):
    status: Literal["success"] = "success"
    dataset_id: int
    isotherm_id: int
    offset: int
    limit: int
    total: int
    rows: list[ObservationRow]
