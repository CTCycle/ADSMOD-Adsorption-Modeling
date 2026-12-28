# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from server.repositories.schemas.types import (
    JSONList,
    JSONMapping,
    UTCDateTime,
    normalize_identity,
)
from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    UniqueConstraint,
    true,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


###############################################################################
def utc_now() -> datetime:
    return datetime.now(timezone.utc)


###############################################################################
class Base(DeclarativeBase):
    pass


###############################################################################
class ApplicationSettingsRecord(Base):
    """Singleton user settings stored with the active application database."""

    __tablename__ = "application_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    datasets_allowed_extensions: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    datasets_column_detection_cutoff: Mapped[float] = mapped_column(
        Float, nullable=False
    )
    nist_parallel_tasks: Mapped[int] = mapped_column(Integer, nullable=False)
    public_data_request_timeout_seconds: Mapped[float] = mapped_column(
        Float, nullable=False
    )
    public_data_retry_attempts: Mapped[int] = mapped_column(Integer, nullable=False)
    public_data_retry_backoff_max_seconds: Mapped[float] = mapped_column(
        Float, nullable=False
    )
    public_data_pubchem_parallel_requests: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    public_data_cod_max_interactive_results: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    public_data_health_cache_ttl_seconds: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    public_data_sync_batch_size: Mapped[int] = mapped_column(Integer, nullable=False)
    public_data_sync_max_records_per_run: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    public_data_sync_max_concurrent_jobs: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    public_data_auto_resolve_uploaded_species: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=true()
    )
    public_data_sync_response_size_limit_bytes: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    public_data_sync_resume_on_startup: Mapped[bool] = mapped_column(
        Boolean, nullable=False
    )
    public_data_auto_sync_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False)
    public_data_auto_sync_categories: Mapped[list[str]] = mapped_column(
        JSON, nullable=False
    )
    public_data_auto_sync_interval_hours: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    public_data_auto_sync_fraction: Mapped[float] = mapped_column(Float, nullable=False)
    fitting_default_max_iterations: Mapped[int] = mapped_column(Integer, nullable=False)
    fitting_max_iterations_upper_bound: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    fitting_preview_row_limit: Mapped[int] = mapped_column(Integer, nullable=False)
    fitting_best_model_metric: Mapped[str] = mapped_column(String(32), nullable=False)
    jobs_polling_interval: Mapped[float] = mapped_column(Float, nullable=False)
    training_use_jit: Mapped[bool] = mapped_column(Boolean, nullable=False)
    training_jit_backend: Mapped[str] = mapped_column(String(32), nullable=False)
    training_use_mixed_precision: Mapped[bool] = mapped_column(Boolean, nullable=False)
    training_dataloader_workers: Mapped[int] = mapped_column(Integer, nullable=False)
    training_persistent_workers: Mapped[bool] = mapped_column(Boolean, nullable=False)
    updated_at: Mapped[str] = mapped_column(String(40), nullable=False)


###############################################################################
class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(255), nullable=False)
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    description: Mapped[str] = mapped_column(String, nullable=False, default="")
    tags: Mapped[list[Any]] = mapped_column(JSONList, nullable=False, default=list)
    provenance: Mapped[dict[str, Any]] = mapped_column(
        JSONMapping, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, onupdate=utc_now, nullable=False
    )

    imports: Mapped[list[DatasetImport]] = relationship(
        back_populates="dataset",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    isotherms: Mapped[list[Isotherm]] = relationship(
        back_populates="dataset",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )

    __table_args__ = (
        UniqueConstraint("normalized_name", name="uq_datasets_normalized_name"),
        CheckConstraint("source IN ('uploaded', 'nist')", name="ck_datasets_source"),
        CheckConstraint("length(normalized_name) > 0", name="ck_datasets_name"),
        Index("ix_datasets_source_created_at", "source", "created_at"),
    )

    # -------------------------------------------------------------------------
    def __init__(self, **kwargs: Any) -> None:
        if "normalized_name" not in kwargs and "name" in kwargs:
            kwargs["normalized_name"] = normalize_identity(str(kwargs["name"]))
        super().__init__(**kwargs)


###############################################################################
class DatasetImport(Base):
    __tablename__ = "dataset_imports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    original_filename: Mapped[str] = mapped_column(String(512), nullable=False)
    source_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    mapping_sha256: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    source_structure: Mapped[str] = mapped_column(String(16), nullable=False)
    parser_version: Mapped[str] = mapped_column(String(32), nullable=False)
    column_mapping: Mapped[dict[str, Any]] = mapped_column(JSONMapping, nullable=False)
    validation_result: Mapped[dict[str, Any]] = mapped_column(
        JSONMapping, nullable=False
    )
    warnings: Mapped[list[Any]] = mapped_column(JSONList, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, nullable=False
    )

    dataset: Mapped[Dataset] = relationship(back_populates="imports", lazy="raise")

    __table_args__ = (
        UniqueConstraint(
            "dataset_id", "source_sha256", name="uq_dataset_import_source"
        ),
        CheckConstraint(
            "source_structure IN ('atomic', 'aggregated', 'mixed')",
            name="ck_dataset_import_structure",
        ),
    )


###############################################################################
class CustomUnitRecord(Base):
    """User-defined unit label for one physical quantity.

    A NULL factor_to_canonical means the unit is a label only: values in it cannot
    be converted. Otherwise the factor converts to Pa (pressure) or mol/kg (uptake).
    """

    __tablename__ = "custom_units"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    quantity: Mapped[str] = mapped_column(String(16), nullable=False)
    symbol: Mapped[str] = mapped_column(String(64), nullable=False)
    normalized_symbol: Mapped[str] = mapped_column(String(64), nullable=False)
    factor_to_canonical: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, nullable=False
    )

    __table_args__ = (
        UniqueConstraint(
            "quantity", "normalized_symbol", name="uq_custom_units_quantity_symbol"
        ),
        CheckConstraint(
            "quantity IN ('pressure', 'uptake', 'temperature')",
            name="ck_custom_units_quantity",
        ),
        CheckConstraint(
            "factor_to_canonical IS NULL OR factor_to_canonical > 0",
            name="ck_custom_units_factor",
        ),
        CheckConstraint("length(normalized_symbol) > 0", name="ck_custom_units_symbol"),
    )


###############################################################################
class Adsorbate(Base):
    __tablename__ = "adsorbates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(255), nullable=False)
    inchi_key: Mapped[str | None] = mapped_column(String(27), unique=True)
    inchi: Mapped[str | None] = mapped_column(String)
    formula: Mapped[str | None] = mapped_column(String(255))
    molar_mass_g_mol: Mapped[float | None] = mapped_column(Float)
    smiles: Mapped[str | None] = mapped_column(String)
    identity_status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="provisional", server_default="provisional"
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, onupdate=utc_now, nullable=False
    )

    components: Mapped[list[IsothermComponent]] = relationship(
        back_populates="adsorbate", lazy="raise"
    )

    __table_args__ = (
        Index("ix_adsorbates_normalized_name", "normalized_name"),
        Index("ix_adsorbates_formula", "formula"),
        Index("ix_adsorbates_molar_mass", "molar_mass_g_mol"),
    )

    # -------------------------------------------------------------------------
    def __init__(self, **kwargs: Any) -> None:
        if "normalized_name" not in kwargs and "name" in kwargs:
            kwargs["normalized_name"] = normalize_identity(str(kwargs["name"]))
        super().__init__(**kwargs)


###############################################################################
class Adsorbent(Base):
    __tablename__ = "adsorbents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    key: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(255), nullable=False)
    external_identifier: Mapped[str | None] = mapped_column(String(255), unique=True)
    formula: Mapped[str | None] = mapped_column(String(255))
    molar_mass_g_mol: Mapped[float | None] = mapped_column(Float)
    smiles: Mapped[str | None] = mapped_column(String)
    identity_status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="provisional", server_default="provisional"
    )
    scope_dataset_id: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, onupdate=utc_now, nullable=False
    )

    isotherms: Mapped[list[Isotherm]] = relationship(
        back_populates="adsorbent", lazy="raise"
    )

    __table_args__ = (
        Index("ix_adsorbents_normalized_name", "normalized_name"),
        Index("ix_adsorbents_formula", "formula"),
    )

    # -------------------------------------------------------------------------
    def __init__(self, **kwargs: Any) -> None:
        if "normalized_name" not in kwargs and "name" in kwargs:
            kwargs["normalized_name"] = normalize_identity(str(kwargs["name"]))
        super().__init__(**kwargs)


###############################################################################
class Isotherm(Base):
    __tablename__ = "isotherms"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    external_key: Mapped[str] = mapped_column(String(255), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    adsorbent_id: Mapped[int] = mapped_column(
        ForeignKey("adsorbents.id", ondelete="RESTRICT"), nullable=False
    )
    adsorbent_source_name: Mapped[str | None] = mapped_column(String(255))
    temperature_original: Mapped[float] = mapped_column(Float, nullable=False)
    temperature_original_unit: Mapped[str] = mapped_column(String(16), nullable=False)
    temperature_k: Mapped[float] = mapped_column(Float, nullable=False)
    # 'absolute': system total pressure, shared by every species at a point.
    # 'partial': each species' own partial pressure, as supplied by the source.
    # 'relative': p/p0 of a single species (unit "1").
    pressure_basis: Mapped[str] = mapped_column(String(16), nullable=False)
    saturation_pressure_pa: Mapped[float | None] = mapped_column(Float)
    conditions: Mapped[dict[str, Any]] = mapped_column(
        JSONMapping, nullable=False, default=dict
    )
    provenance: Mapped[dict[str, Any]] = mapped_column(
        JSONMapping, nullable=False, default=dict
    )
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, onupdate=utc_now, nullable=False
    )
    edited_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    dataset: Mapped[Dataset] = relationship(back_populates="isotherms", lazy="raise")
    adsorbent: Mapped[Adsorbent] = relationship(
        back_populates="isotherms", lazy="raise"
    )
    components: Mapped[list[IsothermComponent]] = relationship(
        back_populates="isotherm",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )
    observations: Mapped[list[Observation]] = relationship(
        back_populates="isotherm",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )

    __table_args__ = (
        UniqueConstraint("dataset_id", "external_key", name="uq_isotherms_dataset_key"),
        CheckConstraint("temperature_k > 0", name="ck_isotherms_temperature"),
        CheckConstraint(
            "pressure_basis IN ('absolute', 'partial', 'relative')",
            name="ck_isotherms_pressure_basis",
        ),
        CheckConstraint(
            "saturation_pressure_pa IS NULL OR saturation_pressure_pa > 0",
            name="ck_isotherms_saturation_pressure",
        ),
        Index("ix_isotherms_dataset_name", "dataset_id", "name"),
        Index("ix_isotherms_adsorbent", "adsorbent_id"),
        Index("ix_isotherms_temperature", "temperature_k"),
        Index("ix_isotherms_dataset_edited", "dataset_id", "edited_at"),
    )


###############################################################################
class IsothermComponent(Base):
    """One adsorbate species taking part in an experiment."""

    __tablename__ = "isotherm_components"

    isotherm_id: Mapped[int] = mapped_column(
        ForeignKey("isotherms.id", ondelete="CASCADE"), primary_key=True
    )
    adsorbate_id: Mapped[int] = mapped_column(
        ForeignKey("adsorbates.id", ondelete="RESTRICT"), primary_key=True
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    source_name: Mapped[str | None] = mapped_column(String(255))

    isotherm: Mapped[Isotherm] = relationship(back_populates="components", lazy="raise")
    adsorbate: Mapped[Adsorbate] = relationship(
        back_populates="components", lazy="raise"
    )

    __table_args__ = (
        UniqueConstraint("isotherm_id", "position", name="uq_components_position"),
        CheckConstraint("position >= 1", name="ck_components_position"),
        Index("ix_components_adsorbate", "adsorbate_id"),
    )


###############################################################################
class Observation(Base):
    """One uptake of one species in one experiment on one branch at one pressure.

    `pressure_key` is the quantized canonical pressure
    (`domain.canonical.pressure_key`), so the identity
    (isotherm_id, adsorbate_id, branch, pressure_key) is enforced by the
    database. `branch` separates the adsorption and desorption branches of a
    hysteresis loop, so one pressure may hold one uptake per branch.
    """

    __tablename__ = "observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    isotherm_id: Mapped[int] = mapped_column(
        ForeignKey("isotherms.id", ondelete="CASCADE"), nullable=False
    )
    adsorbate_id: Mapped[int] = mapped_column(Integer, nullable=False)
    source_row: Mapped[int | None] = mapped_column(Integer)
    pressure_original: Mapped[float] = mapped_column(Float, nullable=False)
    pressure_original_unit: Mapped[str] = mapped_column(String(32), nullable=False)
    pressure_canonical: Mapped[float] = mapped_column(Float, nullable=False)
    pressure_canonical_unit: Mapped[str] = mapped_column(String(8), nullable=False)
    pressure_key: Mapped[int] = mapped_column(BigInteger, nullable=False)
    branch: Mapped[str] = mapped_column(
        String(16), nullable=False, default="adsorption", server_default="adsorption"
    )
    uptake_original: Mapped[float] = mapped_column(Float, nullable=False)
    uptake_original_unit: Mapped[str] = mapped_column(String(32), nullable=False)
    uptake_mol_kg: Mapped[float] = mapped_column(Float, nullable=False)
    uptake_stddev_mol_kg: Mapped[float | None] = mapped_column(Float)
    gas_mole_fraction: Mapped[float | None] = mapped_column(Float)
    conversion_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONMapping, nullable=False, default=dict
    )
    extra_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONMapping, nullable=False, default=dict
    )

    isotherm: Mapped[Isotherm] = relationship(
        back_populates="observations", lazy="raise"
    )

    __table_args__ = (
        ForeignKeyConstraint(
            ["isotherm_id", "adsorbate_id"],
            ["isotherm_components.isotherm_id", "isotherm_components.adsorbate_id"],
            ondelete="CASCADE",
            onupdate="CASCADE",
            name="fk_observations_component",
        ),
        UniqueConstraint(
            "isotherm_id",
            "adsorbate_id",
            "branch",
            "pressure_key",
            name="uq_observations_identity",
        ),
        CheckConstraint(
            "branch IN ('adsorption', 'desorption')", name="ck_observations_branch"
        ),
        CheckConstraint("pressure_canonical >= 0", name="ck_observations_pressure"),
        CheckConstraint("uptake_mol_kg >= 0", name="ck_observations_uptake"),
        CheckConstraint(
            "pressure_canonical_unit IN ('Pa', '1')",
            name="ck_observations_pressure_unit",
        ),
        CheckConstraint(
            "uptake_stddev_mol_kg IS NULL OR uptake_stddev_mol_kg > 0",
            name="ck_observations_uncertainty",
        ),
        CheckConstraint(
            "gas_mole_fraction IS NULL OR "
            "(gas_mole_fraction >= 0 AND gas_mole_fraction <= 1)",
            name="ck_observations_gas_fraction",
        ),
        Index(
            "ix_observations_species_pressure",
            "isotherm_id",
            "adsorbate_id",
            "branch",
            "pressure_canonical",
        ),
    )


###############################################################################
class FittingSession(Base):
    __tablename__ = "fitting_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    dataset_name: Mapped[str] = mapped_column(String(255), nullable=False)
    isotherm_ids: Mapped[list[Any]] = mapped_column(JSONList, nullable=False)
    input_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    optimizer: Mapped[str] = mapped_column(String(32), nullable=False)
    weighting: Mapped[str] = mapped_column(String(32), nullable=False)
    max_evaluations: Mapped[int] = mapped_column(Integer, nullable=False)
    pressure_display_unit: Mapped[str] = mapped_column(String(32), nullable=False)
    uptake_display_unit: Mapped[str] = mapped_column(String(32), nullable=False)
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONMapping, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    message: Mapped[str] = mapped_column(String, nullable=False, default="")
    log: Mapped[list[Any]] = mapped_column(JSONList, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    models: Mapped[list[FittingSessionModel]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
        order_by="FittingSessionModel.position",
    )
    results: Mapped[list[FitResult]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'completed', 'warning', 'failed', 'cancelled')",
            name="ck_fitting_sessions_status",
        ),
        CheckConstraint("max_evaluations > 0", name="ck_fitting_sessions_evaluations"),
        Index("ix_fitting_sessions_created", "created_at"),
        Index("ix_fitting_sessions_dataset", "dataset_id"),
    )


###############################################################################
class BetAnalysis(Base):
    """One saved BET surface area analysis, with the points it was calculated from."""

    __tablename__ = "bet_analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    dataset_id: Mapped[int] = mapped_column(
        ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False
    )
    dataset_name: Mapped[str] = mapped_column(String(255), nullable=False)
    # NULL once the experiment is gone; the stored result stays readable.
    isotherm_id: Mapped[int | None] = mapped_column(
        ForeignKey("isotherms.id", ondelete="SET NULL")
    )
    isotherm_name: Mapped[str] = mapped_column(String(255), nullable=False)
    adsorbent_name: Mapped[str] = mapped_column(String(255), nullable=False)
    input_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    method_version: Mapped[str] = mapped_column(String(16), nullable=False)
    configuration: Mapped[dict[str, Any]] = mapped_column(JSONMapping, nullable=False)
    verdict: Mapped[str] = mapped_column(String(16), nullable=False)
    # NULL when the analysis is invalid: there is then nothing to report.
    surface_area_m2_g: Mapped[float | None] = mapped_column(Float)
    monolayer_capacity_mol_kg: Mapped[float | None] = mapped_column(Float)
    c_constant: Mapped[float | None] = mapped_column(Float)
    r_squared: Mapped[float | None] = mapped_column(Float)
    result: Mapped[dict[str, Any]] = mapped_column(JSONMapping, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, nullable=False
    )

    __table_args__ = (
        CheckConstraint(
            "verdict IN ('valid', 'caution', 'invalid')",
            name="ck_bet_analyses_verdict",
        ),
        CheckConstraint(
            "verdict != 'invalid' OR surface_area_m2_g IS NULL",
            name="ck_bet_analyses_invalid_area",
        ),
        Index("ix_bet_analyses_created", "created_at"),
        Index("ix_bet_analyses_dataset", "dataset_id"),
        Index("ix_bet_analyses_isotherm", "isotherm_id"),
    )


###############################################################################
class FittingSessionModel(Base):
    __tablename__ = "fitting_session_models"

    session_id: Mapped[int] = mapped_column(
        ForeignKey("fitting_sessions.id", ondelete="CASCADE"), primary_key=True
    )
    model_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    position: Mapped[int] = mapped_column(Integer, nullable=False)

    session: Mapped[FittingSession] = relationship(
        back_populates="models", lazy="raise"
    )

    __table_args__ = (Index("ix_fitting_session_models_key", "model_key"),)


###############################################################################
class FitResult(Base):
    __tablename__ = "fit_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("fitting_sessions.id", ondelete="CASCADE"), nullable=False
    )
    isotherm_id: Mapped[int | None] = mapped_column(
        ForeignKey("isotherms.id", ondelete="SET NULL")
    )
    isotherm_name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    convergence_message: Mapped[str] = mapped_column(String, nullable=False, default="")
    function_evaluations: Mapped[int | None] = mapped_column(Integer)
    jacobian_rank: Mapped[int | None] = mapped_column(Integer)
    condition_number: Mapped[float | None] = mapped_column(Float)
    observation_count: Mapped[int] = mapped_column(Integer, nullable=False)
    parameter_count: Mapped[int] = mapped_column(Integer, nullable=False)
    sse: Mapped[float | None] = mapped_column(Float)
    rmse: Mapped[float | None] = mapped_column(Float)
    mae: Mapped[float | None] = mapped_column(Float)
    r_squared: Mapped[float | None] = mapped_column(Float)
    adjusted_r_squared: Mapped[float | None] = mapped_column(Float)
    chi_square: Mapped[float | None] = mapped_column(Float)
    aic: Mapped[float | None] = mapped_column(Float)
    aicc: Mapped[float | None] = mapped_column(Float)
    bic: Mapped[float | None] = mapped_column(Float)
    predicted_observations: Mapped[list[Any]] = mapped_column(JSONList, nullable=False)
    predicted_curve: Mapped[list[Any]] = mapped_column(JSONList, nullable=False)
    warnings: Mapped[list[Any]] = mapped_column(JSONList, nullable=False, default=list)
    rank: Mapped[int | None] = mapped_column(Integer)
    # Canonical units, parameter order of the model; NULL when undefined or stored by 4.0.x.
    parameter_covariance: Mapped[list[Any] | None] = mapped_column(JSONList)

    session: Mapped[FittingSession] = relationship(
        back_populates="results", lazy="raise"
    )
    parameters: Mapped[list[FitParameter]] = relationship(
        back_populates="result",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
    )

    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "isotherm_id",
            "model_name",
            name="uq_fit_results_session_model",
        ),
        CheckConstraint(
            "status IN ('success', 'warning', 'failed')",
            name="ck_fit_results_status",
        ),
        CheckConstraint("observation_count >= 0", name="ck_fit_results_observations"),
        CheckConstraint("parameter_count > 0", name="ck_fit_results_parameters"),
        Index("ix_fit_results_session_rank", "session_id", "isotherm_id", "rank"),
    )


###############################################################################
class FitParameter(Base):
    __tablename__ = "fit_parameters"

    result_id: Mapped[int] = mapped_column(
        ForeignKey("fit_results.id", ondelete="CASCADE"), primary_key=True
    )
    name: Mapped[str] = mapped_column(String(128), primary_key=True)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    value_canonical: Mapped[float] = mapped_column(Float, nullable=False)
    standard_error_canonical: Mapped[float | None] = mapped_column(Float)
    ci95_low_canonical: Mapped[float | None] = mapped_column(Float)
    ci95_high_canonical: Mapped[float | None] = mapped_column(Float)
    # The interval the solver searched; NULL when stored by an earlier version.
    lower_bound_canonical: Mapped[float | None] = mapped_column(Float)
    upper_bound_canonical: Mapped[float | None] = mapped_column(Float)
    unit_canonical: Mapped[str] = mapped_column(String(128), nullable=False)

    result: Mapped[FitResult] = relationship(back_populates="parameters", lazy="raise")

    __table_args__ = (
        UniqueConstraint("result_id", "position", name="uq_fit_parameters_position"),
        CheckConstraint("position >= 0", name="ck_fit_parameters_position"),
    )


###############################################################################
class TrainingSnapshot(Base):
    __tablename__ = "training_snapshots"

    snapshot_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, nullable=False
    )
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    snapshot_metadata: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONMapping, nullable=False, default=dict
    )
    rows: Mapped[list[TrainingSnapshotRow]] = relationship(
        back_populates="snapshot",
        cascade="all, delete-orphan",
        passive_deletes=True,
        lazy="raise",
        order_by="TrainingSnapshotRow.row_index",
    )

    __table_args__ = (
        CheckConstraint("row_count > 0", name="ck_training_snapshots_row_count"),
    )


###############################################################################
class TrainingSnapshotRow(Base):
    __tablename__ = "training_snapshot_rows"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    snapshot_id: Mapped[str] = mapped_column(
        ForeignKey("training_snapshots.snapshot_id", ondelete="CASCADE"), nullable=False
    )
    row_index: Mapped[int] = mapped_column(Integer, nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONMapping, nullable=False)

    snapshot: Mapped[TrainingSnapshot] = relationship(
        back_populates="rows", lazy="raise"
    )

    __table_args__ = (
        UniqueConstraint(
            "snapshot_id", "row_index", name="uq_training_snapshot_rows_index"
        ),
        CheckConstraint("row_index >= 0", name="ck_training_snapshot_rows_index"),
        Index("ix_training_snapshot_rows_snapshot_index", "snapshot_id", "row_index"),
    )


###############################################################################
class AdsorptionModelSetting(Base):
    """User-configured global defaults and availability for one adsorption model."""

    __tablename__ = "adsorption_model_settings"

    model_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    parameter_bounds: Mapped[dict[str, Any]] = mapped_column(
        JSONMapping, nullable=False, default=dict
    )
    updated_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utc_now, onupdate=utc_now, nullable=False
    )


__all__ = [
    "AdsorptionModelSetting",
    "Adsorbate",
    "Adsorbent",
    "Base",
    "Dataset",
    "DatasetImport",
    "FitParameter",
    "FitResult",
    "FittingSession",
    "FittingSessionModel",
    "Isotherm",
    "IsothermComponent",
    "Observation",
    "TrainingSnapshot",
    "TrainingSnapshotRow",
]
