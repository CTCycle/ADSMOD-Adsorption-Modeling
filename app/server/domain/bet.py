# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BetVerdict = Literal["valid", "caution", "invalid"]
BetAdsorbateKey = Literal[
    "nitrogen", "argon", "krypton", "carbon_dioxide", "xenon", "other"
]


###############################################################################
class BetAdsorbate(BaseModel):
    """Reference properties of one adsorptive at its usual measuring temperature."""

    key: BetAdsorbateKey
    name: str
    aliases: tuple[str, ...]
    # None when the literature gives no agreed value; the user must then supply one.
    cross_section_nm2: float | None
    temperature_k: float | None
    critical_temperature_k: float | None
    source: str


###############################################################################
class BetConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # None uses the gas recorded with the experiment.
    adsorbate: BetAdsorbateKey | None = None
    # None uses the reference value of the adsorbate.
    cross_section_nm2: float | None = Field(default=None, gt=0, le=5)
    # None uses the saturation pressure stored with the experiment.
    saturation_pressure: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    saturation_pressure_unit: str = Field(default="Pa", max_length=32)
    uptake_unit: str = Field(default="mmol/g", max_length=32)
    selection: Literal["automatic", "manual"] = "automatic"
    minimum_relative_pressure: float | None = Field(default=None, ge=0, lt=1)
    maximum_relative_pressure: float | None = Field(default=None, gt=0, le=1)

    # -------------------------------------------------------------------------
    @model_validator(mode="after")
    def validate_range(self) -> BetConfiguration:
        limits = (self.minimum_relative_pressure, self.maximum_relative_pressure)
        if self.selection == "automatic":
            if any(limit is not None for limit in limits):
                raise ValueError(
                    "Relative pressure limits apply only to a manual range selection."
                )
            return self
        lower, upper = limits
        if lower is None or upper is None:
            raise ValueError(
                "A manual range needs a minimum and a maximum relative pressure."
            )
        if lower >= upper:
            raise ValueError("The minimum relative pressure must be below the maximum.")
        return self


###############################################################################
class BetEstimate(BaseModel):
    """A regression result; the interval is None when it cannot be determined."""

    value: float
    standard_error: float | None = None
    ci95_low: float | None = None
    ci95_high: float | None = None


###############################################################################
class BetMetrics(BaseModel):
    r_squared: float | None
    rmse: float | None
    mae: float | None
    sse: float | None


###############################################################################
class BetRegression(BaseModel):
    """The fitted line and everything derived from it, whether or not it is valid."""

    minimum_relative_pressure: float
    maximum_relative_pressure: float
    point_count: int
    slope: BetEstimate
    intercept: BetEstimate
    monolayer_capacity: BetEstimate | None
    c_constant: BetEstimate | None
    surface_area_m2_g: BetEstimate | None
    # Read from the measured isotherm at the monolayer capacity, and 1/(sqrt(C)+1).
    monolayer_relative_pressure: float | None
    expected_monolayer_relative_pressure: float | None
    linear_metrics: BetMetrics
    uptake_metrics: BetMetrics | None


###############################################################################
class BetCriterion(BaseModel):
    key: str
    label: str
    passed: bool
    detail: str


###############################################################################
class BetRangeSearch(BaseModel):
    """How strongly the result depends on the choice of range."""

    evaluated_range_count: int
    valid_range_count: int
    minimum_points: int
    area_min_m2_g: float | None
    area_max_m2_g: float | None


###############################################################################
class BetPoint(BaseModel):
    relative_pressure: float
    pressure_pa: float | None
    uptake: float
    bet_transform: float | None
    rouquerol_transform: float | None
    used_in_fit: bool
    excluded_reason: str | None = None
    fitted_bet_transform: float | None = None
    bet_transform_residual: float | None = None
    fitted_uptake: float | None = None
    uptake_residual: float | None = None


###############################################################################
class BetCurve(BaseModel):
    relative_pressure: list[float]
    uptake: list[float]


###############################################################################
class BetResult(BaseModel):
    method_version: str
    verdict: BetVerdict
    summary: str
    # None for an invalid analysis: its number stays in `regression` as a diagnostic.
    surface_area_m2_g: BetEstimate | None
    regression: BetRegression | None
    criteria: list[BetCriterion]
    cautions: list[str]
    notes: list[str]
    adsorbate: BetAdsorbateKey
    adsorbate_name: str
    cross_section_nm2: float
    cross_section_source: str
    temperature_k: float
    saturation_pressure_pa: float | None
    uptake_unit: str
    bet_transform_unit: str
    # Relative pressure up to which n(1 - p/p0) keeps rising.
    rising_limit: float | None
    search: BetRangeSearch
    points: list[BetPoint]
    curve: BetCurve | None


###############################################################################
class BetAdsorbatesResponse(BaseModel):
    status: Literal["success"] = "success"
    adsorbates: list[BetAdsorbate]


###############################################################################
class BetEvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: int = Field(ge=1)
    isotherm_id: int = Field(ge=1)
    configuration: BetConfiguration = Field(default_factory=BetConfiguration)


###############################################################################
class BetAnalysisCreate(BetEvaluationRequest):
    name: str = Field(min_length=1, max_length=120)

    # -------------------------------------------------------------------------
    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("The analysis name must not be blank.")
        return value.strip()


###############################################################################
class BetEvaluation(BaseModel):
    """An analysis that has been calculated but not saved."""

    status: Literal["success"] = "success"
    dataset_name: str
    isotherm_name: str
    adsorbent: str
    adsorbate: str
    result: BetResult


###############################################################################
class BetAnalysisSummary(BaseModel):
    id: int
    name: str
    dataset_id: int
    dataset_name: str
    isotherm_id: int | None
    isotherm_name: str
    adsorbent: str
    verdict: BetVerdict
    # None for an invalid analysis.
    surface_area_m2_g: float | None
    c_constant: float | None
    created_at: str
    # True when the experiment changed or was removed after the analysis.
    stale: bool


###############################################################################
class BetAnalysisListResponse(BaseModel):
    status: Literal["success"] = "success"
    items: list[BetAnalysisSummary]
    total: int
    page: int
    page_size: int


###############################################################################
class BetAnalysisDetail(BetAnalysisSummary):
    status: Literal["success"] = "success"
    stale_reason: str | None
    configuration: BetConfiguration
    result: BetResult
