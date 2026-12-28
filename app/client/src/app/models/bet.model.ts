// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

export type BetVerdict = 'valid' | 'caution' | 'invalid';
export type BetSelection = 'automatic' | 'manual';
export type BetAnalysisSort = 'created_at' | 'name' | 'surface_area_m2_g';

export interface BetAdsorbate {
    key: string;
    name: string;
    aliases: string[];
    cross_section_nm2: number | null;
    temperature_k: number | null;
    critical_temperature_k: number | null;
    source: string;
}

/** Null means "use the value recorded with the experiment, or the reference value". */
export interface BetConfiguration {
    adsorbate: string | null;
    cross_section_nm2: number | null;
    saturation_pressure: number | null;
    saturation_pressure_unit: string;
    uptake_unit: string;
    selection: BetSelection;
    minimum_relative_pressure: number | null;
    maximum_relative_pressure: number | null;
}

export interface BetEstimate {
    value: number;
    standard_error: number | null;
    ci95_low: number | null;
    ci95_high: number | null;
}

export interface BetMetrics {
    r_squared: number | null;
    rmse: number | null;
    mae: number | null;
    sse: number | null;
}

export interface BetRegression {
    minimum_relative_pressure: number;
    maximum_relative_pressure: number;
    point_count: number;
    slope: BetEstimate;
    intercept: BetEstimate;
    monolayer_capacity: BetEstimate | null;
    c_constant: BetEstimate | null;
    surface_area_m2_g: BetEstimate | null;
    monolayer_relative_pressure: number | null;
    expected_monolayer_relative_pressure: number | null;
    linear_metrics: BetMetrics;
    uptake_metrics: BetMetrics | null;
}

export interface BetCriterion {
    key: string;
    label: string;
    passed: boolean;
    detail: string;
}

export interface BetPoint {
    relative_pressure: number;
    pressure_pa: number | null;
    uptake: number;
    bet_transform: number | null;
    rouquerol_transform: number | null;
    used_in_fit: boolean;
    excluded_reason: string | null;
    fitted_bet_transform: number | null;
    bet_transform_residual: number | null;
    fitted_uptake: number | null;
    uptake_residual: number | null;
}

export interface BetResult {
    method_version: string;
    verdict: BetVerdict;
    summary: string;
    /** Null for an invalid analysis: the number stays in `regression` as a diagnostic. */
    surface_area_m2_g: BetEstimate | null;
    regression: BetRegression | null;
    criteria: BetCriterion[];
    cautions: string[];
    notes: string[];
    adsorbate: string;
    adsorbate_name: string;
    cross_section_nm2: number;
    cross_section_source: string;
    temperature_k: number;
    saturation_pressure_pa: number | null;
    uptake_unit: string;
    bet_transform_unit: string;
    rising_limit: number | null;
    search: {
        evaluated_range_count: number;
        valid_range_count: number;
        minimum_points: number;
        area_min_m2_g: number | null;
        area_max_m2_g: number | null;
    };
    points: BetPoint[];
    curve: { relative_pressure: number[]; uptake: number[] } | null;
}

export interface BetEvaluationRequest {
    dataset_id: number;
    isotherm_id: number;
    configuration: BetConfiguration;
}

export interface BetEvaluation {
    dataset_name: string;
    isotherm_name: string;
    adsorbent: string;
    adsorbate: string;
    result: BetResult;
}

export interface BetAnalysisSummary {
    id: number;
    name: string;
    dataset_id: number;
    dataset_name: string;
    isotherm_id: number | null;
    isotherm_name: string;
    adsorbent: string;
    verdict: BetVerdict;
    surface_area_m2_g: number | null;
    c_constant: number | null;
    created_at: string;
    stale: boolean;
}

export interface BetAnalysisDetail extends BetAnalysisSummary {
    stale_reason: string | null;
    configuration: BetConfiguration;
    result: BetResult;
}

export interface BetAnalysisList {
    items: BetAnalysisSummary[];
    total: number;
    page: number;
    page_size: number;
}

export interface BetAnalysisQuery {
    query: string;
    verdict: BetVerdict | null;
    datasetId: number | null;
    sort: BetAnalysisSort;
    direction: 'asc' | 'desc';
    page: number;
    pageSize: number;
}
