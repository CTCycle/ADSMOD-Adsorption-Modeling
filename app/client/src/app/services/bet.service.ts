// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { API_BASE_URL } from '../core/config/api-base-url';
import type {
    BetAdsorbate,
    BetAnalysisDetail,
    BetAnalysisList,
    BetAnalysisQuery,
    BetEvaluation,
    BetEvaluationRequest,
} from '../models/bet.model';
import { json, request, type ServiceResult } from './fitting.service';

export const fetchBetAdsorbates = (): Promise<ServiceResult<{ adsorbates: BetAdsorbate[] }>> => request('/bet/adsorbates');

export const evaluateBet = (payload: BetEvaluationRequest): Promise<ServiceResult<BetEvaluation>> =>
    request('/bet/evaluate', json('POST', payload));

export const saveBetAnalysis = (payload: BetEvaluationRequest & { name: string }): Promise<ServiceResult<BetAnalysisDetail>> =>
    request('/bet/analyses', json('POST', payload));

export const fetchBetAnalysis = (id: number): Promise<ServiceResult<BetAnalysisDetail>> => request(`/bet/analyses/${id}`);

export const deleteBetAnalysis = async (id: number): Promise<{ error: string | null }> =>
    ({ error: (await request(`/bet/analyses/${id}`, { method: 'DELETE' })).error });

export function fetchBetAnalyses(query: BetAnalysisQuery): Promise<ServiceResult<BetAnalysisList>> {
    const params = new URLSearchParams({
        sort: query.sort,
        direction: query.direction,
        page: String(query.page),
        page_size: String(query.pageSize),
    });
    if (query.query.trim()) params.set('query', query.query.trim());
    if (query.verdict) params.set('verdict', query.verdict);
    if (query.datasetId !== null) params.set('dataset_id', String(query.datasetId));
    return request(`/bet/analyses?${params.toString()}`);
}

export const betExportUrl = (id: number, format: 'csv' | 'xlsx'): string => `${API_BASE_URL}/bet/analyses/${id}/export?format=${format}`;
