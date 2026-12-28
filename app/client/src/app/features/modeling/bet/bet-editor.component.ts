// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { Component, DestroyRef, OnInit, computed, effect, inject, signal } from '@angular/core';
import { ActivatedRoute, Router, RouterLink } from '@angular/router';
import { CoreWorkspaceStore } from '../../../core/state/core-workspace.store';
import type { BetAdsorbate, BetConfiguration, BetEvaluation, BetEvaluationRequest, BetSelection } from '../../../models/bet.model';
import type { ExperimentPage, ExperimentSummary, UnitOption } from '../../../models/dataset.model';
import { evaluateBet, fetchBetAdsorbates, fetchBetAnalysis, saveBetAnalysis } from '../../../services/bet.service';
import { fetchDatasetConfiguration, fetchExperimentDetail, fetchExperiments } from '../../../services/dataset.service';
import { SegmentedControlComponent } from '../../../shared/components/segmented-control/segmented-control.component';
import { formatValue } from '../../dashboards/dashboard-charts';
import { formatNumber } from '../fitting/session-format';
import { BetResultComponent } from './bet-result.component';

const TYPING_DELAY_MS = 300;
const EXPERIMENT_LIMIT = 50;
const RELATIVE_UNITS = ['1', '%'];
const INITIAL_CONFIGURATION: BetConfiguration = {
    adsorbate: null,
    cross_section_nm2: null,
    saturation_pressure: null,
    saturation_pressure_unit: 'Pa',
    uptake_unit: 'mmol/g',
    selection: 'automatic',
    minimum_relative_pressure: null,
    maximum_relative_pressure: null,
};
const SELECTIONS: { value: BetSelection; label: string }[] = [
    { value: 'automatic', label: 'Automatic' },
    { value: 'manual', label: 'Manual' },
];

type NumericField = 'cross_section_nm2' | 'saturation_pressure' | 'minimum_relative_pressure' | 'maximum_relative_pressure';

/** Set up a BET analysis; the server recalculates it after every change until it is saved. */
@Component({
    selector: 'adsmod-bet-editor',
    standalone: true,
    imports: [BetResultComponent, RouterLink, SegmentedControlComponent],
    templateUrl: './bet-editor.component.html',
    styleUrl: './bet.css',
})
export class BetEditorComponent implements OnInit {
    private readonly route = inject(ActivatedRoute);
    private readonly router = inject(Router);
    protected readonly workspace = inject(CoreWorkspaceStore);
    protected readonly selections = SELECTIONS;
    protected readonly value = formatValue;
    protected readonly precise = formatNumber;
    protected readonly experimentLimit = EXPERIMENT_LIMIT;

    protected readonly datasetId = signal<number | null>(null);
    protected readonly search = signal('');
    protected readonly experiments = signal<ExperimentPage | null>(null);
    protected readonly experiment = signal<ExperimentSummary | null>(null);
    protected readonly configuration = signal<BetConfiguration>(INITIAL_CONFIGURATION);
    protected readonly adsorbates = signal<BetAdsorbate[]>([]);
    protected readonly pressureUnits = signal<UnitOption[]>([]);
    protected readonly uptakeUnits = signal<UnitOption[]>([]);
    protected readonly setupError = signal<string | null>(null);

    protected readonly evaluation = signal<BetEvaluation | null>(null);
    protected readonly evaluationError = signal<string | null>(null);
    protected readonly evaluating = signal(false);
    /** First of the two measurements clicked on the BET plot. */
    protected readonly firstPick = signal<number | null>(null);

    protected readonly name = signal('');
    protected readonly saving = signal(false);
    protected readonly saveError = signal<string | null>(null);

    /** Experiments to choose from; a preselected one is listed even when the search hides it. */
    protected readonly choices = computed(() => {
        const listed = this.experiments()?.experiments ?? [];
        const chosen = this.experiment();
        return chosen && !listed.some((item) => item.id === chosen.id) ? [chosen, ...listed] : listed;
    });
    protected readonly needsSaturationPressure = computed(() => this.experiment()?.pressure_basis !== 'relative');
    protected readonly adsorbateSource = computed(() => this.adsorbates().find((item) => item.key === this.configuration().adsorbate) ?? null);
    protected readonly rangeIncomplete = computed(() => {
        const { selection, minimum_relative_pressure: low, maximum_relative_pressure: high } = this.configuration();
        return selection === 'manual' && (low === null || high === null || low >= high);
    });
    private readonly request = computed<BetEvaluationRequest | null>(() => {
        const datasetId = this.datasetId();
        const experiment = this.experiment();
        if (datasetId === null || !experiment || this.rangeIncomplete()) return null;
        return { dataset_id: datasetId, isotherm_id: experiment.id, configuration: this.configuration() };
    });
    protected readonly canSave = computed(() => Boolean(this.evaluation() && !this.evaluating() && !this.evaluationError() && this.request() && this.name().trim() && !this.saving()));

    private evaluationTicket = 0;
    private experimentTicket = 0;
    private searchTimer: ReturnType<typeof setTimeout> | null = null;

    constructor() {
        effect((onCleanup) => {
            const request = this.request();
            // Any answer still on its way belongs to earlier settings.
            const ticket = ++this.evaluationTicket;
            this.evaluating.set(request !== null);
            if (!request) return;
            const timer = setTimeout(() => void this.evaluate(request, ticket), TYPING_DELAY_MS);
            onCleanup(() => clearTimeout(timer));
        });
        inject(DestroyRef).onDestroy(() => {
            this.evaluationTicket = -1;
            this.experimentTicket = -1;
            if (this.searchTimer) clearTimeout(this.searchTimer);
        });
    }

    async ngOnInit(): Promise<void> {
        const [adsorbates, units] = await Promise.all([fetchBetAdsorbates(), fetchDatasetConfiguration()]);
        this.setupError.set(adsorbates.error ?? units.error);
        this.adsorbates.set(adsorbates.data?.adsorbates ?? []);
        this.pressureUnits.set((units.data?.pressure ?? []).filter((unit) => unit.built_in && !RELATIVE_UNITS.includes(unit.symbol)));
        this.uptakeUnits.set((units.data?.uptake ?? []).filter((unit) => unit.built_in && unit.has_conversion));
        const source = Number(this.route.snapshot.queryParamMap.get('from'));
        if (Number.isInteger(source) && source > 0) await this.copyFrom(source);
    }

    private async copyFrom(analysisId: number): Promise<void> {
        const analysis = await fetchBetAnalysis(analysisId);
        if (!analysis.data || analysis.data.isotherm_id === null) {
            this.setupError.set(analysis.error ?? 'The experiment of that analysis no longer exists.');
            return;
        }
        const { dataset_id: datasetId, isotherm_id: isothermId, configuration, name } = analysis.data;
        const detail = await fetchExperimentDetail(datasetId, isothermId);
        if (!detail.data) {
            this.setupError.set(detail.error);
            return;
        }
        this.datasetId.set(datasetId);
        this.experiment.set(detail.data.experiment);
        this.configuration.set(configuration);
        this.name.set(`${name} (copy)`.slice(0, 120));
        await this.loadExperiments();
    }

    protected selectDataset(value: string): void {
        this.datasetId.set(value ? Number(value) : null);
        this.experiment.set(null);
        this.experiments.set(null);
        this.search.set('');
        this.clearResult();
        if (value) void this.loadExperiments();
    }

    protected onSearch(value: string): void {
        this.search.set(value);
        if (this.searchTimer) clearTimeout(this.searchTimer);
        this.searchTimer = setTimeout(() => void this.loadExperiments(), TYPING_DELAY_MS);
    }

    protected async loadExperiments(): Promise<void> {
        const datasetId = this.datasetId();
        if (datasetId === null) return;
        const ticket = ++this.experimentTicket;
        const result = await fetchExperiments(datasetId, 0, EXPERIMENT_LIMIT, { q: this.search().trim() });
        if (ticket !== this.experimentTicket) return;
        this.setupError.set(result.error);
        if (result.data) this.experiments.set(result.data);
    }

    /** Conditions belong to an experiment, so choosing another one starts from its own. */
    protected selectExperiment(value: string): void {
        const experiment = this.choices().find((item) => item.id === Number(value)) ?? null;
        this.experiment.set(experiment);
        this.clearResult();
        if (!experiment) return;
        this.configuration.set({
            ...INITIAL_CONFIGURATION,
            saturation_pressure_unit: this.knownUnit(this.pressureUnits(), experiment.pressure_original_unit) ?? 'Pa',
            uptake_unit: this.knownUnit(this.uptakeUnits(), experiment.uptake_original_unit) ?? 'mmol/g',
        });
        this.name.set(`${experiment.name} BET`.slice(0, 120));
    }

    private knownUnit(units: UnitOption[], symbol: string | null): string | null {
        return units.find((unit) => unit.symbol === symbol)?.symbol ?? null;
    }

    private clearResult(): void {
        this.evaluation.set(null);
        this.evaluationError.set(null);
        this.saveError.set(null);
        this.firstPick.set(null);
    }

    protected change(change: Partial<BetConfiguration>): void {
        this.configuration.update((configuration) => ({ ...configuration, ...change }));
    }

    protected setNumber(field: NumericField, text: string): void {
        const value = text.trim() === '' ? null : Number(text);
        this.change({ [field]: value !== null && Number.isFinite(value) ? value : null });
    }

    /** The cross-sectional area belongs to a gas, so another gas starts from its reference value. */
    protected setAdsorbate(key: string): void {
        this.change({ adsorbate: key || null, cross_section_nm2: null });
    }

    /** A manual selection starts from the range on screen, so it can be adjusted. */
    protected setSelection(selection: BetSelection): void {
        const regression = this.evaluation()?.result.regression;
        const manual = selection === 'manual';
        this.firstPick.set(null);
        this.change({
            selection,
            minimum_relative_pressure: manual ? (regression?.minimum_relative_pressure ?? null) : null,
            maximum_relative_pressure: manual ? (regression?.maximum_relative_pressure ?? null) : null,
        });
    }

    protected pick(pressure: number): void {
        const first = this.firstPick();
        if (first === null || first === pressure) {
            this.firstPick.set(pressure);
            return;
        }
        this.firstPick.set(null);
        this.change({
            selection: 'manual',
            minimum_relative_pressure: Math.min(first, pressure),
            maximum_relative_pressure: Math.max(first, pressure),
        });
    }

    private async evaluate(request: BetEvaluationRequest, ticket: number): Promise<void> {
        const result = await evaluateBet(request);
        if (ticket !== this.evaluationTicket) return;
        this.evaluating.set(false);
        this.evaluationError.set(result.error);
        this.evaluation.set(result.data);
    }

    protected async save(): Promise<void> {
        const request = this.request();
        if (!request || !this.canSave()) return;
        this.saving.set(true);
        const result = await saveBetAnalysis({ ...request, name: this.name().trim() });
        this.saving.set(false);
        this.saveError.set(result.error);
        if (result.data) await this.router.navigate(['/modeling/bet', result.data.id]);
    }
}
