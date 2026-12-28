// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { DatePipe } from '@angular/common';
import { Component, DestroyRef, OnInit, computed, inject, signal } from '@angular/core';
import { RouterLink } from '@angular/router';
import { CoreWorkspaceStore } from '../../../core/state/core-workspace.store';
import type { BetAnalysisList, BetAnalysisQuery, BetAnalysisSort, BetAnalysisSummary, BetVerdict } from '../../../models/bet.model';
import { deleteBetAnalysis, fetchBetAnalyses } from '../../../services/bet.service';
import { ConfirmDialogComponent } from '../../../shared/components/confirm-dialog/confirm-dialog.component';
import { DataPaginationComponent } from '../../../shared/components/data-pagination/data-pagination.component';
import { IconComponent } from '../../../shared/components/icon/icon.component';
import { formatValue } from '../../dashboards/dashboard-charts';
import { VERDICT_LABELS } from './bet-result.component';

const SORT_OPTIONS = [
    { value: 'created_at:desc', label: 'Newest first' },
    { value: 'created_at:asc', label: 'Oldest first' },
    { value: 'name:asc', label: 'Name A–Z' },
    { value: 'surface_area_m2_g:desc', label: 'Largest area' },
    { value: 'surface_area_m2_g:asc', label: 'Smallest area' },
];
const INITIAL_QUERY: BetAnalysisQuery = { query: '', verdict: null, datasetId: null, sort: 'created_at', direction: 'desc', page: 1, pageSize: 20 };
/** The fitting list already styles these states; only the words differ. */
const VERDICT_STATUS: Record<BetVerdict, string> = { valid: 'completed', caution: 'warning', invalid: 'failed' };

/** Saved BET analyses with filtering and pagination. */
@Component({
    selector: 'adsmod-bet-list',
    standalone: true,
    imports: [ConfirmDialogComponent, DataPaginationComponent, DatePipe, IconComponent, RouterLink],
    template: `
        <section class="sessions" aria-labelledby="bet-list-title">
            <header class="sessions-head">
                <h2 id="bet-list-title">BET analyses @if (list(); as list) { <span class="sessions-count">{{ list.total }}</span> }</h2>
            </header>

            <div class="sessions-tools" role="search">
                <input type="search" aria-label="Search analyses by name" placeholder="Search analyses" [value]="query().query" (input)="onSearch($any($event.target).value)" />
                <select class="select-input" aria-label="Filter by verdict" [value]="query().verdict ?? ''" (change)="update({ verdict: $any($event.target).value || null })">
                    <option value="">All verdicts</option>
                    @for (verdict of verdicts; track verdict) {
                        <option [value]="verdict">{{ verdictLabels[verdict] }}</option>
                    }
                </select>
                <select class="select-input" aria-label="Filter by dataset" (change)="setDataset($any($event.target).value)">
                    <option value="">Any dataset</option>
                    @for (dataset of workspace.datasets(); track dataset.id) {
                        <option [value]="dataset.id" [selected]="dataset.id === query().datasetId">{{ dataset.name }}</option>
                    }
                </select>
                <select class="select-input" aria-label="Sort analyses" (change)="setSort($any($event.target).value)">
                    @for (option of sortOptions; track option.value) {
                        <option [value]="option.value">{{ option.label }}</option>
                    }
                </select>
                <a class="button primary" routerLink="/modeling/bet/new"><adsmod-icon name="plus" /> New analysis</a>
            </div>

            @if (error()) {
                <div class="inline-error" role="alert">
                    <span>{{ error() }}</span>
                    <button class="button secondary" type="button" (click)="load()">Retry</button>
                </div>
            }
            @if (list(); as list) {
                @if (!list.items.length) {
                    <div class="sessions-empty" role="status">
                        @if (filtered()) {
                            <strong>No analyses match the current filters.</strong>
                            <button class="button quiet" type="button" (click)="clearFilters()">Clear filters</button>
                        } @else {
                            <strong>No BET analyses yet</strong>
                            <span>Start one to calculate the surface area of an adsorbent from a measured isotherm.</span>
                        }
                    </div>
                } @else {
                    <div class="sessions-table-wrap">
                        <table class="sessions-table">
                            <caption class="sr-only">BET analyses</caption>
                            <thead>
                                <tr>
                                    <th scope="col" class="col-toggle"></th>
                                    <th scope="col">Name</th>
                                    <th scope="col">Adsorbent</th>
                                    <th scope="col">Created</th>
                                    <th scope="col" class="num">Area (m²/g)</th>
                                    <th scope="col" class="num">C</th>
                                    <th scope="col">Verdict</th>
                                    <th scope="col" class="col-actions"><span class="sr-only">Actions</span></th>
                                </tr>
                            </thead>
                            <tbody>
                                @for (item of list.items; track item.id) {
                                    <tr class="session-row">
                                        <td class="col-toggle"></td>
                                        <td data-label="Name"><a class="session-name" [routerLink]="['/modeling/bet', item.id]" [title]="item.name">{{ item.name }}</a><span class="session-dataset">{{ item.dataset_name }} · {{ item.isotherm_name }}</span></td>
                                        <td data-label="Adsorbent">{{ item.adsorbent }}</td>
                                        <td data-label="Created" class="nowrap">{{ item.created_at | date: 'medium' }}</td>
                                        <td data-label="Area (m²/g)" class="num">{{ value(item.surface_area_m2_g) }}</td>
                                        <td data-label="C" class="num">{{ value(item.c_constant) }}</td>
                                        <td data-label="Verdict"><span class="session-status" [attr.data-status]="verdictStatus[item.verdict]">{{ verdictLabels[item.verdict] }}</span>@if (item.stale) { <span class="session-stale" title="The experiment changed after this analysis was saved">Stale</span> }</td>
                                        <td class="col-actions">
                                            <a class="button quiet icon-button" [routerLink]="['/modeling/bet', item.id]" title="Open analysis" [attr.aria-label]="'Open ' + item.name"><adsmod-icon name="eye" /></a>
                                            <button class="button quiet danger icon-button" type="button" title="Delete analysis" [attr.aria-label]="'Delete ' + item.name" (click)="deleteTarget.set(item)"><adsmod-icon name="trash" /></button>
                                        </td>
                                    </tr>
                                }
                            </tbody>
                        </table>
                    </div>
                    <adsmod-data-pagination
                        [page]="query().page"
                        [pageSize]="query().pageSize"
                        [pageSizes]="[10, 20, 50]"
                        [total]="list.total"
                        [itemLabel]="list.total === 1 ? 'analysis' : 'analyses'"
                        (pageChange)="update({ page: $event })"
                        (pageSizeChange)="update({ pageSize: $event })"
                    />
                }
            } @else if (!error()) {
                <p class="sessions-empty" role="status">Loading BET analyses…</p>
            }
        </section>

        <adsmod-confirm-dialog
            [open]="deleteTarget() !== null"
            title="Delete BET analysis"
            [message]="'Delete “' + (deleteTarget()?.name ?? '') + '”? The dataset and its experiments are kept.'"
            confirmLabel="Delete analysis"
            (confirmed)="confirmDelete()"
            (closed)="deleteTarget.set(null)"
        />
    `,
    styleUrl: '../fitting/sessions-view.component.css',
    // The first column only holds a toggle in the fitting list this style sheet comes from.
    styles: [`
        .col-toggle { display: none !important; }
        .sessions-tools { grid-template-columns: minmax(0, 1fr) auto auto auto auto; }
        @media (max-width: 900px) { .sessions-tools { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
        @media (max-width: 700px) { .session-row { grid-template-columns: 0 minmax(0, 1fr) auto; } }
    `],
})
export class BetListComponent implements OnInit {
    protected readonly workspace = inject(CoreWorkspaceStore);
    protected readonly verdictLabels = VERDICT_LABELS;
    protected readonly verdictStatus = VERDICT_STATUS;
    protected readonly verdicts = Object.keys(VERDICT_LABELS) as BetVerdict[];
    protected readonly sortOptions = SORT_OPTIONS;
    protected readonly value = formatValue;
    protected readonly query = signal<BetAnalysisQuery>(INITIAL_QUERY);
    protected readonly list = signal<BetAnalysisList | null>(null);
    protected readonly error = signal<string | null>(null);
    protected readonly deleteTarget = signal<BetAnalysisSummary | null>(null);
    protected readonly filtered = computed(() => Boolean(this.query().query.trim() || this.query().verdict || this.query().datasetId !== null));
    private searchTimer: ReturnType<typeof setTimeout> | null = null;
    private latest = 0;

    constructor() {
        inject(DestroyRef).onDestroy(() => {
            this.latest = -1;
            if (this.searchTimer) clearTimeout(this.searchTimer);
        });
    }

    ngOnInit(): void {
        void this.load();
    }

    protected async load(): Promise<void> {
        const ticket = ++this.latest;
        const result = await fetchBetAnalyses(this.query());
        if (ticket !== this.latest) return;
        this.error.set(result.error ? `BET analyses could not be loaded: ${result.error}` : null);
        if (result.data) this.list.set(result.data);
    }

    protected update(change: Partial<BetAnalysisQuery>): void {
        this.query.update((query) => ({ ...query, page: 1, ...change }));
        void this.load();
    }

    protected onSearch(value: string): void {
        if (this.searchTimer) clearTimeout(this.searchTimer);
        this.searchTimer = setTimeout(() => this.update({ query: value }), 250);
    }

    protected setDataset(value: string): void {
        this.update({ datasetId: value ? Number(value) : null });
    }

    protected setSort(value: string): void {
        const [sort, direction] = value.split(':') as [BetAnalysisSort, 'asc' | 'desc'];
        this.update({ sort, direction });
    }

    protected clearFilters(): void {
        this.update({ query: '', verdict: null, datasetId: null });
    }

    protected async confirmDelete(): Promise<void> {
        const target = this.deleteTarget();
        this.deleteTarget.set(null);
        if (!target) return;
        const { error } = await deleteBetAnalysis(target.id);
        if (error) {
            this.error.set(`“${target.name}” could not be deleted: ${error}`);
            return;
        }
        const lastOnPage = this.list()?.items.length === 1 && this.query().page > 1;
        this.update({ page: this.query().page - (lastOnPage ? 1 : 0) });
    }
}
