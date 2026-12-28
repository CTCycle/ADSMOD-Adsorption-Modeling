// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { DatePipe } from '@angular/common';
import { Component, OnInit, inject, signal } from '@angular/core';
import { ActivatedRoute, RouterLink } from '@angular/router';
import type { BetAnalysisDetail } from '../../../models/bet.model';
import { betExportUrl, fetchBetAnalysis } from '../../../services/bet.service';
import { BetResultComponent } from './bet-result.component';

/** One saved BET analysis with its export options. */
@Component({
    selector: 'adsmod-bet-analysis',
    standalone: true,
    imports: [BetResultComponent, DatePipe, RouterLink],
    template: `
        <a class="back-link" routerLink="/modeling/bet">← BET analyses</a>
        @if (error()) {
            <div class="notice danger" role="alert">
                <span>{{ error() }}</span>
                <button class="button secondary" type="button" (click)="load()">Retry</button>
            </div>
        } @else if (!analysis()) {
            <p class="note" role="status">Loading BET analysis…</p>
        }
        @if (analysis(); as analysis) {
            <section class="panel" aria-labelledby="bet-title">
                <div class="panel-head">
                    <div>
                        <h2 id="bet-title">{{ analysis.name }}</h2>
                        <p>
                            <a [routerLink]="['/datasets', analysis.dataset_id]">{{ analysis.dataset_name }}</a>
                            · {{ analysis.isotherm_name }} · {{ analysis.adsorbent }} · {{ analysis.created_at | date: 'medium' }}
                        </p>
                    </div>
                    <div class="actions">
                        <a class="button secondary" [href]="exportUrl(analysis.id, 'csv')" download>Export CSV</a>
                        <a class="button secondary" [href]="exportUrl(analysis.id, 'xlsx')" download>Export Excel</a>
                        @if (analysis.isotherm_id !== null) {
                            <a class="button secondary" routerLink="/modeling/bet/new" [queryParams]="{ from: analysis.id }">Copy to a new analysis</a>
                        }
                    </div>
                </div>
                @if (analysis.stale_reason) {
                    <p class="notice warning" role="status">{{ analysis.stale_reason }}</p>
                }
            </section>
            <adsmod-bet-result [result]="analysis.result" [title]="analysis.name + ' · ' + analysis.isotherm_name + ' · ' + analysis.adsorbent" />
        }
    `,
    styleUrl: './bet.css',
})
export class BetAnalysisComponent implements OnInit {
    private readonly route = inject(ActivatedRoute);
    protected readonly analysis = signal<BetAnalysisDetail | null>(null);
    protected readonly error = signal<string | null>(null);
    protected readonly exportUrl = betExportUrl;

    ngOnInit(): void {
        void this.load();
    }

    protected async load(): Promise<void> {
        this.error.set(null);
        const id = Number(this.route.snapshot.paramMap.get('id'));
        if (!Number.isInteger(id) || id < 1) {
            this.error.set('This BET analysis does not exist.');
            return;
        }
        const result = await fetchBetAnalysis(id);
        this.error.set(result.error);
        this.analysis.set(result.data);
    }
}
