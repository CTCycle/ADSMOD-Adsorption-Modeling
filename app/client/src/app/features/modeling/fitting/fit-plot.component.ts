// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { Component, DestroyRef, OnInit, computed, inject, input, signal } from '@angular/core';
import type { ExperimentCurves } from '../../../models/fitting.model';
import { fetchExperimentCurves } from '../../../services/fitting.service';
import { ChartComponent } from '../../dashboards/components/chart.component';
import { buildFitOption, modelColor } from './fit-charts';

/** All nine curves at once are unreadable, so a plot opens on the best-ranked few. */
const INITIAL_MODELS = 3;

/** Measured and fitted uptake of one experiment, loaded when the plot is opened. */
@Component({
    selector: 'adsmod-fit-plot',
    standalone: true,
    imports: [ChartComponent],
    template: `
        @if (error()) {
            <div class="fit-plot-error" role="alert">
                <span>{{ error() }}</span>
                <button class="button secondary" type="button" (click)="load()">Retry</button>
            </div>
        } @else if (!curves()) {
            <p class="fit-plot-note" role="status">Loading curves…</p>
        }
        @if (curves(); as curves) {
            <div class="fit-plot-controls">
                <fieldset>
                    <legend class="sr-only">Models shown for {{ experiment() }}</legend>
                    @for (fit of curves.fits; track fit.model) {
                        <label>
                            <input type="checkbox" [checked]="shown().includes(fit.model)" (change)="toggle(fit.model)" />
                            <span class="fit-plot-swatch" [style.background]="color(fit.model)" aria-hidden="true"></span>
                            {{ fit.name }}
                        </label>
                    }
                </fieldset>
                <label><input type="checkbox" [checked]="logPressure()" (change)="logPressure.set(!logPressure())" /> Log pressure axis</label>
            </div>
            @if (curves.stale_reason) {
                <p class="fit-plot-note" role="status">{{ curves.stale_reason }} Only the fitted curves are shown.</p>
            }
            @if (hiddenPoints(); as count) {
                <p class="fit-plot-note" role="status">{{ count }} measurement{{ count === 1 ? '' : 's' }} at zero pressure cannot be shown on a log axis.</p>
            }
            <div class="fit-plot-canvas"><adsmod-chart [option]="option()!" [ariaLabel]="ariaLabel()" /></div>
        }
    `,
    styles: [`
        :host { display: grid; gap: 0.5rem; min-width: 0; margin-top: 0.85rem; }
        .fit-plot-controls { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0.4rem 1.25rem; color: var(--text-secondary); font-size: 0.8rem; }
        fieldset { display: flex; flex-wrap: wrap; gap: 0.4rem 1rem; min-width: 0; margin: 0; padding: 0; border: 0; }
        label { display: inline-flex; align-items: center; gap: 0.35rem; cursor: pointer; }
        .fit-plot-swatch { width: 0.9rem; height: 0.2rem; border-radius: 2px; }
        .fit-plot-note { margin: 0; color: var(--text-secondary); font-size: 0.8rem; }
        .fit-plot-error { display: flex; flex-wrap: wrap; align-items: center; gap: 0.75rem; color: var(--danger-text); font-size: 0.82rem; }
        .fit-plot-canvas { height: 30rem; min-width: 0; border: 1px solid var(--primary-100); border-radius: 10px; background: var(--surface); }
    `],
})
export class FitPlotComponent implements OnInit {
    readonly sessionId = input.required<number>();
    readonly experiment = input.required<string>();

    protected readonly curves = signal<ExperimentCurves | null>(null);
    protected readonly error = signal<string | null>(null);
    protected readonly shown = signal<string[]>([]);
    protected readonly logPressure = signal(false);
    protected readonly option = computed(() => {
        const curves = this.curves();
        return curves ? buildFitOption(curves, this.shown(), this.logPressure()) : null;
    });
    protected readonly hiddenPoints = computed(() =>
        this.logPressure() ? (this.curves()?.measured.filter(([pressure]) => pressure <= 0).length ?? 0) : 0,
    );
    protected readonly ariaLabel = computed(() => {
        const curves = this.curves();
        const names = curves?.fits.filter((fit) => this.shown().includes(fit.model)).map((fit) => fit.name) ?? [];
        const measured = curves?.measured.length ? 'Measured uptake and residuals' : 'Fitted uptake';
        return `${measured} against pressure for ${this.experiment()}. Models shown: ${names.join(', ') || 'none'}.`;
    });
    private destroyed = false;

    constructor() {
        inject(DestroyRef).onDestroy(() => (this.destroyed = true));
    }

    ngOnInit(): void {
        void this.load();
    }

    protected async load(): Promise<void> {
        this.error.set(null);
        const result = await fetchExperimentCurves(this.sessionId(), this.experiment());
        if (this.destroyed) return;
        this.error.set(result.error);
        this.curves.set(result.data);
        this.shown.set(result.data?.fits.slice(0, INITIAL_MODELS).map((fit) => fit.model) ?? []);
    }

    protected toggle(model: string): void {
        this.shown.update((shown) => (shown.includes(model) ? shown.filter((item) => item !== model) : [...shown, model]));
    }

    protected color(model: string): string {
        const curves = this.curves();
        return curves ? modelColor(curves, model) : 'transparent';
    }
}
