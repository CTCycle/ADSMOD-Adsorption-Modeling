// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { Component, computed, input, output, signal, viewChildren } from '@angular/core';
import type { BetEstimate, BetResult, BetVerdict } from '../../../models/bet.model';
import { DataPaginationComponent } from '../../../shared/components/data-pagination/data-pagination.component';
import { toErrorMessage } from '../../../shared/utils/error-message';
import { ChartComponent, type ChartPointEvent } from '../../dashboards/components/chart.component';
import { formatValue } from '../../dashboards/dashboard-charts';
import { formatNumber } from '../fitting/session-format';
import { buildBetPlots, clickedPoint, composePlots, type BetPlot } from './bet-charts';

export const VERDICT_LABELS: Record<BetVerdict, string> = {
    valid: 'Valid',
    caution: 'Use with caution',
    invalid: 'Invalid',
};

/** Verdict, values, checks and plots of one BET result, exactly as the server calculated them. */
@Component({
    selector: 'adsmod-bet-result',
    standalone: true,
    imports: [ChartComponent, DataPaginationComponent],
    templateUrl: './bet-result.component.html',
    styleUrl: './bet.css',
})
export class BetResultComponent {
    readonly result = input.required<BetResult>();
    /** Name written on the saved plot image. */
    readonly title = input.required<string>();
    /** True when clicking a measurement on the BET plot can set the range. */
    readonly selectable = input(false);
    readonly pointPicked = output<number>();

    protected readonly verdictLabels = VERDICT_LABELS;
    protected readonly value = formatValue;
    protected readonly precise = formatNumber;
    protected readonly zoomed = signal(true);
    protected readonly logPressure = signal(false);
    protected readonly plots = computed(() => buildBetPlots(this.result(), { zoomed: this.zoomed(), logPressure: this.logPressure() }));
    protected readonly imageError = signal<string | null>(null);
    private readonly charts = viewChildren(ChartComponent);

    protected readonly pointsOpen = signal(false);
    protected readonly allPoints = signal(false);
    protected readonly pointPage = signal(1);
    protected readonly pointPageSize = signal(25);
    protected readonly listedPoints = computed(() => this.result().points.filter((point) => this.allPoints() || point.used_in_fit));
    protected readonly pagedPoints = computed(() => {
        const points = this.listedPoints();
        const size = this.pointPageSize();
        const page = Math.min(this.pointPage(), Math.max(1, Math.ceil(points.length / size)));
        return points.slice((page - 1) * size, page * size);
    });

    protected interval(estimate: BetEstimate | null | undefined): string {
        if (!estimate) return '';
        if (estimate.ci95_low === null || estimate.ci95_high === null) return '95% interval not available';
        return `95% interval ${formatValue(estimate.ci95_low)} to ${formatValue(estimate.ci95_high)}`;
    }

    protected estimate(estimate: BetEstimate | null | undefined, unit = ''): string {
        if (!estimate) return '—';
        const error = estimate.standard_error === null ? '' : ` ± ${formatValue(estimate.standard_error)}`;
        return `${formatValue(estimate.value)}${error}${unit ? ` ${unit}` : ''}`;
    }

    protected pick(plot: BetPlot, event: ChartPointEvent): void {
        if (!this.selectable() || plot.key !== 'bet') return;
        const point = clickedPoint(plot, this.result(), event.seriesIndex, event.dataIndex);
        if (point) this.pointPicked.emit(point.relative_pressure);
    }

    protected async savePlots(): Promise<void> {
        this.imageError.set(null);
        try {
            const style = getComputedStyle(document.documentElement);
            const colors = {
                background: style.getPropertyValue('--surface').trim() || '#ffffff',
                text: style.getPropertyValue('--text-primary').trim() || '#000000',
            };
            const plots = this.plots().flatMap((plot, index) => {
                const url = this.charts()[index]?.toDataUrl(colors.background);
                return url ? [{ title: plot.title, url }] : [];
            });
            const result = this.result();
            const link = document.createElement('a');
            link.href = await composePlots(
                [
                    this.title(),
                    `${VERDICT_LABELS[result.verdict]}. ${result.summary}`,
                    result.surface_area_m2_g
                        ? `BET surface area ${this.estimate(result.surface_area_m2_g, 'm²/g')} · ${this.interval(result.surface_area_m2_g)}`
                        : 'BET surface area not reported',
                ],
                plots,
                colors,
            );
            link.download = 'bet-plots.png';
            link.click();
        } catch (error) {
            this.imageError.set(`The plots could not be saved: ${toErrorMessage(error, 'unknown error')}`);
        }
    }
}
