// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { Component, input, output } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { describe, expect, it } from 'vitest';
import type { BetEstimate, BetResult } from '../../../models/bet.model';
import { ChartComponent } from '../../dashboards/components/chart.component';
import { buildBetPlots } from './bet-charts';
import { BetResultComponent } from './bet-result.component';

@Component({ selector: 'adsmod-chart', standalone: true, template: '' })
class ChartStubComponent {
    readonly option = input.required<unknown>();
    readonly ariaLabel = input.required<string>();
    readonly pointClick = output<{ seriesIndex: number; dataIndex: number }>();
}

const estimate = (value: number): BetEstimate => ({ value, standard_error: 0.5, ci95_low: value - 1, ci95_high: value + 1 });
const point = (x: number, used: boolean) => ({
    relative_pressure: x,
    pressure_pa: null,
    uptake: 5 + x,
    bet_transform: x / 5,
    rouquerol_transform: 5 - x,
    used_in_fit: used,
    excluded_reason: null,
    fitted_bet_transform: used ? x / 5 : null,
    bet_transform_residual: used ? 0 : null,
    fitted_uptake: used ? 5 : null,
    uptake_residual: used ? x : null,
});

function betResult(overrides: Partial<BetResult> = {}): BetResult {
    const metrics = { r_squared: 0.99997, rmse: 0.01, mae: 0.01, sse: 0.02 };
    return {
        method_version: '1.0',
        verdict: 'valid',
        summary: 'The analysis meets every criterion.',
        surface_area_m2_g: estimate(487.8),
        regression: {
            minimum_relative_pressure: 0.05,
            maximum_relative_pressure: 0.2,
            point_count: 2,
            slope: estimate(0.2),
            intercept: estimate(0.002),
            monolayer_capacity: estimate(5),
            c_constant: estimate(100),
            surface_area_m2_g: estimate(487.8),
            monolayer_relative_pressure: 0.09,
            expected_monolayer_relative_pressure: 0.0909,
            linear_metrics: metrics,
            uptake_metrics: metrics,
        },
        criteria: [{ key: 'rising', label: 'n(1−x) rises over the range', passed: true, detail: 'Rises up to 0.3.' }],
        cautions: [],
        notes: [],
        adsorbate: 'nitrogen',
        adsorbate_name: 'Nitrogen',
        cross_section_nm2: 0.162,
        cross_section_source: 'IUPAC 2015',
        temperature_k: 77.35,
        saturation_pressure_pa: null,
        uptake_unit: 'mmol/g',
        bet_transform_unit: 'g/mmol',
        rising_limit: 0.3,
        search: { evaluated_range_count: 12, valid_range_count: 3, minimum_points: 10, area_min_m2_g: 480, area_max_m2_g: 490 },
        points: [point(0, false), point(0.05, true), point(0.2, true), point(0.9, false)],
        curve: { relative_pressure: [0.05, 0.2], uptake: [4, 6] },
        ...overrides,
    };
}

function setup(result: BetResult, selectable = false) {
    TestBed.configureTestingModule({ imports: [BetResultComponent] }).overrideComponent(BetResultComponent, {
        remove: { imports: [ChartComponent] },
        add: { imports: [ChartStubComponent] },
    });
    const fixture = TestBed.createComponent(BetResultComponent);
    fixture.componentRef.setInput('result', result);
    fixture.componentRef.setInput('title', 'Run');
    fixture.componentRef.setInput('selectable', selectable);
    fixture.detectChanges();
    return { fixture, root: fixture.nativeElement as HTMLElement };
}

describe('BetResultComponent', () => {
    it('shows the server values with their intervals', () => {
        const { root } = setup(betResult());
        const headline = root.querySelector('.headline')!.textContent!;
        expect(headline).toContain('487.8 m²/g');
        expect(headline).toContain('95% interval 486.8 to 488.8');
        expect(headline).toContain('5 mmol/g');
        expect(root.querySelector('.verdict-pill')!.textContent).toBe('Valid');
    });

    it('never puts the number of an invalid analysis in the headline, however good R² is', () => {
        const { root } = setup(betResult({ verdict: 'invalid', surface_area_m2_g: null }));
        const headline = root.querySelector('.headline')!.textContent!;
        expect(headline).toContain('Not reported');
        expect(headline).not.toContain('487.8');
        expect(headline).not.toContain('Monolayer capacity');
        expect(root.textContent).toContain('Do not report them as a surface area');
    });

    it('renders an analysis in which no range could be fitted', () => {
        const { root } = setup(betResult({ verdict: 'invalid', surface_area_m2_g: null, regression: null, curve: null, rising_limit: null }));
        expect(root.textContent).toContain('Nothing was fitted');
    });

    it('reports the clicked measurement of the BET plot, and only of that plot', () => {
        const { fixture } = setup(betResult(), true);
        const picked: number[] = [];
        fixture.componentInstance.pointPicked.subscribe((value) => picked.push(value));
        const charts = fixture.debugElement.queryAll((node) => node.componentInstance instanceof ChartStubComponent);
        charts[0].componentInstance.pointClick.emit({ seriesIndex: 1, dataIndex: 1 });
        charts[1].componentInstance.pointClick.emit({ seriesIndex: 1, dataIndex: 1 });
        expect(picked).toEqual([0.2]);
    });

    it('lists the points used in the fit, and the others on request', () => {
        const { fixture, root } = setup(betResult());
        Array.from(root.querySelectorAll('button')).find((button) => button.textContent === 'Show table')!.click();
        fixture.detectChanges();
        expect(root.querySelectorAll('.points tbody tr')).toHaveLength(2);
        root.querySelector<HTMLInputElement>('section:last-of-type .plot-options input')!.click();
        fixture.detectChanges();
        expect(root.querySelectorAll('.points tbody tr')).toHaveLength(4);
    });
});

describe('buildBetPlots', () => {
    const data = (option: unknown, index: number) => (option as { series: { data: number[][] }[] }).series[index].data;

    it('keeps the point index when zooming or using a log axis hides points', () => {
        const zoomed = buildBetPlots(betResult(), { zoomed: true, logPressure: true });
        expect(data(zoomed[0].option, 0).map((item) => item[2])).toEqual([0]);
        expect(data(zoomed[0].option, 1).map((item) => item[2])).toEqual([1, 2]);
        expect(data(zoomed[1].option, 0).map((item) => item[2])).toEqual([3]);
        const full = buildBetPlots(betResult(), { zoomed: false, logPressure: false });
        expect(data(full[0].option, 0).map((item) => item[2])).toEqual([0, 3]);
    });
});
