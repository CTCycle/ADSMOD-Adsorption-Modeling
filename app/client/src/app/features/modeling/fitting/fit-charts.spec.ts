// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { describe, expect, it } from 'vitest';
import type { ExperimentCurves } from '../../../models/fitting.model';
import { buildFitOption, modelColor } from './fit-charts';

const curves: ExperimentCurves = {
    experiment_name: 'A',
    pressure_unit: '1',
    uptake_unit: 'mmol/g',
    measured: [[0, 0], [0.5, 2], [1, 3]],
    fits: [
        { model: 'langmuir', name: 'Langmuir', points: [[0, 0], [0.5, 1.9], [1, 3.2]], residuals: [0, 0.1, -0.2] },
        { model: 'sips', name: '<b>Sips</b>', points: [[0, 0], [1, 3]], residuals: [0, 0.3, 0] },
    ],
    stale_reason: null,
};

interface Option {
    xAxis: { type: string; name: string }[];
    yAxis: { scale: boolean; name: string }[];
    series: { type: string; name: string; color: string; yAxisIndex?: number; data: number[][] }[];
    tooltip: { formatter: (params: unknown) => string };
}
const build = (source: ExperimentCurves, models: string[], log: boolean) => buildFitOption(source, models, log) as unknown as Option;

describe('fit chart options', () => {
    it('draws measurements as points, models as lines and residuals on the same pressures', () => {
        const option = build(curves, ['langmuir', 'sips'], false);

        expect(option.series.map((item) => [item.type, item.name, item.yAxisIndex ?? 0])).toEqual([
            ['line', 'Langmuir', 0], ['line', '<b>Sips</b>', 0], ['scatter', 'Measured', 0], ['scatter', 'Langmuir', 1], ['scatter', '<b>Sips</b>', 1],
        ]);
        expect(option.series[3].data.map(([pressure, residual]) => [pressure, residual])).toEqual([[0, 0], [0.5, 0.1], [1, -0.2]]);
        expect(option.xAxis[1].name).toBe('Pressure (p/p₀)');
        expect(option.yAxis.map((axis) => axis.name)).toEqual(['Uptake (mmol/g)', 'Residual (mmol/g)']);
        expect(option.yAxis.every((axis) => axis.scale === false)).toBe(true);
    });

    it('keeps residuals with their own measurement when a log axis drops zero pressure', () => {
        const option = build(curves, ['langmuir'], true);

        expect(option.xAxis.map((axis) => axis.type)).toEqual(['log', 'log']);
        expect(option.series[0].data).toEqual([[0.5, 1.9], [1, 3.2]]);
        expect(option.series[2].data.map(([pressure, residual]) => [pressure, residual])).toEqual([[0.5, 0.1], [1, -0.2]]);
        const text = option.tooltip.formatter({ value: option.series[2].data[0] });
        expect(text).toContain('q = 2 mmol/g (measured)');
        expect(text).toContain('Langmuir: 1.9, residual 0.1');
    });

    it('keeps the colour of a model when others are hidden and escapes names', () => {
        const option = build(curves, ['sips'], false);

        expect(option.series[0].color).toBe(modelColor(curves, 'sips'));
        expect(modelColor(curves, 'sips')).not.toBe(modelColor(curves, 'langmuir'));
        expect(option.tooltip.formatter({ value: [0.5, 2, 1] })).not.toContain('<b>');
    });

    it('shows curves alone when the dataset changed after fitting', () => {
        const stale = { ...curves, measured: [], fits: curves.fits.map((fit) => ({ ...fit, residuals: null })) };
        const option = build(stale, ['langmuir'], false);

        expect(option.series.map((item) => item.type)).toEqual(['line']);
        expect(option.yAxis).toHaveLength(1);
        expect(option.xAxis.map((axis) => axis.name)).toEqual(['Pressure (p/p₀)']);
    });
});
