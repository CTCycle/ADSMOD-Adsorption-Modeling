// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { format, type EChartsCoreOption } from 'echarts/core';
import type { BetPoint, BetResult } from '../../../models/bet.model';
import { BASE_OPTION, CATEGORICAL_PALETTE, formatValue, valueAxis } from '../../dashboards/dashboard-charts';

const USED_COLOR = CATEGORICAL_PALETTE[0];
const FIT_COLOR = CATEGORICAL_PALETTE[1];
const MARK_COLOR = CATEGORICAL_PALETTE[2];
const OTHER_COLOR = '#94a3b8';
const PRESSURE_NAME = 'Relative pressure p/p₀';
/** Share of the fitted range shown past its upper end when the BET plot is zoomed. */
const ZOOM_MARGIN = 1.6;

/** x, y and the index of the point in the result, which survives any filtering. */
type Plotted = [number, number, number];

export interface BetPlot {
    key: 'bet' | 'isotherm' | 'rouquerol' | 'residuals';
    title: string;
    ariaLabel: string;
    option: EChartsCoreOption;
}

function plotted(result: BetResult, value: (point: BetPoint) => number | null, keep: (point: BetPoint) => boolean): Plotted[] {
    return result.points.flatMap((point, index) => {
        const y = value(point);
        return y !== null && keep(point) ? [[point.relative_pressure, y, index] as Plotted] : [];
    });
}

function scatter(name: string, color: string, data: Plotted[]): Record<string, unknown> {
    return { type: 'scatter', name, color, symbolSize: 7, z: 3, data };
}

function line(name: string, color: string, data: number[][], dashed = false): Record<string, unknown> {
    return { type: 'line', name, color, symbol: 'none', silent: true, lineStyle: { width: 1.75, type: dashed ? 'dashed' : 'solid' }, data };
}

function tooltip(result: BetResult): Record<string, unknown> {
    const uptakeUnit = format.encodeHTML(result.uptake_unit);
    const transformUnit = format.encodeHTML(result.bet_transform_unit);
    return {
        trigger: 'item',
        formatter: (params: { value: Plotted }) => {
            const point = result.points[params.value[2]];
            if (!point) return '';
            const rows = [
                `p/p₀ = ${formatValue(point.relative_pressure)}`,
                `n = ${formatValue(point.uptake)} ${uptakeUnit}`,
                `x/[n(1−x)] = ${formatValue(point.bet_transform)} ${transformUnit}`,
            ];
            if (point.used_in_fit) {
                rows.push(
                    `Fitted n = ${formatValue(point.fitted_uptake)} ${uptakeUnit}, residual ${formatValue(point.uptake_residual)}`,
                    `Fitted x/[n(1−x)] = ${formatValue(point.fitted_bet_transform)}, residual ${formatValue(point.bet_transform_residual)}`,
                );
            } else {
                rows.push(format.encodeHTML(point.excluded_reason ?? 'Outside the fitted range'));
            }
            return rows.join('<br>');
        },
    };
}

function option(result: BetResult, yName: string, logPressure: boolean, series: Record<string, unknown>[]): EChartsCoreOption {
    return {
        ...BASE_OPTION,
        grid: { left: 76, right: 20, top: 40, bottom: 76 },
        legend: { type: 'scroll', bottom: 0, selectedMode: false },
        tooltip: tooltip(result),
        dataZoom: [{ type: 'inside', xAxisIndex: 0, filterMode: 'none' }],
        xAxis: valueAxis(PRESSURE_NAME, logPressure),
        yAxis: { ...valueAxis(yName, false), nameGap: 54, scale: false },
        series,
    };
}

/** The four plots of an analysis. Every value drawn comes from the server's result. */
export function buildBetPlots(result: BetResult, view: { zoomed: boolean; logPressure: boolean }): BetPlot[] {
    const regression = result.regression;
    const limit = view.zoomed && regression ? regression.maximum_relative_pressure * ZOOM_MARGIN : 1;
    const near = (point: BetPoint): boolean => point.relative_pressure <= limit;
    const drawable = (point: BetPoint): boolean => !view.logPressure || point.relative_pressure > 0;
    const used = (point: BetPoint): boolean => point.used_in_fit;
    const transform = (point: BetPoint): number | null => point.bet_transform;
    const uptake = (point: BetPoint): number => point.uptake;
    const rouquerol = (point: BetPoint): number | null => point.rouquerol_transform;
    const residual = (point: BetPoint): number | null => point.bet_transform_residual;
    const range = regression
        ? `p/p₀ ${formatValue(regression.minimum_relative_pressure)} to ${formatValue(regression.maximum_relative_pressure)}`
        : 'no range';
    const capacity = regression?.monolayer_capacity?.value;
    const monolayerPressure = regression?.monolayer_relative_pressure;
    const rouquerolValues = result.points.flatMap((point) => point.rouquerol_transform ?? []);

    return [
        {
            key: 'bet',
            title: 'BET plot',
            ariaLabel: `BET plot of x/[n(1−x)] against relative pressure, with the line fitted over ${range}.`,
            option: option(result, `x/[n(1−x)] (${result.bet_transform_unit})`, false, [
                scatter('Not used', OTHER_COLOR, plotted(result, transform, (point) => !used(point) && near(point))),
                scatter('Used in fit', USED_COLOR, plotted(result, transform, used)),
                line('Fitted line', FIT_COLOR, regression
                    ? [[0, regression.intercept.value], ...plotted(result, (point) => point.fitted_bet_transform, used)]
                    : []),
            ]),
        },
        {
            key: 'isotherm',
            title: 'Isotherm and fitted region',
            ariaLabel: `Measured uptake against relative pressure, with the points used in the fit highlighted (${range}) and the BET curve.`,
            option: option(result, `Uptake (${result.uptake_unit})`, view.logPressure, [
                scatter('Not used', OTHER_COLOR, plotted(result, uptake, (point) => !used(point) && drawable(point))),
                scatter('Used in fit', USED_COLOR, plotted(result, uptake, (point) => used(point) && drawable(point))),
                line('BET curve', FIT_COLOR, (result.curve?.relative_pressure ?? [])
                    .map((pressure, index) => [pressure, result.curve!.uptake[index]])
                    .filter(([pressure]) => !view.logPressure || pressure > 0)),
                ...(capacity !== undefined && monolayerPressure
                    ? [{ type: 'scatter', name: 'Monolayer capacity', color: MARK_COLOR, symbol: 'diamond', symbolSize: 14, z: 4, silent: true, data: [[monolayerPressure, capacity]] }]
                    : []),
            ]),
        },
        {
            key: 'rouquerol',
            title: 'Upper limit of the range',
            ariaLabel: `n(1−x) against relative pressure. It keeps rising up to p/p₀ ${formatValue(result.rising_limit)}, the upper limit for a BET range.`,
            option: option(result, `n(1−x) (${result.uptake_unit})`, view.logPressure, [
                scatter('Not used', OTHER_COLOR, plotted(result, rouquerol, (point) => !used(point) && drawable(point))),
                scatter('Used in fit', USED_COLOR, plotted(result, rouquerol, (point) => used(point) && drawable(point))),
                line('Highest allowed p/p₀', MARK_COLOR, result.rising_limit
                    ? [[result.rising_limit, 0], [result.rising_limit, Math.max(...rouquerolValues)]]
                    : [], true),
            ]),
        },
        {
            key: 'residuals',
            title: 'Residuals of the fitted line',
            ariaLabel: `Residuals of x/[n(1−x)], measured minus fitted, over ${range}.`,
            option: option(result, `Residual (${result.bet_transform_unit})`, false, [
                scatter('Measured − fitted', USED_COLOR, plotted(result, residual, used)),
            ]),
        },
    ];
}

/** Point behind a clicked marker, or null for anything that is not a measurement. */
export function clickedPoint(plot: BetPlot, result: BetResult, seriesIndex: number, dataIndex: number): BetPoint | null {
    const series = plot.option['series'] as { data: number[][] }[];
    const index = series[seriesIndex]?.data[dataIndex]?.[2];
    return index === undefined ? null : (result.points[index] ?? null);
}

const COLUMN_WIDTH = 720;
const ROW_HEIGHT = 480;
const MARGIN = 24;
const LINE_HEIGHT = 26;

/** Draw captions and every plot on one PNG, so the verdict always travels with the plots. */
export async function composePlots(captions: string[], plots: { title: string; url: string }[], colors: { background: string; text: string }): Promise<string> {
    const images = await Promise.all(
        plots.map(async ({ url }) => {
            const image = new Image();
            image.src = url;
            await image.decode();
            return image;
        }),
    );
    const header = MARGIN + captions.length * LINE_HEIGHT;
    const canvas = document.createElement('canvas');
    canvas.width = 2 * COLUMN_WIDTH;
    canvas.height = header + Math.ceil(images.length / 2) * (ROW_HEIGHT + LINE_HEIGHT) + MARGIN;
    const context = canvas.getContext('2d')!;
    context.fillStyle = colors.background;
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.fillStyle = colors.text;
    captions.forEach((caption, index) => {
        context.font = `${index === 0 ? '700 20px' : '16px'} sans-serif`;
        context.fillText(caption, MARGIN, MARGIN + (index + 0.5) * LINE_HEIGHT, canvas.width - 2 * MARGIN);
    });
    images.forEach((image, index) => {
        const left = (index % 2) * COLUMN_WIDTH + MARGIN;
        const top = header + Math.floor(index / 2) * (ROW_HEIGHT + LINE_HEIGHT);
        const width = COLUMN_WIDTH - 2 * MARGIN;
        const scale = Math.min(width / image.naturalWidth, (ROW_HEIGHT - MARGIN) / image.naturalHeight);
        context.font = '600 16px sans-serif';
        context.fillText(plots[index].title, left, top + LINE_HEIGHT);
        context.drawImage(image, left, top + LINE_HEIGHT + 8, image.naturalWidth * scale, image.naturalHeight * scale);
    });
    return canvas.toDataURL('image/png');
}
