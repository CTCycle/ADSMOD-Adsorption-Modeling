// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { format, type EChartsCoreOption } from 'echarts/core';
import type { ExperimentCurves } from '../../../models/fitting.model';
import { BASE_OPTION, CATEGORICAL_PALETTE, formatValue, pressureLabel, valueAxis } from '../../dashboards/dashboard-charts';

const MEASURED_COLOR = CATEGORICAL_PALETTE[0];

/** A model keeps its colour whichever other models are shown. */
export function modelColor(curves: ExperimentCurves, model: string): string {
    const index = curves.fits.findIndex((fit) => fit.model === model);
    return CATEGORICAL_PALETTE[1 + (index % (CATEGORICAL_PALETTE.length - 1))];
}

/** Measurements and fitted curves, with residuals below on the same pressure axis. */
export function buildFitOption(curves: ExperimentCurves, models: readonly string[], logPressure: boolean): EChartsCoreOption {
    const fits = curves.fits.filter((fit) => models.includes(fit.model));
    const drawable = (pressure: number): boolean => !logPressure || pressure > 0;
    // The third value is the measurement index, which outlives the log-axis filter.
    const measured = curves.measured.map(([pressure, uptake], index) => [pressure, uptake, index]).filter(([pressure]) => drawable(pressure));
    const withResiduals = curves.measured.length > 0;
    const pressureName = `Pressure (${pressureLabel(curves.pressure_unit)})`;
    const uptakeUnit = curves.uptake_unit;
    return {
        ...BASE_OPTION,
        grid: withResiduals
            ? [{ left: 72, right: 24, top: 40, height: '50%' }, { left: 72, right: 24, top: '66%', bottom: 76 }]
            : [{ left: 72, right: 24, top: 40, bottom: 76 }],
        legend: { type: 'scroll', bottom: 0, selectedMode: false },
        tooltip: {
            trigger: 'item',
            formatter: (params: { value: [number, number, number] }) => {
                const index = params.value[2];
                const [pressure, uptake] = curves.measured[index];
                return [
                    `p = ${formatValue(pressure)} ${pressureLabel(curves.pressure_unit)}`,
                    `q = ${formatValue(uptake)} ${format.encodeHTML(uptakeUnit)} (measured)`,
                    ...fits.map((fit) => {
                        const residual = fit.residuals?.[index] ?? NaN;
                        return `${format.encodeHTML(fit.name)}: ${formatValue(uptake - residual)}, residual ${formatValue(residual)}`;
                    }),
                ].join('<br>');
            },
        },
        dataZoom: [{ type: 'inside', xAxisIndex: withResiduals ? [0, 1] : 0, filterMode: 'none' }],
        xAxis: withResiduals
            ? [
                  { ...valueAxis('', logPressure), gridIndex: 0, axisLabel: { show: false } },
                  { ...valueAxis(pressureName, logPressure), gridIndex: 1 },
              ]
            : [valueAxis(pressureName, logPressure)],
        // Uptake starts at zero, so the height of a curve is not exaggerated.
        yAxis: [
            { ...valueAxis(`Uptake (${uptakeUnit})`, false), nameGap: 48, scale: false, gridIndex: 0 },
            ...(withResiduals ? [{ ...valueAxis(`Residual (${uptakeUnit})`, false), nameGap: 48, scale: false, splitNumber: 3, gridIndex: 1 }] : []),
        ],
        series: [
            ...fits.map((fit) => ({
                type: 'line',
                name: fit.name,
                color: modelColor(curves, fit.model),
                symbol: 'none',
                silent: true,
                lineStyle: { width: 1.75 },
                data: fit.points.filter(([pressure]) => drawable(pressure)),
            })),
            ...(withResiduals
                ? [
                      { type: 'scatter', name: 'Measured', color: MEASURED_COLOR, symbolSize: 7, z: 3, data: measured },
                      ...fits.map((fit) => ({
                          type: 'scatter',
                          name: fit.name,
                          color: modelColor(curves, fit.model),
                          symbolSize: 6,
                          xAxisIndex: 1,
                          yAxisIndex: 1,
                          data: measured.map(([pressure, , index]) => [pressure, fit.residuals?.[index], index]),
                      })),
                  ]
                : []),
        ],
    };
}
