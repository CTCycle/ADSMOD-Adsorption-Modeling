// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { Component, input } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { ChartComponent } from '../../dashboards/components/chart.component';
import { FitPlotComponent } from './fit-plot.component';

@Component({ selector: 'adsmod-chart', standalone: true, template: '' })
class ChartStubComponent {
    readonly option = input.required<unknown>();
    readonly ariaLabel = input.required<string>();
}

const curves = {
    experiment_name: 'A & B',
    pressure_unit: 'bar',
    uptake_unit: 'mmol/g',
    measured: [[0, 0], [1, 2]],
    fits: ['One', 'Two', 'Three', 'Four'].map((name) => ({ model: name.toLowerCase(), name, points: [[0, 0], [1, 2]], residuals: [0, 0] })),
    stale_reason: null,
};

describe('FitPlotComponent', () => {
    const fetchMock = vi.fn();

    beforeEach(() => {
        fetchMock.mockReset();
        vi.stubGlobal('fetch', fetchMock);
        TestBed.configureTestingModule({ imports: [FitPlotComponent] }).overrideComponent(FitPlotComponent, {
            remove: { imports: [ChartComponent] },
            add: { imports: [ChartStubComponent] },
        });
    });
    afterEach(() => vi.unstubAllGlobals());

    async function setup() {
        const fixture = TestBed.createComponent(FitPlotComponent);
        fixture.componentRef.setInput('sessionId', 7);
        fixture.componentRef.setInput('experiment', 'A & B');
        const settle = async () => {
            fixture.detectChanges();
            await vi.waitFor(() => expect(fixture.nativeElement.textContent).not.toContain('Loading'));
            fixture.detectChanges();
        };
        await settle();
        const root = fixture.nativeElement as HTMLElement;
        const box = (label: string) => Array.from(root.querySelectorAll('label')).find((item) => item.textContent?.includes(label))?.querySelector('input') as HTMLInputElement;
        return { fixture, root, box, settle };
    }

    it('opens on the best models and says which points a log axis cannot show', async () => {
        fetchMock.mockResolvedValue({ ok: true, status: 200, json: async () => curves });
        const { fixture, root, box } = await setup();

        expect(String(fetchMock.mock.calls[0][0])).toContain('/fitting/sessions/7/curves?experiment=A+%26+B');
        expect(['One', 'Two', 'Three', 'Four'].map((name) => box(name).checked)).toEqual([true, true, true, false]);

        box('Four').click();
        box('Two').click();
        box('Log pressure').click();
        fixture.detectChanges();
        expect(['One', 'Two', 'Three', 'Four'].map((name) => box(name).checked)).toEqual([true, false, true, true]);
        expect(root.textContent).toContain('1 measurement at zero pressure cannot be shown');
    });

    it('reports a failed load and recovers on retry', async () => {
        fetchMock.mockResolvedValueOnce({ ok: false, status: 404, statusText: 'Not Found', json: async () => ({ detail: 'No curves.' }) });
        fetchMock.mockResolvedValue({ ok: true, status: 200, json: async () => curves });
        const { root, settle } = await setup();

        expect(root.querySelector('[role=alert]')?.textContent).toContain('No curves.');
        (root.querySelector('button') as HTMLButtonElement).click();
        await vi.waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2));
        await settle();
        expect(root.querySelector('[role=alert]')).toBeNull();
        expect(root.querySelector('adsmod-chart')).not.toBeNull();
    });
});
