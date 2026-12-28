// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { Component, input, output, signal } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { ActivatedRoute, Router, convertToParamMap, provideRouter } from '@angular/router';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { CoreWorkspaceStore } from '../../../core/state/core-workspace.store';
import { BetEditorComponent } from './bet-editor.component';
import { BetResultComponent } from './bet-result.component';

@Component({ selector: 'adsmod-bet-result', standalone: true, template: '<ng-content />' })
class ResultStubComponent {
    readonly result = input.required<unknown>();
    readonly title = input.required<string>();
    readonly selectable = input(false);
    readonly pointPicked = output<number>();
}

const unit = (symbol: string) => ({ symbol, label: symbol, built_in: true, has_conversion: true });
const experiment = {
    id: 4, name: 'Run A', adsorbent: 'Silica', adsorbates: ['N2'], temperature_k: 77.35, pressure_basis: 'absolute',
    saturation_pressure_pa: null, pressure_original_unit: 'bar', uptake_original_unit: 'cm3(STP)/g', fitting_eligible: true, ineligibility_reason: null,
};
const evaluation = {
    dataset_name: 'Set', isotherm_name: 'Run A', adsorbent: 'Silica', adsorbate: 'N2',
    result: { regression: { minimum_relative_pressure: 0.04, maximum_relative_pressure: 0.21 } },
};

describe('BetEditorComponent', () => {
    let evaluated: { configuration: Record<string, unknown> }[] = [];
    let answer: () => { status: number; body: unknown };
    let saved: Record<string, unknown> | null = null;

    beforeEach(() => {
        evaluated = [];
        saved = null;
        answer = () => ({ status: 200, body: evaluation });
        vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
        vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
            const body = init?.body ? JSON.parse(String(init.body)) : null;
            let response: { status: number; body: unknown } = { status: 200, body: {} };
            if (url.includes('/bet/adsorbates')) response.body = { adsorbates: [] };
            else if (url.includes('/supported-units')) response.body = { pressure: [unit('Pa'), unit('bar'), unit('1')], uptake: [unit('mmol/g'), unit('cm3(STP)/g')] };
            else if (url.includes('/experiments')) response.body = { total: 1, experiments: [experiment] };
            else if (url.includes('/bet/evaluate')) {
                evaluated.push(body);
                response = answer();
            } else if (url.includes('/bet/analyses')) {
                saved = body;
                response = { status: 201, body: { id: 9 } };
            }
            return { ok: response.status < 400, status: response.status, json: async () => response.body };
        }));
        TestBed.configureTestingModule({
            imports: [BetEditorComponent],
            providers: [
                provideRouter([]),
                { provide: CoreWorkspaceStore, useValue: { datasets: signal([{ id: 2, name: 'Set' }]) } },
                { provide: ActivatedRoute, useValue: { snapshot: { queryParamMap: convertToParamMap({}) } } },
            ],
        }).overrideComponent(BetEditorComponent, { remove: { imports: [BetResultComponent] }, add: { imports: [ResultStubComponent] } });
    });
    afterEach(() => {
        vi.useRealTimers();
        vi.unstubAllGlobals();
    });

    async function setup() {
        const fixture = TestBed.createComponent(BetEditorComponent);
        const root = fixture.nativeElement as HTMLElement;
        const settle = async () => {
            fixture.detectChanges();
            await vi.advanceTimersByTimeAsync(400);
            fixture.detectChanges();
        };
        const choose = async (label: string, value: string) => {
            const field = Array.from(root.querySelectorAll('label')).find((item) => item.textContent!.trim().startsWith(label))!;
            const select = field.querySelector('select')!;
            select.value = value;
            select.dispatchEvent(new Event('change'));
            await settle();
        };
        await settle();
        await choose('Dataset', '2');
        await choose('Experiment', '4');
        return { fixture, root, settle };
    }
    const last = () => evaluated.at(-1)!.configuration;

    it('starts from the units of the experiment and shows why it cannot calculate yet', async () => {
        answer = () => ({ status: 400, body: { detail: 'Enter p₀ at the measuring temperature.' } });
        const { root } = await setup();
        expect(last()).toMatchObject({ saturation_pressure: null, saturation_pressure_unit: 'bar', uptake_unit: 'cm3(STP)/g', selection: 'automatic' });
        expect(root.textContent).toContain('Enter p₀ at the measuring temperature.');
        expect(root.querySelector<HTMLButtonElement>('button[type=submit]')!.disabled).toBe(true);
    });

    it('sets a manual range from two clicked points, in either order, and saves it', async () => {
        const { fixture, root, settle } = await setup();
        const result = fixture.debugElement.query((node) => node.componentInstance instanceof ResultStubComponent).componentInstance as ResultStubComponent;
        const before = evaluated.length;
        result.pointPicked.emit(0.2);
        await settle();
        expect(evaluated).toHaveLength(before);
        expect(root.textContent).toContain('Click the point at the other end');
        result.pointPicked.emit(0.05);
        await settle();
        expect(last()).toMatchObject({ selection: 'manual', minimum_relative_pressure: 0.05, maximum_relative_pressure: 0.2 });

        const navigate = vi.spyOn(TestBed.inject(Router), 'navigate').mockResolvedValue(true);
        root.querySelector<HTMLButtonElement>('button[type=submit]')!.click();
        await settle();
        expect(saved).toMatchObject({ name: 'Run A BET', dataset_id: 2, isotherm_id: 4, configuration: last() });
        expect(navigate).toHaveBeenCalledWith(['/modeling/bet', 9]);
    });

    it('starts a manual range from the automatic one and drops the limits when switching back', async () => {
        const { root, settle } = await setup();
        const press = async (label: string) => {
            Array.from(root.querySelectorAll('button')).find((button) => button.textContent === label)!.click();
            await settle();
        };
        await press('Manual');
        expect(last()).toMatchObject({ selection: 'manual', minimum_relative_pressure: 0.04, maximum_relative_pressure: 0.21 });
        await press('Automatic');
        expect(last()).toMatchObject({ selection: 'automatic', minimum_relative_pressure: null, maximum_relative_pressure: null });
    });
});
