// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { signal } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { CoreWorkspaceStore } from '../../../core/state/core-workspace.store';
import { BetListComponent } from './bet-list.component';

const summary = { id: 1, name: 'Run A', dataset_id: 2, isotherm_id: 4, dataset_name: 'Set', isotherm_name: 'A', adsorbent: 'Silica', created_at: '2026-12-28T10:00:00Z', verdict: 'invalid', surface_area_m2_g: null, c_constant: null, stale: true };

describe('BetListComponent', () => {
    let calls: { url: string; method: string }[] = [];

    beforeEach(() => {
        calls = [];
        vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
            const method = init?.method ?? 'GET';
            calls.push({ url, method });
            const status = method === 'DELETE' ? 204 : 200;
            return { ok: true, status, json: async () => ({ items: [summary], total: 21, page: 2, page_size: 20 }) };
        }));
        TestBed.configureTestingModule({
            imports: [BetListComponent],
            providers: [provideRouter([]), { provide: CoreWorkspaceStore, useValue: { datasets: signal([{ id: 2, name: 'Set' }]) } }],
        });
    });
    afterEach(() => vi.unstubAllGlobals());

    it('shows no area for an invalid analysis and marks stale ones', async () => {
        const fixture = TestBed.createComponent(BetListComponent);
        fixture.detectChanges();
        await vi.waitFor(() => {
            fixture.detectChanges();
            expect(fixture.nativeElement.querySelector('.session-row')).not.toBeNull();
        });
        const row = fixture.nativeElement.querySelector('.session-row') as HTMLElement;
        expect(row.querySelector('[data-label="Area (m²/g)"]')!.textContent).toBe('—');
        expect(row.querySelector('.session-status')!.textContent).toBe('Invalid');
        expect(row.querySelector('.session-stale')).not.toBeNull();
    });

    it('returns to the previous page after deleting the last analysis on a page', async () => {
        const fixture = TestBed.createComponent(BetListComponent);
        const component = fixture.componentInstance as unknown as {
            list: () => unknown; update(change: object): void; deleteTarget: { set(value: unknown): void }; confirmDelete(): Promise<void>;
        };
        fixture.detectChanges();
        component.update({ page: 2 });
        await vi.waitFor(() => expect(component.list()).not.toBeNull());
        component.deleteTarget.set(summary);
        await component.confirmDelete();
        expect(calls.some((call) => call.method === 'DELETE' && call.url.endsWith('/bet/analyses/1'))).toBe(true);
        expect(calls.at(-1)!.url).toContain('page=1&');
    });
});
