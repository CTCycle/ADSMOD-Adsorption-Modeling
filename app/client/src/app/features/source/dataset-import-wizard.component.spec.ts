// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { TestBed } from '@angular/core/testing';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { ImportIssue } from '../../models/dataset.model';
import { DatasetImportWizardComponent, observationIssues } from './dataset-import-wizard.component';

function issue(overrides: Partial<ImportIssue>): ImportIssue {
    return {
        code: 'invalid_row',
        severity: 'error',
        message: 'Row is invalid',
        column: null,
        source_row: 4,
        experiment: 'Mix1',
        remediation: null,
        ...overrides,
    };
}

describe('observationIssues', () => {
    it('keeps a species-column issue on that species of the row only', () => {
        const issues = [issue({ adsorbate: 'CO2' })];

        expect(observationIssues(issues, { source_row: 4, adsorbate: 'CO2' })).toEqual(issues);
        expect(observationIssues(issues, { source_row: 4, adsorbate: 'N2' })).toEqual([]);
    });

    it('applies row-wide issues to every species of the row', () => {
        const issues = [issue({ adsorbate: null }), issue({ source_row: 5 })];

        expect(observationIssues(issues, { source_row: 4, adsorbate: 'N2' })).toEqual([issues[0]]);
    });
});

describe('DatasetImportWizardComponent focus', () => {
    afterEach(() => vi.unstubAllGlobals());

    it('keeps focus in the dialog when a step removes the pressed button', async () => {
        const preview = {
            detected_structure: 'atomic',
            structure_confidence: 1,
            row_count: 0,
            column_count: 0,
            columns: [],
            preview_rows: [],
            guidance: [],
            proposed_grouping_columns: [],
            proposed_species_columns: [],
            proposed_pressure_basis: 'absolute',
        };
        vi.stubGlobal('fetch', vi.fn(async (url: RequestInfo | URL) => ({
            ok: true,
            status: 200,
            json: async () => (String(url).includes('preview') ? preview : {}),
        })));
        const fixture = TestBed.createComponent(DatasetImportWizardComponent);
        fixture.componentRef.setInput('file', new File(['a'], 'a.csv'));
        document.body.append(fixture.nativeElement);
        const element = fixture.nativeElement as HTMLElement;
        const review = () => Array.from(element.querySelectorAll('button'))
            .find((button) => button.textContent?.includes('Review mapping'));
        await vi.waitFor(() => {
            fixture.detectChanges();
            expect(review()?.disabled).toBe(false);
        });
        const closed = vi.fn();
        fixture.componentInstance.closed.subscribe(closed);

        review()?.focus();
        review()?.click();
        fixture.detectChanges();
        await fixture.whenStable();

        expect(element.querySelector('[role="dialog"]')?.contains(document.activeElement)).toBe(true);
        document.activeElement?.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
        expect(closed).toHaveBeenCalled();
        element.remove();
    });
});
