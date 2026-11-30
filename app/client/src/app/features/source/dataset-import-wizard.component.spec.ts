// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import type { ImportIssue } from '../../models/dataset.model';
import { observationIssues } from './dataset-import-wizard.component';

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
