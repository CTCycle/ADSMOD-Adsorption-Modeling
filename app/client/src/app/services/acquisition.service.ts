// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { Injectable, inject, signal } from '@angular/core';
import { Subject } from 'rxjs';
import type { NISTCategory, PublicDataSyncRun } from '../models/public-data.model';
import { isActiveStatus, NIST_COLLECTIONS } from '../shared/utils/job-presentation';
import { JobsMonitorService } from './jobs-monitor.service';
import { fetchPublicDataSyncRun, startPublicDataSync, type ApiResult } from './public-data.service';

const AVAILABILITY_POLL_MS = 800;
export const AVAILABILITY_KEY = 'nist:index:all';

/** Owns acquisition requests, so they and their failures outlive the page that started them. */
@Injectable({ providedIn: 'root' })
export class AcquisitionService {
    private readonly jobs = inject(JobsMonitorService);
    private readonly pending = signal<ReadonlySet<string>>(new Set());

    readonly error = signal<string | null>(null);
    /** Emits after each NIST collection's availability has been checked. */
    readonly availabilityChecked = new Subject<void>();

    isSubmitting(key: string): boolean {
        return this.pending().has(key);
    }

    isBusy(source: string, key: string): boolean {
        return this.jobs.activeRuns().some(
            (run) => run.source_key === source && (run.parameters['category'] === key || run.operation === key),
        );
    }

    /** Resolves true once the backend accepted the run, so callers keep user input on failure. */
    async submit(key: string, request: () => Promise<ApiResult<PublicDataSyncRun>>): Promise<boolean> {
        if (this.isSubmitting(key)) return false;
        this.error.set(null);
        this.markSubmitting(key, true);
        try {
            const result = await request();
            if (!result.data) {
                this.error.set(result.error);
                return false;
            }
            this.jobs.track(result.data.id);
            void this.jobs.refresh();
            return true;
        } finally {
            this.markSubmitting(key, false);
        }
    }

    /** Checks each idle NIST collection in turn, stopping at the first failure. */
    async checkAllAvailability(): Promise<void> {
        if (this.isSubmitting(AVAILABILITY_KEY)) return;
        this.error.set(null);
        this.markSubmitting(AVAILABILITY_KEY, true);
        try {
            for (const { category } of NIST_COLLECTIONS) {
                if (this.isBusy('nist', category)) continue;
                if (!(await this.checkAvailability(category))) break;
            }
        } finally {
            this.markSubmitting(AVAILABILITY_KEY, false);
        }
    }

    /** Availability probes are not listed as jobs: poll the single run directly. */
    private async checkAvailability(category: NISTCategory): Promise<boolean> {
        const started = await startPublicDataSync({ source_key: 'nist', operation: 'nist_index', category });
        let { data: run, error } = started;
        while (run && isActiveStatus(run.status)) {
            await new Promise((resolve) => window.setTimeout(resolve, AVAILABILITY_POLL_MS));
            ({ data: run, error } = await fetchPublicDataSyncRun(run.id));
        }
        if (!run) {
            this.error.set(error);
            return false;
        }
        this.availabilityChecked.next();
        if (run.status === 'completed') return true;
        this.error.set(run.error_detail || `Availability check ${run.status.replaceAll('_', ' ')}.`);
        return false;
    }

    private markSubmitting(key: string, active: boolean): void {
        const next = new Set(this.pending());
        if (active) next.add(key);
        else next.delete(key);
        this.pending.set(next);
    }
}
