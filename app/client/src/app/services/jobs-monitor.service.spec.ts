// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { TestBed } from '@angular/core/testing';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { UnifiedJob } from '../models/job.model';
import { JobsMonitorService } from './jobs-monitor.service';

const job = (status: string): UnifiedJob => ({ id: 'run-1', status, run: null }) as UnifiedJob;

describe('JobsMonitorService', () => {
    let jobs: UnifiedJob[] = [];
    const fetchMock = vi.fn(async () => {
        const body = { jobs, active_count: jobs.filter((item) => item.status === 'running').length };
        return { ok: true, json: async () => body };
    });
    let monitor: JobsMonitorService;
    let ended: string[];

    beforeEach(() => {
        jobs = [];
        fetchMock.mockClear();
        vi.stubGlobal('fetch', fetchMock);
        TestBed.resetTestingModule();
        monitor = TestBed.inject(JobsMonitorService);
        ended = [];
        monitor.finished.subscribe((items) => ended.push(...items.map((item) => item.status)));
    });

    afterEach(() => vi.unstubAllGlobals());

    it('requests again when asked during a request that may predate the change', async () => {
        const first = monitor.refresh();
        const second = monitor.refresh();
        const third = monitor.refresh();
        jobs = [job('running')];
        await Promise.all([first, second, third]);

        expect(fetchMock).toHaveBeenCalledTimes(2);
        expect(monitor.jobs()).toHaveLength(1);
    });

    it('reports a submitted job once even if it was never polled as active', async () => {
        monitor.track('run-1');
        jobs = [job('failed')];
        await monitor.refresh();
        await monitor.refresh();

        expect(ended).toEqual(['failed']);
    });

    it('reports a resumed job again and ignores history it never followed', async () => {
        jobs = [job('completed')];
        await monitor.refresh();
        expect(ended).toEqual([]);

        for (const status of ['running', 'interrupted', 'running', 'completed']) {
            jobs = [job(status)];
            await monitor.refresh();
        }
        expect(ended).toEqual(['interrupted', 'completed']);
    });
});
