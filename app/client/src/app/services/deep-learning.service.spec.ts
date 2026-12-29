import { TestBed } from '@angular/core/testing';
import { provideRouter, Router, type ActivatedRouteSnapshot, type RouterStateSnapshot, type UrlTree } from '@angular/router';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { machineLearningEntryGuard, machineLearningGuard, waitForMachineLearning } from '../core/guards/machine-learning.guard';
import { ModelingPageComponent } from '../features/modeling/modeling-page.component';
import type { DeepLearningStatus } from '../models/deep-learning.model';
import { DeepLearningService } from './deep-learning.service';
import { fetchApplicationCapabilities } from './system.service';

const allowed = { allowed: true, reason: null };
const refused = (reason: string) => ({ allowed: false, reason });

function deepLearningStatus(overrides: Partial<DeepLearningStatus> = {}): DeepLearningStatus {
    return {
        status: 'installed',
        available: true,
        reason: null,
        restart_required: false,
        warnings: [],
        actions: { install: refused('Already installed.'), repair: allowed, uninstall: allowed, verify: allowed, cancel: refused('Nothing is running.') },
        operation: null,
        verification: null,
        environment: {
            python_version: '3.14.7', platform: 'win32/AMD64', torch_version: '2.10.0+cu130', keras_version: '3.13.1',
            scikit_learn_version: '1.8.0', torch_cuda: '13.0', driver_cuda: '13.3', driver_version: '610.88',
            cuda_available: true, devices: ['Test GPU'], gpu_names: ['Test GPU'],
        },
        ...overrides,
    };
}

const running = (progress: number) => deepLearningStatus({
    status: 'installing',
    available: false,
    actions: { install: refused('Busy.'), repair: refused('Busy.'), uninstall: refused('Busy.'), verify: refused('Busy.'), cancel: allowed },
    operation: {
        id: 'op', action: 'install', status: 'running', phase: 'downloading', progress, last_line: 'Downloading torch',
        started_at: '2026-12-09T10:00:00+00:00', finished_at: null, error: null, warnings: [], log_path: 'C:/logs/op.log',
    },
});

function json(body: unknown, status = 200): Response {
    return { ok: status < 400, status, json: async () => body } as Response;
}

describe('DeepLearningService', () => {
    let statuses: DeepLearningStatus[];
    let machineLearning: boolean;
    const fetchMock = vi.fn<typeof fetch>();

    beforeEach(() => {
        vi.useFakeTimers();
        statuses = [];
        machineLearning = false;
        fetchMock.mockReset().mockImplementation(async (input) => {
            const url = String(input);
            if (url.endsWith('/system/capabilities')) {
                return json({ version: '3', features: { datasets: true, nist: true, fitting: true, machine_learning: machineLearning, training: machineLearning, checkpoints: machineLearning } });
            }
            if (url.includes('/deep-learning/status')) return json(statuses.length > 1 ? statuses.shift() : statuses[0]);
            return json({ detail: 'unexpected' }, 404);
        });
        vi.stubGlobal('fetch', fetchMock);
        TestBed.configureTestingModule({});
    });

    afterEach(() => {
        vi.useRealTimers();
        vi.unstubAllGlobals();
    });

    const statusCalls = () => fetchMock.mock.calls.filter(([url]) => String(url).includes('/deep-learning/status')).length;

    it('adds the Deep Learning tab when the startup verification finishes after Modeling was opened', async () => {
        TestBed.configureTestingModule({ providers: [provideRouter([])] });
        await fetchApplicationCapabilities(true); // Another test may have cached a positive answer.
        statuses = [
            deepLearningStatus({ status: 'verifying', available: false, verification: { running: true } as DeepLearningStatus['verification'] }),
            deepLearningStatus(),
        ];
        const fixture = TestBed.createComponent(ModelingPageComponent);
        const tabs = () => { fixture.detectChanges(); return (fixture.nativeElement as HTMLElement).textContent; };
        tabs();
        await vi.advanceTimersByTimeAsync(0);
        expect(tabs()).not.toContain('Deep Learning');
        machineLearning = true;
        await vi.advanceTimersByTimeAsync(1000);
        expect(tabs()).toContain('Deep Learning');
    });

    it('polls quickly while an operation runs, even with nobody watching, and refreshes capabilities when it ends', async () => {
        const service = TestBed.inject(DeepLearningService);
        statuses = [running(10), running(60), deepLearningStatus()];
        await service.refresh();
        expect(service.status()?.operation?.progress).toBe(10);
        expect(service.busy()).toBe(true);

        await vi.advanceTimersByTimeAsync(1000);
        expect(service.status()?.operation?.progress).toBe(60);
        machineLearning = true;
        await vi.advanceTimersByTimeAsync(1000);
        expect(service.status()?.status).toBe('installed');
        expect(service.capabilitiesVersion()).toBe(1);
        expect((await fetchApplicationCapabilities()).data?.features.machine_learning).toBe(true);

        const calls = statusCalls();
        await vi.advanceTimersByTimeAsync(60_000);
        expect(statusCalls()).toBe(calls);
    });

    it('polls slowly while watched and idle, and stops when released', async () => {
        const service = TestBed.inject(DeepLearningService);
        statuses = [deepLearningStatus()];
        const release = service.watch();
        await vi.advanceTimersByTimeAsync(0);
        expect(statusCalls()).toBe(1);
        await vi.advanceTimersByTimeAsync(5000);
        expect(statusCalls()).toBe(1);
        await vi.advanceTimersByTimeAsync(15_000);
        expect(statusCalls()).toBe(2);
        release();
        await vi.advanceTimersByTimeAsync(60_000);
        expect(statusCalls()).toBe(2);
    });

    it('lets the guard wait for a running verification instead of redirecting', async () => {
        const service = TestBed.inject(DeepLearningService);
        const verifying = deepLearningStatus({ status: 'verifying', available: false, verification: { running: true, started_at: null, completed_at: null, current: false, ok: null, error: null, cuda_available: null, cuda_error: null } });
        statuses = [verifying, verifying, deepLearningStatus()];
        await fetchApplicationCapabilities(true);
        const sleep = vi.fn(async () => undefined);
        await expect(waitForMachineLearning(service, sleep)).resolves.toBe(true);
        expect(sleep).toHaveBeenCalledTimes(2);

        statuses = [deepLearningStatus({ status: 'not_installed', available: false })];
        await expect(waitForMachineLearning(service, sleep)).resolves.toBe(false);
        expect(sleep).toHaveBeenCalledTimes(2);
    });

    it('sends deep learning routes to the settings that explain why they are unavailable', async () => {
        statuses = [deepLearningStatus({ status: 'not_installed', available: false })];
        await fetchApplicationCapabilities(true);
        for (const guard of [machineLearningGuard, machineLearningEntryGuard]) {
            const target = await TestBed.runInInjectionContext(() => guard({} as ActivatedRouteSnapshot, {} as RouterStateSnapshot));
            expect(TestBed.inject(Router).serializeUrl(target as UrlTree)).toBe('/settings?section=deep-learning');
        }
    });
});
