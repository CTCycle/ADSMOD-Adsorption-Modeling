import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DatabaseSettings, SettingsResponse, UserSettings } from '../../models/settings.model';
import { SettingsPageComponent } from './settings-page.component';

const defaults: UserSettings = {
    datasets: { allowed_extensions: ['.csv', '.xls', '.xlsx'], column_detection_cutoff: 0.6 },
    nist: { parallel_tasks: 40 },
    public_data: {
        request_timeout_seconds: 20,
        retry_attempts: 3,
        retry_backoff_max_seconds: 30,
        pubchem_parallel_requests: 2,
        cod_max_interactive_results: 250,
        health_cache_ttl_seconds: 900,
        sync_batch_size: 50,
        sync_max_records_per_run: 200,
        sync_max_concurrent_jobs: 1,
        sync_response_size_limit_bytes: 67_108_864,
        sync_resume_on_startup: false,
        auto_resolve_uploaded_species: true,
        auto_sync_enabled: false,
        auto_sync_categories: [],
        auto_sync_interval_hours: 24,
        auto_sync_fraction: 1,
    },
    fitting: {
        default_max_iterations: 1000,
        max_iterations_upper_bound: 1_000_000_000,
        preview_row_limit: 20,
        best_model_metric: 'aicc',
    },
    jobs: { polling_interval: 1 },
    training: {
        use_jit: false,
        jit_backend: 'inductor',
        use_mixed_precision: false,
        dataloader_workers: 0,
        persistent_workers: false,
    },
};

const fetchMock = vi.fn<typeof fetch>();
let machineLearning = true;

function json(body: unknown, status = 200): Response {
    return { ok: status < 400, status, json: async () => body } as Response;
}

function capabilitiesResponse(): Response {
    return json({
        version: '4.0.0',
        features: { datasets: true, nist: true, fitting: true, machine_learning: machineLearning, training: machineLearning, checkpoints: machineLearning },
    });
}

type DeepLearningScenario = 'idle' | 'running' | 'failed-repair';
let deepLearningScenario: DeepLearningScenario = 'idle';

function deepLearningStatusResponse(): Response {
    const allowed = { allowed: true, reason: null };
    const refused = (reason: string) => ({ allowed: false, reason });
    const running = deepLearningScenario === 'running';
    const installed = machineLearning && !running;
    const operation = running
        ? { id: 'abc', action: 'install', status: 'running', phase: 'downloading', progress: 42, last_line: 'Downloading torch (2.4GiB)', started_at: '2026-12-09T10:00:00+00:00', finished_at: null, error: null, warnings: [], log_path: 'C:/data/deep_learning/logs/op.log' }
        : deepLearningScenario === 'failed-repair'
            ? { id: 'def', action: 'repair', status: 'failed', phase: 'downloading', progress: null, last_line: null, started_at: '2026-12-09T10:00:00+00:00', finished_at: '2026-12-09T10:01:00+00:00', error: { code: 'network', summary: 'uv exited with code 2: error sending request', hint: 'Check the internet connection. The previous environment was restored.' }, warnings: [], log_path: 'C:/data/deep_learning/logs/op.log' }
            : null;
    return json({
        status: running ? 'installing' : installed ? 'installed' : 'not_installed',
        available: installed,
        reason: running ? 'Install is running.' : null,
        restart_required: false,
        warnings: [],
        actions: {
            install: running || installed ? refused('Not now.') : allowed,
            repair: installed ? allowed : refused('Nothing to repair; use Install.'),
            uninstall: installed ? allowed : refused('Nothing to uninstall.'),
            verify: installed ? allowed : refused('Install the packages first.'),
            cancel: running ? allowed : refused('Nothing is running.'),
        },
        operation,
        verification: null,
        environment: {
            python_version: '3.14.7', platform: 'win32/AMD64',
            torch_version: installed ? '2.10.0+cu130' : null, keras_version: installed ? '3.13.1' : null,
            scikit_learn_version: installed ? '1.8.0' : null, torch_cuda: installed ? '13.0' : null, driver_cuda: '13.2',
            driver_version: '610.88', cuda_available: installed ? true : null, devices: [], gpu_names: ['NVIDIA Test GPU'],
        },
    });
}

function apiResponse(current: UserSettings = defaults, pendingRestartFields: string[] = []): Response {
    const body: SettingsResponse = {
        status: 'success',
        current: structuredClone(current),
        defaults: structuredClone(defaults),
        restart_required: pendingRestartFields.length > 0,
        restart_required_fields: ['public_data.sync_resume_on_startup'],
        pending_restart_fields: pendingRestartFields,
    };
    return { ok: true, status: 200, json: async () => body } as Response;
}

function databaseResponse(): Response {
    const body: DatabaseSettings = {
        status: 'success',
        backend: 'sqlite',
        connected: true,
        sqlite_path: 'data/database.db',
        engine: null,
        host: null,
        port: null,
        database_name: null,
        username: null,
        ssl: false,
        ssl_ca: null,
        connect_timeout: 30,
        password_configured: false,
    };
    return { ok: true, status: 200, json: async () => body } as Response;
}

describe('SettingsPageComponent automatic persistence', () => {
    let persistedSettings: UserSettings;

    beforeEach(async () => {
        persistedSettings = structuredClone(defaults);
        machineLearning = true;
        deepLearningScenario = 'idle';
        fetchMock.mockReset().mockImplementation(async (input, init) => {
            const url = String(input);
            if (url.endsWith('/system/capabilities')) return capabilitiesResponse();
            if (url.includes('/deep-learning/status')) return deepLearningStatusResponse();
            if (url.includes('/deep-learning/log')) return json({ path: 'C:/data/deep_learning/logs/op.log', lines: ['Downloading torch (2.4GiB)'] });
            if (url.includes('/deep-learning/plan')) {
                return json({
                    action: 'install', allowed: true,
                    checks: [{ name: 'Disk space', status: 'ok', detail: '400.0 GB free' }],
                    packages: ['torch', 'keras'], download_bytes: 3_000_000_000, download_estimated: true,
                });
            }
            if (url.includes('/deep-learning/operations')) {
                deepLearningScenario = 'running';
                return json({ operation_id: 'abc', action: 'install' }, 202);
            }
            if (url.endsWith('/database/switch')) {
                return { ok: false, status: 503, json: async () => ({ detail: 'Database switch failed.' }) } as Response;
            }
            if (url.includes('/database')) return databaseResponse();
            if (init?.method === 'PUT') {
                persistedSettings = JSON.parse(String(init.body)) as UserSettings;
                const restartFields = persistedSettings.public_data.sync_resume_on_startup
                    ? ['public_data.sync_resume_on_startup']
                    : [];
                return apiResponse(persistedSettings, restartFields);
            }
            return apiResponse(persistedSettings);
        });
        vi.stubGlobal('fetch', fetchMock);
        // jsdom does not implement scrolling; the page only uses it to reveal the selected tab.
        Element.prototype.scrollIntoView = vi.fn();
        await TestBed.configureTestingModule({
            imports: [SettingsPageComponent],
            providers: [provideRouter([])],
        }).compileComponents();
    });

    afterEach(() => {
        vi.useRealTimers();
        vi.unstubAllGlobals();
        TestBed.resetTestingModule();
    });

    async function createPage() {
        const fixture = TestBed.createComponent(SettingsPageComponent);
        fixture.detectChanges();
        await vi.waitFor(() => {
            fixture.detectChanges();
            const appSettingsLoaded = fixture.nativeElement.querySelector('#setting-detection-cutoff');
            const appSettingsFailed = fixture.nativeElement.querySelector('[role="alert"]');
            expect(Boolean(appSettingsLoaded || appSettingsFailed)).toBe(true);
        });
        return fixture;
    }

    async function openDatabaseTab(fixture: Awaited<ReturnType<typeof createPage>>) {
        const databaseTab = fixture.nativeElement.querySelector('#settings-tab-database') as HTMLButtonElement | null;
        const databaseButton = Array.from(
            (fixture.nativeElement as HTMLElement).querySelectorAll<HTMLButtonElement>('button'),
        ).find((button) => button.textContent?.includes('Database settings')) as HTMLButtonElement | undefined;
        const opener = databaseTab ?? databaseButton;
        expect(opener).not.toBeNull();
        opener?.click();
        fixture.detectChanges();
        await vi.waitFor(() => {
            fixture.detectChanges();
            expect(fixture.nativeElement.querySelector('#database-backend')).not.toBeNull();
        });
    }

    async function advanceAutosave(milliseconds = 400) {
        await vi.advanceTimersByTimeAsync(milliseconds);
        for (let attempt = 0; attempt < 12; attempt += 1) await Promise.resolve();
    }

    function settingsWrites() {
        return fetchMock.mock.calls.filter(([, init]) => init?.method === 'PUT');
    }

    it('debounces edits and saves automatically without save, apply, cancel, or discard controls', async () => {
        const fixture = await createPage();
        vi.useFakeTimers();
        const cutoff = fixture.nativeElement.querySelector('#setting-detection-cutoff') as HTMLInputElement;
        cutoff.value = '0.75';
        cutoff.dispatchEvent(new Event('input', { bubbles: true }));
        fixture.detectChanges();

        expect(settingsWrites()).toHaveLength(0);
        await advanceAutosave(399);
        expect(settingsWrites()).toHaveLength(0);
        await advanceAutosave(1);
        expect(settingsWrites()).toHaveLength(1);
        const saved = JSON.parse(String(settingsWrites()[0][1]?.body)) as UserSettings;
        expect(saved.datasets.column_detection_cutoff).toBe(0.75);
        expect('runtime' in saved).toBe(false);
        const headerButtons = Array.from(
            fixture.nativeElement.querySelectorAll('.settings-header button'),
        ) as HTMLButtonElement[];
        expect(headerButtons.map((button) => button.textContent?.trim())).toEqual(['Reset all to defaults']);
        expect(fixture.nativeElement.querySelector('[role="alertdialog"]')).toBeNull();
        expect(fixture.nativeElement.querySelector('.settings-actions')).toBeNull();
    });

    it('autosaves controls across all four application-settings tabs', async () => {
        const fixture = await createPage();
        await vi.waitFor(() => {
            fixture.detectChanges();
            expect(fixture.nativeElement.querySelector('#settings-tab-training')).not.toBeNull();
        });
        vi.useFakeTimers();

        const edits: Array<{
            tab: string;
            selector: string;
            value: string;
            event: string;
            verify: (settings: UserSettings) => unknown;
            expected: unknown;
        }> = [
            {
                tab: 'import',
                selector: '#setting-detection-cutoff',
                value: '0.75',
                event: 'input',
                verify: (settings) => settings.datasets.column_detection_cutoff,
                expected: 0.75,
            },
            {
                tab: 'public-data',
                selector: '#setting-timeout',
                value: '22',
                event: 'input',
                verify: (settings) => settings.public_data.request_timeout_seconds,
                expected: 22,
            },
            {
                tab: 'fitting',
                selector: '#setting-best-metric',
                value: 'rmse',
                event: 'change',
                verify: (settings) => settings.fitting.best_model_metric,
                expected: 'rmse',
            },
            {
                tab: 'training',
                selector: '#setting-jit-backend',
                value: 'eager',
                event: 'change',
                verify: (settings) => settings.training.jit_backend,
                expected: 'eager',
            },
        ];

        for (const edit of edits) {
            const tab = fixture.nativeElement.querySelector('#settings-tab-' + edit.tab) as HTMLButtonElement;
            tab.click();
            fixture.detectChanges();
            const input = fixture.nativeElement.querySelector(edit.selector) as HTMLInputElement | HTMLSelectElement;
            input.value = edit.value;
            input.dispatchEvent(new Event(edit.event, { bubbles: true }));
            fixture.detectChanges();
            const before = settingsWrites().length;
            await advanceAutosave();
            expect(settingsWrites()).toHaveLength(before + 1);
            const written = JSON.parse(String(settingsWrites().at(-1)?.[1]?.body)) as UserSettings;
            expect(edit.verify(written)).toBe(edit.expected);
        }
    });

    it('locks the last allowed extension so the stored list always matches the ticks', async () => {
        const fixture = await createPage();
        vi.useFakeTimers();
        const boxes = Array.from(
            fixture.nativeElement.querySelectorAll('.settings-choice input') as NodeListOf<HTMLInputElement>,
        );
        for (const box of boxes) {
            box.click();
            fixture.detectChanges();
            await advanceAutosave();
        }

        expect(boxes.map((box) => box.checked)).toEqual([false, false, true]);
        expect(boxes.map((box) => box.disabled)).toEqual([false, false, true]);
        const written = JSON.parse(String(settingsWrites().at(-1)?.[1]?.body)) as UserSettings;
        expect(written.datasets.allowed_extensions).toEqual(['.xlsx']);
        expect(fixture.nativeElement.textContent).not.toContain('Correct the values to save.');
    });

    it('removes runtime controls from the UI and runtime fields from saved settings', async () => {
        const fixture = await createPage();
        expect(fixture.nativeElement.querySelector('#settings-tab-runtime')).toBeNull();
        expect(fixture.nativeElement.querySelector('#setting-backend-port')).toBeNull();
        expect(fixture.nativeElement.querySelector('#setting-frontend-port')).toBeNull();
        expect(fixture.nativeElement.querySelector('#setting-host')).toBeNull();

        vi.useFakeTimers();
        const cutoff = fixture.nativeElement.querySelector('#setting-detection-cutoff') as HTMLInputElement;
        cutoff.value = '0.7';
        cutoff.dispatchEvent(new Event('input', { bubbles: true }));
        fixture.detectChanges();
        await advanceAutosave();
        const payload = JSON.parse(String(settingsWrites()[0]?.[1]?.body || '{}')) as Record<string, unknown>;
        expect(payload).not.toHaveProperty('runtime');
    });

    it('serializes rapid edits and writes the newest complete settings snapshot last', async () => {
        const deferred: { releaseFirst?: () => void; firstStarted?: () => void } = {};
        let writeCount = 0;
        const firstRequestStarted = new Promise<void>((resolve) => { deferred.firstStarted = resolve; });
        fetchMock.mockImplementation(async (input, init) => {
            const url = String(input);
            if (url.includes('/database')) return databaseResponse();
            if (init?.method === 'PUT') {
                writeCount += 1;
                const next = JSON.parse(String(init.body)) as UserSettings;
                if (writeCount === 1) {
                    deferred.firstStarted?.();
                    await new Promise<void>((resolve) => { deferred.releaseFirst = resolve; });
                }
                persistedSettings = next;
                return apiResponse(next);
            }
            return apiResponse(persistedSettings);
        });
        const fixture = await createPage();
        vi.useFakeTimers();

        const cutoff = fixture.nativeElement.querySelector('#setting-detection-cutoff') as HTMLInputElement;
        cutoff.value = '0.65';
        cutoff.dispatchEvent(new Event('input', { bubbles: true }));
        fixture.detectChanges();
        await advanceAutosave();
        await firstRequestStarted;

        const previewRows = fixture.nativeElement.querySelector('#setting-preview-rows') as HTMLInputElement;
        previewRows.value = '35';
        previewRows.dispatchEvent(new Event('input', { bubbles: true }));
        fixture.detectChanges();
        await advanceAutosave();

        deferred.releaseFirst?.();
        await vi.waitFor(() => expect(settingsWrites()).toHaveLength(2));
        const writes = settingsWrites().map(([, init]) => JSON.parse(String(init?.body)) as UserSettings);
        expect(writes[0].datasets.column_detection_cutoff).toBe(0.65);
        expect(writes[1].datasets.column_detection_cutoff).toBe(0.65);
        expect(writes[1].fitting.preview_row_limit).toBe(35);
        expect(persistedSettings.fitting.preview_row_limit).toBe(35);
    });

    it('keeps failed edits visible and retries them through autosave or route navigation', async () => {
        let failNextWrite = true;
        fetchMock.mockImplementation(async (input, init) => {
            const url = String(input);
            if (url.includes('/database')) return databaseResponse();
            if (init?.method === 'PUT') {
                if (failNextWrite) {
                    failNextWrite = false;
                    return { ok: false, status: 503, json: async () => ({ detail: 'Database unavailable.' }) } as Response;
                }
                persistedSettings = JSON.parse(String(init.body)) as UserSettings;
                return apiResponse(persistedSettings);
            }
            return apiResponse(persistedSettings);
        });
        const fixture = await createPage();
        vi.useFakeTimers();
        const cutoff = fixture.nativeElement.querySelector('#setting-detection-cutoff') as HTMLInputElement;
        cutoff.value = '0.75';
        cutoff.dispatchEvent(new Event('input', { bubbles: true }));
        fixture.detectChanges();
        await advanceAutosave();

        expect(fixture.nativeElement.textContent).toContain('Changes could not be saved');
        expect(cutoff.value).toBe('0.75');
        expect(fixture.nativeElement.querySelector('[role="alertdialog"]')).toBeNull();

        expect(await fixture.componentInstance.canLeave()).toBe(true);
        expect(persistedSettings.datasets.column_detection_cutoff).toBe(0.75);
        expect(fixture.nativeElement.textContent).toContain('Saved and applied.');
    });

    it('keeps database edits unapplied until the explicit switch action', async () => {
        const fixture = await createPage();
        await openDatabaseTab(fixture);
        const path = fixture.nativeElement.querySelector('#database-sqlite-path') as HTMLInputElement;
        path.value = 'data/another.db';
        path.dispatchEvent(new Event('input', { bubbles: true }));
        fixture.detectChanges();

        expect(settingsWrites()).toHaveLength(0);
        expect(fetchMock.mock.calls.some(([url]) => String(url).endsWith('/database/switch'))).toBe(false);

        const switchButton = Array.from(fixture.nativeElement.querySelectorAll('button') as NodeListOf<HTMLButtonElement>)
            .find((button) => button.textContent?.includes('Switch database')) as HTMLButtonElement;
        switchButton.click();
        fixture.detectChanges();
        await vi.waitFor(() => {
            expect(fetchMock.mock.calls.some(([url, init]) =>
                String(url).endsWith('/database/switch') && init?.method === 'POST',
            )).toBe(true);
        });
        expect(fetchMock.mock.calls.some(([url, init]) =>
            String(url).endsWith('/database/switch') && init?.method === 'POST',
        )).toBe(true);
        expect(settingsWrites()).toHaveLength(0);
    });

    it('resets every setting to defaults only after confirmation', async () => {
        const fixture = await createPage();
        vi.useFakeTimers();
        const element = fixture.nativeElement as HTMLElement;
        const cutoff = element.querySelector('#setting-detection-cutoff') as HTMLInputElement;
        cutoff.value = '0.75';
        cutoff.dispatchEvent(new Event('input', { bubbles: true }));
        fixture.detectChanges();
        await advanceAutosave();
        expect(settingsWrites()).toHaveLength(1);

        const openDialog = () => {
            (element.querySelector('.settings-reset') as HTMLButtonElement).click();
            fixture.detectChanges();
        };
        openDialog();
        expect(element.querySelector('[role="alertdialog"]')).not.toBeNull();
        (element.querySelector('[role="alertdialog"] .button.secondary') as HTMLButtonElement).click();
        fixture.detectChanges();
        await advanceAutosave();
        expect(element.querySelector('[role="alertdialog"]')).toBeNull();
        expect(settingsWrites()).toHaveLength(1);

        openDialog();
        (element.querySelector('.confirm-destructive') as HTMLButtonElement).click();
        fixture.detectChanges();
        await advanceAutosave();
        expect(settingsWrites()).toHaveLength(2);
        expect(JSON.parse(String(settingsWrites()[1][1]?.body)).datasets.column_detection_cutoff).toBe(defaults.datasets.column_detection_cutoff);
        expect(element.querySelector('[role="alertdialog"]')).toBeNull();
    });

    it('groups the categories, keeps one panel frame and moves with the arrow keys', async () => {
        const fixture = await createPage();
        await vi.waitFor(() => {
            fixture.detectChanges();
            expect(fixture.nativeElement.querySelector('#settings-tab-training')).not.toBeNull();
        });
        const element = fixture.nativeElement as HTMLElement;
        expect(Array.from(element.querySelectorAll('.settings-tab-group')).map((item) => item.textContent?.trim())).toEqual(['Data', 'Modeling', 'System']);
        expect(element.querySelectorAll('[role="tabpanel"]')).toHaveLength(1);

        const first = element.querySelector('#settings-tab-import') as HTMLButtonElement;
        first.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowDown', bubbles: true }));
        fixture.detectChanges();
        expect(element.querySelector('#settings-tab-public-data')?.getAttribute('aria-selected')).toBe('true');
        expect(element.querySelector('.settings-header h2')?.textContent).toContain('Public data');
        expect(element.querySelector('#setting-nist-concurrency')).not.toBeNull();
    });

    it('keeps database settings available when application settings cannot load', async () => {
        fetchMock.mockImplementation(async (input) => {
            if (String(input).includes('/database')) return databaseResponse();
            return { ok: false, status: 503, json: async () => ({ detail: 'Settings unavailable.' }) } as Response;
        });
        const fixture = await createPage();
        (fixture.nativeElement.querySelector('#settings-tab-database') as HTMLButtonElement).click();
        fixture.detectChanges();
        await vi.waitFor(() => {
            fixture.detectChanges();
            expect(fixture.nativeElement.querySelector('#database-backend')).not.toBeNull();
        });

        expect(fixture.nativeElement.textContent).toContain('Database');
        expect(fixture.nativeElement.querySelector('#database-backend')).not.toBeNull();
        expect(fixture.nativeElement.textContent).toContain('SQLite');
    });

    it('hides the Training tab until deep learning is verified', async () => {
        machineLearning = false;
        const fixture = await createPage();
        await vi.waitFor(() => fixture.detectChanges());
        expect(fixture.nativeElement.querySelector('#settings-tab-training')).toBeNull();
        expect(fixture.nativeElement.querySelector('#settings-tab-deep-learning')).not.toBeNull();
    });

    async function openDeepLearning(expected: string) {
        const fixture = await createPage();
        (fixture.nativeElement.querySelector('#settings-tab-deep-learning') as HTMLButtonElement).click();
        await vi.waitFor(() => {
            fixture.detectChanges();
            expect(fixture.nativeElement.querySelector('[data-testid="dl-indicator"]')?.textContent).toContain(expected);
        });
        const button = (label: string) =>
            Array.from((fixture.nativeElement as HTMLElement).querySelectorAll<HTMLButtonElement>('.settings-action-buttons button')).find((item) => item.textContent?.trim() === label);
        return { fixture, button };
    }

    it('enables only the operations the backend allows', async () => {
        machineLearning = false;
        const { button } = await openDeepLearning('Not installed');
        expect(button('Install')?.disabled).toBe(false);
        expect(button('Repair')?.disabled).toBe(true);
        expect(button('Uninstall')?.disabled).toBe(true);
        expect(button('Verify')?.disabled).toBe(true);
        expect(button('Repair')?.title).toContain('Nothing to repair');
        expect(button('Cancel')).toBeUndefined();
    });

    it('confirms the preflight plan, then follows the running install without closing ADSMOD', async () => {
        machineLearning = false;
        const { fixture, button } = await openDeepLearning('Not installed');
        const operationCalls = () => fetchMock.mock.calls.filter(([url]) => String(url).includes('/deep-learning/operations'));
        button('Install')?.click();
        await vi.waitFor(() => {
            fixture.detectChanges();
            expect(button('Confirm install')).toBeDefined();
        });
        expect(operationCalls()).toHaveLength(0);
        expect(fixture.nativeElement.textContent).toContain('Disk space');
        expect(fixture.nativeElement.textContent).toContain('ADSMOD keeps running');

        button('Confirm install')?.click();
        await vi.waitFor(() => expect(operationCalls()).toHaveLength(1));
        expect(JSON.parse(String(operationCalls()[0][1]?.body))).toEqual({ action: 'install' });
        await vi.waitFor(() => {
            fixture.detectChanges();
            expect(fixture.nativeElement.querySelector('[data-testid="dl-indicator"]')?.textContent).toContain('Installing');
        });
        expect(fixture.nativeElement.querySelector('[role="progressbar"]')?.getAttribute('aria-valuenow')).toBe('42');
        expect(fixture.nativeElement.textContent).toContain('Downloading torch');
        expect(button('Cancel')?.disabled).toBe(false);
        expect(button('Install')?.disabled).toBe(true);
        expect(button('Repair')?.disabled).toBe(true);
    });

    it('shows the last failure even when the packages still work', async () => {
        deepLearningScenario = 'failed-repair';
        const { fixture, button } = await openDeepLearning('Installed');
        const alert = fixture.nativeElement.querySelector('.settings-message.error[role="alert"]') as HTMLElement;
        expect(alert.textContent).toContain('Last repair failed');
        expect(alert.textContent).toContain('previous environment was restored');
        expect(button('Repair')?.disabled).toBe(false);
    });

    it('shows the restart marker only when the active database has pending startup settings', async () => {
        const current = await createPage();
        expect(current.nativeElement.querySelector('.settings-message.restart')).toBeNull();
        current.destroy();

        fetchMock.mockImplementation(async (input) =>
            String(input).includes('/database')
                ? databaseResponse()
                : apiResponse(defaults, ['public_data.sync_resume_on_startup']),
        );
        const pending = await createPage();
        expect(pending.nativeElement.querySelector('.settings-message.restart strong')?.textContent).toContain('Restart required');
        expect(pending.nativeElement.querySelector('.settings-message.restart')).not.toBeNull();
    });
});
