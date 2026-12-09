// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { DestroyRef, Injectable, computed, inject, signal } from '@angular/core';
import { API_BASE_URL } from '../core/config/api-base-url';
import type { DeepLearningAction, DeepLearningLog, DeepLearningPlan, DeepLearningStatus } from '../models/deep-learning.model';
import { extractErrorMessage, fetchWithTimeout, HTTP_TIMEOUT } from './http-timeout.service';
import { fetchApplicationCapabilities } from './system.service';
import { toErrorMessage } from '../shared/utils/error-message';

const DEEP_LEARNING_URL = `${API_BASE_URL}/deep-learning`;
const ACTIVE_POLL_MS = 1000;
const IDLE_POLL_MS = 15_000;
const RETRY_POLL_MS = 5000;
/** The preflight runs uv and checks package files, so it may take a while. */
const PLAN_TIMEOUT_MS = 120_000;

async function request<T>(path: string, init: RequestInit = {}, timeout = HTTP_TIMEOUT): Promise<T> {
    const headers = new Headers(init.headers);
    if (init.body !== undefined) headers.set('Content-Type', 'application/json');
    const response = await fetchWithTimeout(`${DEEP_LEARNING_URL}${path}`, { ...init, headers }, timeout);
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(extractErrorMessage(response, body));
    return body as T;
}

/** True while an operation or a verification is running on the backend. */
export const isDeepLearningBusy = (status: DeepLearningStatus | null): boolean =>
    status?.operation?.status === 'running' || status?.verification?.running === true;

/**
 * Application-wide deep learning state. One polling loop follows the backend:
 * fast while an operation or verification runs (whichever page is open), slow
 * while something watches it, and not at all otherwise. Every value comes
 * from the backend; nothing is assumed optimistically.
 */
@Injectable({ providedIn: 'root' })
export class DeepLearningService {
    readonly status = signal<DeepLearningStatus | null>(null);
    readonly error = signal('');
    readonly busy = computed(() => isDeepLearningBusy(this.status()));
    /** Increments each time capabilities were refreshed after work ended. */
    readonly capabilitiesVersion = signal(0);

    private watchers = 0;
    private timer: ReturnType<typeof setTimeout> | null = null;
    private inFlight: Promise<void> | null = null;

    constructor() {
        inject(DestroyRef).onDestroy(() => this.clearTimer());
    }

    /** Keep the status fresh until the returned function is called. */
    watch(): () => void {
        this.watchers += 1;
        void this.refresh();
        let stopped = false;
        return () => {
            if (stopped) return;
            stopped = true;
            this.watchers -= 1;
            if (this.watchers === 0 && !this.busy()) this.clearTimer();
        };
    }

    refresh(): Promise<void> {
        this.inFlight ??= this.load().finally(() => {
            this.inFlight = null;
            this.schedule();
        });
        return this.inFlight;
    }

    plan(action: DeepLearningAction): Promise<DeepLearningPlan> {
        return request<DeepLearningPlan>(`/plan?action=${action}`, {}, PLAN_TIMEOUT_MS);
    }

    async start(action: DeepLearningAction): Promise<void> {
        try {
            await request('/operations', { method: 'POST', body: JSON.stringify({ action }) }, PLAN_TIMEOUT_MS);
        } finally {
            await this.refresh();
        }
    }

    async verify(): Promise<void> {
        try {
            this.status.set(await request<DeepLearningStatus>('/verify', { method: 'POST' }));
        } finally {
            await this.refresh();
        }
    }

    async cancel(): Promise<void> {
        try {
            this.status.set(await request<DeepLearningStatus>('/cancel', { method: 'POST' }));
        } finally {
            await this.refresh();
        }
    }

    log(lines = 400): Promise<DeepLearningLog> {
        return request<DeepLearningLog>(`/log?lines=${lines}`);
    }

    private async load(): Promise<void> {
        const wasBusy = this.busy();
        try {
            this.status.set(await request<DeepLearningStatus>('/status'));
            this.error.set('');
        } catch (error) {
            this.error.set(toErrorMessage(error, 'Deep learning status could not be loaded.'));
            return;
        }
        if (wasBusy && !this.busy()) {
            // Work ended: what the rest of the application may offer can change.
            await fetchApplicationCapabilities(true);
            this.capabilitiesVersion.update((value) => value + 1);
        }
    }

    private schedule(): void {
        this.clearTimer();
        if (!this.busy() && this.watchers === 0) return;
        const delay = this.error() ? RETRY_POLL_MS : this.busy() ? ACTIVE_POLL_MS : IDLE_POLL_MS;
        this.timer = setTimeout(() => void this.refresh(), delay);
    }

    private clearTimer(): void {
        if (this.timer !== null) clearTimeout(this.timer);
        this.timer = null;
    }
}
