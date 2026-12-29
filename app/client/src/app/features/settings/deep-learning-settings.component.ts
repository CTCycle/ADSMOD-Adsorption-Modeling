// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { Component, DestroyRef, computed, effect, inject, output, signal, untracked } from '@angular/core';
import type { DeepLearningAction, DeepLearningControl, DeepLearningPlan, DeepLearningStatus } from '../../models/deep-learning.model';
import { DeepLearningService } from '../../services/deep-learning.service';
import { ProgressBarComponent } from '../../shared/components/progress-bar/progress-bar.component';
import { toErrorMessage } from '../../shared/utils/error-message';

type Indicator = 'installed' | 'missing' | 'incompatible' | 'verifying' | 'installing' | 'failed';

const INDICATOR_LABELS: Record<Indicator, string> = {
    installed: 'Installed',
    missing: 'Not installed',
    incompatible: 'Incompatible',
    verifying: 'Verifying',
    installing: 'Installing',
    failed: 'Failed',
};
const RUNNING_LABELS: Record<DeepLearningAction, string> = { install: 'Installing', repair: 'Repairing', uninstall: 'Uninstalling' };
const ACTION_TITLES: Record<DeepLearningAction, string> = {
    install: 'Install deep learning packages',
    repair: 'Repair deep learning packages',
    uninstall: 'Uninstall deep learning packages',
};
const OUTCOME_LABELS: Record<string, string> = { failed: 'failed', cancelled: 'was cancelled', interrupted: 'was interrupted' };

/** Where the status indicator stands, from the backend status alone. */
export function deepLearningIndicator(status: DeepLearningStatus): Indicator {
    if (status.operation?.status === 'running') return 'installing';
    if (status.verification?.running) return 'verifying';
    if (status.status === 'not_installed') return 'missing';
    return status.status === 'installing' ? 'installing' : status.status;
}

@Component({
    selector: 'adsmod-deep-learning-settings',
    standalone: true,
    imports: [ProgressBarComponent],
    template: `
        @if (service.error(); as loadError) {
            <div class="settings-message error" role="alert">{{ loadError }} <button class="button secondary" type="button" (click)="service.refresh()">Retry</button></div>
        }
        @if (service.status(); as dl) {
            <div class="dl-status settings-message-row">
                <span class="settings-status-tag" [class.connected-tag]="indicator() === 'installed'" data-testid="dl-indicator">{{ indicatorLabel() }}</span>
                @if (dl.reason && indicator() !== 'installed') { <span class="settings-help">{{ dl.reason }}</span> }
            </div>

            @if (dl.operation; as op) {
                @if (op.status === 'running') {
                    <div class="dl-progress" role="status" aria-live="polite">
                        @if (op.progress !== null) {
                            <adsmod-progress-bar [value]="op.progress" [label]="phaseLabel(op.phase)" />
                        } @else {
                            <span class="settings-label">{{ phaseLabel(op.phase) }}…</span>
                        }
                        @if (op.last_line) { <code class="dl-last-line">{{ op.last_line }}</code> }
                    </div>
                } @else if (op.error; as failure) {
                    <div class="settings-message" [class.error]="op.status !== 'cancelled'" [class.restart]="op.status === 'cancelled'" role="alert">
                        <span><strong>Last {{ op.action }} {{ outcomeLabel(op.status) }}: {{ failure.summary }}</strong> {{ failure.hint }}</span>
                    </div>
                }
            }
            @if (dl.verification?.running) {
                <div class="settings-state-card" role="status">Verifying: running PyTorch, Keras and scikit-learn in a separate process, then CUDA on its own…</div>
            }
            @if (dl.restart_required) {
                <div class="settings-message restart" role="status">{{ dl.actions.repair.reason ?? dl.actions.uninstall.reason }}</div>
            }
            @for (warning of allWarnings(); track warning) { <div class="settings-message restart" role="status">{{ warning }}</div> }
            @if (dl.status === 'not_installed' && !dl.operation) {
                <div class="settings-callout"><strong>Lightweight mode</strong><span>Everything except deep-learning training works without these packages.</span></div>
            }

            <table class="dl-environment" aria-label="Deep learning environment">
                <tbody>
                    <tr><th scope="row">Python</th><td>{{ dl.environment.python_version }} · {{ dl.environment.platform }}</td></tr>
                    <tr><th scope="row">PyTorch</th><td>{{ dl.environment.torch_version ?? '—' }}</td></tr>
                    <tr><th scope="row">Keras</th><td>{{ dl.environment.keras_version ?? '—' }}</td></tr>
                    <tr><th scope="row">scikit-learn</th><td>{{ dl.environment.scikit_learn_version ?? '—' }}</td></tr>
                    <tr><th scope="row">PyTorch CUDA</th><td>{{ dl.environment.torch_cuda ?? '—' }} · {{ gpuUse(dl) }}</td></tr>
                    <tr><th scope="row">Driver CUDA</th><td>{{ dl.environment.driver_cuda ?? '—' }}@if (dl.environment.driver_version) { · driver {{ dl.environment.driver_version }} }</td></tr>
                    <tr><th scope="row">GPU</th><td>{{ dl.environment.gpu_names.length ? dl.environment.gpu_names.join(', ') : 'No NVIDIA GPU detected' }}</td></tr>
                </tbody>
            </table>

            @if (dl.operation) {
                <details class="dl-log" (toggle)="onLogToggle($event)">
                    <summary>Operation log</summary>
                    <span class="settings-help">{{ logPath() ?? dl.operation.log_path }}</span>
                    <pre aria-label="Operation log">{{ logLines().join('\\n') || 'No output yet.' }}</pre>
                </details>
            }

            @if (message()) { <div class="settings-message error" role="alert">{{ message() }}</div> }
            @if (plan(); as current) {
                <div class="settings-callout" role="group" aria-label="Confirm deep learning operation">
                    <strong>{{ actionTitle(current.action) }}</strong>
                    <ul class="dl-checks">
                        @for (check of current.checks; track check.name) {
                            <li [class.blocked]="check.status === 'blocked'" [class.warning]="check.status === 'warning'"><strong>{{ check.name }}:</strong> {{ check.detail }}</li>
                        }
                    </ul>
                    @if (current.packages.length) { <span>{{ current.packages.length }} packages: {{ current.packages.join(', ') }}.</span> }
                    @if (current.download_bytes !== null) { <span>Download: {{ downloadLabel(current) }}.</span> }
                    <span>ADSMOD keeps running while the packages change. NVIDIA drivers are never modified.</span>
                </div>
            }
            <div class="settings-section-actions">
                <span class="settings-actions-note">Managed here only; the launcher never installs these packages.</span>
                <div class="settings-action-buttons">
                    @if (plan(); as current) {
                        <button class="button secondary" type="button" [disabled]="pending()" (click)="closePlan()">Back</button>
                        <button class="button primary" type="button" [disabled]="pending() || !current.allowed || !allowed(current.action)" (click)="confirm(current.action)">{{ pending() ? 'Starting…' : 'Confirm ' + current.action }}</button>
                    } @else {
                        @if (service.busy()) {
                            <button class="button secondary" type="button" [disabled]="pending() || !allowed('cancel')" [title]="reason('cancel')" (click)="cancel()">Cancel</button>
                        }
                        <button class="button secondary" type="button" [disabled]="pending() || !allowed('verify')" [title]="reason('verify')" (click)="verify()">Verify</button>
                        <button class="button secondary" type="button" [disabled]="pending() || !allowed('uninstall')" [title]="reason('uninstall')" (click)="review('uninstall')">Uninstall</button>
                        <button class="button secondary" type="button" [disabled]="pending() || !allowed('repair')" [title]="reason('repair')" (click)="review('repair')">Repair</button>
                        <button class="button primary" type="button" [disabled]="pending() || !allowed('install')" [title]="reason('install')" (click)="review('install')">{{ pending() ? 'Checking…' : 'Install' }}</button>
                    }
                </div>
            </div>
        } @else if (!service.error()) {
            <div class="settings-state-card" role="status">Checking deep learning status…</div>
        }
    `,
    styleUrls: ['./settings-shared.css'],
    styles: [`
        .dl-status { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
        .dl-progress { display: grid; gap: 6px; margin-bottom: 12px; }
        .dl-last-line, .dl-log pre { color: var(--slate-600); font-size: 0.75rem; overflow-wrap: anywhere; }
        .dl-environment { width: 100%; border-collapse: collapse; font-size: 0.8rem; }
        .dl-environment th { width: 34%; padding: 5px 12px 5px 0; color: var(--slate-800); font-weight: 700; text-align: left; }
        .dl-environment td { padding: 5px 0; color: var(--slate-600); overflow-wrap: anywhere; }
        .dl-environment tr + tr { border-top: 1px solid var(--slate-100); }
        .dl-log { margin-top: 14px; font-size: 0.8rem; }
        .dl-log summary { color: var(--slate-800); font-weight: 700; cursor: pointer; }
        .dl-log pre { max-height: 260px; margin: 6px 0 0; padding: 8px 10px; overflow: auto; border: 1px solid var(--slate-200); border-radius: var(--radius-md); background: var(--slate-50); white-space: pre-wrap; }
        .dl-checks { margin: 2px 0; padding-left: 18px; }
        .dl-checks li.blocked { color: var(--danger-text); }
        .dl-checks li.warning { color: var(--warning-text); }
    `],
})
export class DeepLearningSettingsComponent {
    protected readonly service = inject(DeepLearningService);
    /** Emitted when work ended and what the application offers may have changed. */
    readonly capabilitiesChanged = output<void>();

    protected readonly plan = signal<DeepLearningPlan | null>(null);
    protected readonly pending = signal(false);
    protected readonly message = signal('');
    protected readonly logOpen = signal(false);
    protected readonly logLines = signal<string[]>([]);
    protected readonly logPath = signal<string | null>(null);
    protected readonly indicator = computed(() => {
        const status = this.service.status();
        return status ? deepLearningIndicator(status) : 'missing';
    });
    protected readonly indicatorLabel = computed(() => {
        const operation = this.service.status()?.operation;
        return operation?.status === 'running' ? RUNNING_LABELS[operation.action] : INDICATOR_LABELS[this.indicator()];
    });
    protected readonly allWarnings = computed(() => {
        const status = this.service.status();
        return [...(status?.warnings ?? []), ...(status?.operation && status.operation.status !== 'running' ? status.operation.warnings : [])];
    });

    constructor() {
        inject(DestroyRef).onDestroy(this.service.watch());
        const seen = this.service.capabilitiesVersion();
        effect(() => {
            if (this.service.capabilitiesVersion() !== seen) untracked(() => this.capabilitiesChanged.emit());
        });
        effect(() => {
            // Follow the log while it is open and the backend reports progress.
            this.service.status();
            if (this.logOpen()) untracked(() => void this.loadLog());
        });
    }

    protected allowed(control: DeepLearningControl): boolean {
        return this.service.status()?.actions[control].allowed === true;
    }

    protected reason(control: DeepLearningControl): string {
        return this.service.status()?.actions[control].reason ?? '';
    }

    protected actionTitle(action: DeepLearningAction): string {
        return ACTION_TITLES[action];
    }

    protected outcomeLabel(status: string): string {
        return OUTCOME_LABELS[status] ?? status;
    }

    protected phaseLabel(phase: string): string {
        return phase ? phase.charAt(0).toUpperCase() + phase.slice(1) : 'Starting';
    }

    protected gpuUse(status: DeepLearningStatus): string {
        const cuda = status.environment.cuda_available;
        if (cuda === null) return 'not verified';
        return cuda ? `GPU usable (${status.environment.devices.join(', ')})` : 'CPU only';
    }

    protected downloadLabel(plan: DeepLearningPlan): string {
        const bytes = plan.download_bytes ?? 0;
        if (bytes === 0) return 'none, the packages are cached';
        const size = bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1024 ** 2))} MB`;
        return plan.download_estimated ? `up to about ${size} (estimate)` : `up to ${size}`;
    }

    protected onLogToggle(event: Event): void {
        this.logOpen.set((event.target as HTMLDetailsElement).open);
    }

    private async loadLog(): Promise<void> {
        try {
            const log = await this.service.log();
            this.logLines.set(log.lines);
            this.logPath.set(log.path);
        } catch {
            // The status banner already reports a backend that cannot be reached.
        }
    }

    protected async review(action: DeepLearningAction): Promise<void> {
        await this.run(async () => this.plan.set(await this.service.plan(action)), 'The preflight checks could not be run.');
    }

    protected closePlan(): void {
        this.plan.set(null);
        this.message.set('');
    }

    protected async confirm(action: DeepLearningAction): Promise<void> {
        await this.run(async () => {
            await this.service.start(action);
            this.plan.set(null);
        }, 'The operation could not be started.');
    }

    protected async verify(): Promise<void> {
        await this.run(() => this.service.verify(), 'Verification could not be started.');
    }

    protected async cancel(): Promise<void> {
        await this.run(() => this.service.cancel(), 'The operation could not be cancelled.');
    }

    private async run(work: () => Promise<void>, fallback: string): Promise<void> {
        this.pending.set(true);
        this.message.set('');
        try {
            await work();
        } catch (error) {
            this.message.set(toErrorMessage(error, fallback));
        } finally {
            this.pending.set(false);
        }
    }
}
