// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

export type DeepLearningStatusName = 'not_installed' | 'installing' | 'verifying' | 'installed' | 'failed' | 'incompatible';
export type DeepLearningAction = 'install' | 'uninstall' | 'repair';
export type DeepLearningControl = DeepLearningAction | 'verify' | 'cancel';
export type DeepLearningOperationStatus = 'running' | 'succeeded' | 'failed' | 'cancelled' | 'interrupted';

export interface DeepLearningError { code: string; summary: string; hint: string; }

export interface DeepLearningActionState { allowed: boolean; reason: string | null; }

export interface DeepLearningOperation {
    id: string;
    action: DeepLearningAction;
    status: DeepLearningOperationStatus;
    phase: string;
    progress: number | null;
    last_line: string | null;
    started_at: string;
    finished_at: string | null;
    error: DeepLearningError | null;
    warnings: string[];
    log_path: string;
}

export interface DeepLearningVerification {
    running: boolean;
    started_at: string | null;
    completed_at: string | null;
    current: boolean;
    ok: boolean | null;
    error: string | null;
    cuda_available: boolean | null;
    cuda_error: string | null;
}

export interface DeepLearningEnvironment {
    python_version: string;
    platform: string;
    torch_version: string | null;
    keras_version: string | null;
    scikit_learn_version: string | null;
    torch_cuda: string | null;
    driver_cuda: string | null;
    driver_version: string | null;
    cuda_available: boolean | null;
    devices: string[];
    gpu_names: string[];
}

export interface DeepLearningStatus {
    status: DeepLearningStatusName;
    available: boolean;
    reason: string | null;
    restart_required: boolean;
    warnings: string[];
    actions: Record<DeepLearningControl, DeepLearningActionState>;
    operation: DeepLearningOperation | null;
    verification: DeepLearningVerification | null;
    environment: DeepLearningEnvironment;
}

export interface DeepLearningCheck { name: string; status: 'ok' | 'warning' | 'blocked'; detail: string; }

export interface DeepLearningPlan {
    action: DeepLearningAction;
    allowed: boolean;
    checks: DeepLearningCheck[];
    packages: string[];
    download_bytes: number | null;
    download_estimated: boolean;
}

export interface DeepLearningLog { path: string | null; lines: string[]; }
