// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { inject } from '@angular/core';
import { CanActivateFn, Router } from '@angular/router';
import { DeepLearningService } from '../../services/deep-learning.service';
import { machineLearningAvailable } from '../../services/system.service';

const VERIFICATION_WAIT_MS = 20_000;
const VERIFICATION_POLL_MS = 1000;

const delay = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

/** Available now, or once a running verification succeeds within a short wait. */
export async function waitForMachineLearning(service: DeepLearningService, sleep: (ms: number) => Promise<void> = delay): Promise<boolean> {
    if (await machineLearningAvailable()) return true;
    const deadline = Date.now() + VERIFICATION_WAIT_MS;
    await service.refresh();
    while (service.status()?.status === 'verifying' && Date.now() < deadline) {
        await sleep(VERIFICATION_POLL_MS);
        await service.refresh();
    }
    return service.status()?.available === true;
}

/** Settings shows why deep learning is unavailable, live, and how to change that. */
const unavailable = (router: Router) => router.createUrlTree(['/settings'], { queryParams: { section: 'deep-learning' } });

export const machineLearningGuard: CanActivateFn = async () => {
    const router = inject(Router);
    return await waitForMachineLearning(inject(DeepLearningService)) ? true : unavailable(router);
};

export const machineLearningEntryGuard: CanActivateFn = async () => {
    const router = inject(Router);
    return await waitForMachineLearning(inject(DeepLearningService))
        ? router.createUrlTree(['/modeling', 'deep-learning', 'processing'])
        : unavailable(router);
};
