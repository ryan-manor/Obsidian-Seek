// Text-only search: the last rung of the engine ladder (iframe-runner.ts seekLadder), used
// when neither WebGPU nor ONNX Runtime WASM can load the model, or its download failed.
//   - Search: keyword ranking over the index as it stands; the query is not embedded
//     (search.ts setTextOnly).
//   - New and edited notes stay pending and keep their previous chunks until a load succeeds.
//     Deletes, renames and sidecar hydrates still apply. Never store anything in place of a
//     vector.
//   - It ends on Retry, a change of the compute setting, the next app start (not persisted) or,
//     after a failed download, an automatic retry (main.ts retryAfterNetwork).
// This file is the pure half (policy and copy).

import type { ModelSpec } from './model-registry';

// Only models with the full ladder take this rung. For granite and EG2 a failed load is
// reported in the modal and the query does not run.
export function textOnlyFallback(spec: Pick<ModelSpec, 'engine'>): boolean {
    return spec.engine === 'jina';
}

export interface TextOnlyState {
    // The load error, as thrown: both rungs' causes when both were tried.
    error: string;
    // Epoch ms of the failed load.
    since: number;
    // The download failed, not the device: retried by itself (main.ts retryAfterNetwork).
    network: boolean;
}

// From downloadModelFiles in iframe-runner.ts, or the runtime's CDN import (Chrome, WebKit).
export function isNetworkFailure(error: string, online: boolean): boolean {
    return !online || /model download failed \(|dynamically imported module|Importing a module script failed/.test(error);
}

// Automatic retries per session. Each can restart a 130 MB file, so they are capped and
// spaced: at once the first time (a phone unlocked mid-download), then 1, 2, 4, 8 minutes.
export const NETWORK_RETRY_MAX = 5;
export function networkRetryDelayMs(tries: number): number {
    return tries === 0 ? 0 : 60_000 * 2 ** (tries - 1);
}

export const TEXT_ONLY_BANNER_MSG = 'Keyword search only: the search model could not load on this device.';
export const NETWORK_BANNER_MSG = 'Keyword search only: the search model has not finished downloading.';
export const NETWORK_NOTICE = 'Seek: the search model could not download, so search is keyword-only for now. Seek tries again when you are back online or reopen the app.';
export const TEXT_ONLY_RETRY_LABEL = 'Retry';
export const TEXT_ONLY_RETRYING_MSG = 'Loading the search model…';
export const TEXT_ONLY_NOTICE = 'Seek: the search model could not load, so search is keyword-only for now. Retry from the search window or Settings.';
export const TEXT_ONLY_INDEX_BLOCKED = 'Seek: indexing needs the search model, which is not loaded. Retry the model in Settings first.';
export const TEXT_ONLY_SETTING_NAME = 'Keyword search only';

// One line per rung for Settings, from the child's combined error
// ('model load failed on both paths — webgpu: A || wasm: B'), or the whole message
// when only one rung ran (Force CPU, the post-crash demotion).
export function textOnlyReasons(error: string): string[] {
    const m = /webgpu: ([\s\S]*?) \|\| wasm: ([\s\S]*)$/.exec(error);
    const tidy = (s: string): string => s.replace(/^(Error: )+/, '').replace(/\s+/g, ' ').trim().slice(0, 240);
    if (m) return [`GPU: ${tidy(m[1])}`, `CPU: ${tidy(m[2])}`];
    return [tidy(error)];
}

export function textOnlySettingDesc(state: TextOnlyState): string {
    const why = state.network ? 'The search model could not download' : 'The search model could not load on this device';
    return why + ', so search matches keywords only. '
        + 'New and edited notes are indexed once the model loads; nothing else is lost. '
        + textOnlyReasons(state.error).join(' · ');
}

// For the Compute row in Settings: the loaded backend, not the requested one.
export function computeNowLine(backend: 'webgpu' | 'wasm' | null, textOnly: boolean): string {
    if (textOnly) return 'Right now: the model could not load, search is keyword-only.';
    if (backend === 'webgpu') return 'Right now: running on the GPU.';
    if (backend === 'wasm') return 'Right now: running on the CPU.';
    return 'Right now: the model is not loaded.';
}
