import { describe, it, expect } from 'vitest';
import { WGSL_SELFTEST } from './wgsl-selftest';
import { ML97_GBQ4 } from './model-registry';
import { buildChildScript } from './iframe-runner';

describe('Granite engine load-time self-test', () => {
    it('reference is for the pinned Granite commit (regenerate it on a model bump)', () => {
        expect(WGSL_SELFTEST.modelId).toBe(ML97_GBQ4.repo);
        expect(WGSL_SELFTEST.revision).toBe(ML97_GBQ4.revision);
        expect(WGSL_SELFTEST.vec.length).toBe(ML97_GBQ4.dim);
        const norm = Math.hypot(...WGSL_SELFTEST.vec);
        expect(norm).toBeCloseTo(1, 4);
    });

    it('is injected into the iframe, alongside the CPU-only fallback', () => {
        const s = buildChildScript('https://cdn.example/x.js', ML97_GBQ4.dim, ML97_GBQ4);
        expect(s).toContain('const WGSL_SELFTEST = {');
        expect(s).toContain("requestedDevice === 'wgsl-wasm' ? 'wasm' : 'auto'");
    });
});
