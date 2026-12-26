import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

// main.ts has no onload harness (see main-ribbon.test.ts), so this pins the order at the source level.
const src = readFileSync(fileURLToPath(new URL('./main.ts', import.meta.url)), 'utf8');

describe('startup', () => {
    it('waits for the vault listing before anything diffs the index against it', () => {
        const block = src.slice(src.indexOf('let identityHandled = false;') - 700);
        const wait = block.indexOf('workspace.onLayoutReady(resolve)');
        expect(wait).toBeGreaterThan(-1);
        for (const user of ['this.enforceIndexIdentity(', 'this.reconcileOnLoad()']) {
            expect(block.indexOf(user), user).toBeGreaterThan(wait);
        }
        expect(src.match(/await this\.reconcileOnLoad\(\)/g)).toHaveLength(1);
    });
});
