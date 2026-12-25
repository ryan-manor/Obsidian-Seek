import { describe, it, expect, vi } from 'vitest';
import { HardwareKeyboardDetector, type KeyLike } from './hardware-keyboard';

const key = (k: string, mods: Partial<KeyLike> = {}): KeyLike => ({ key: k, metaKey: false, ctrlKey: false, ...mods });

function fakeTarget() {
    const listeners = new Map<string, Set<() => void>>();
    return {
        addEventListener: (ev: string, fn: () => void) => {
            if (!listeners.has(ev)) listeners.set(ev, new Set());
            listeners.get(ev)!.add(fn);
        },
        removeEventListener: (ev: string, fn: () => void) => { listeners.get(ev)?.delete(fn); },
        fire: (ev: string) => listeners.get(ev)?.forEach(fn => fn()),
        count: (ev: string) => listeners.get(ev)?.size ?? 0,
    };
}

const flush = () => new Promise(r => setTimeout(r, 0));

describe('HardwareKeyboardDetector', () => {
    it('desktop is always keyboard-first', () => {
        const d = new HardwareKeyboardDetector(false, fakeTarget() as never, null);
        expect(d.isHardware(key('Enter'))).toBe(true);
    });

    it('mobile with no evidence is a soft keyboard', () => {
        const d = new HardwareKeyboardDetector(true, fakeTarget() as never, null);
        expect(d.isHardware(key('Enter'))).toBe(false);
    });

    it('a ⌘ or Ctrl chord is always a hardware keyboard', () => {
        const d = new HardwareKeyboardDetector(true, fakeTarget() as never, null);
        expect(d.isHardware(key('Enter', { metaKey: true }))).toBe(true);
        expect(d.isHardware(key('Enter', { ctrlKey: true }))).toBe(true);
    });

    it('latches on hardware-only keys', () => {
        for (const k of ['ArrowDown', 'Tab', 'Escape', 'Shift', 'Meta']) {
            const d = new HardwareKeyboardDetector(true, fakeTarget() as never, null);
            d.observe(key('a'));
            d.observe(key('Enter'));
            expect(d.isHardware(key('Enter'))).toBe(false);
            d.observe(key(k));
            expect(d.isHardware(key('Enter'))).toBe(true);
        }
    });

    it('trusts the native bridge when it reports a physical keyboard', async () => {
        const native = vi.fn().mockResolvedValue({ hasPhysicalKeyboard: true });
        const d = new HardwareKeyboardDetector(true, fakeTarget() as never, native);
        d.start();
        await flush();
        expect(native).toHaveBeenCalledWith('Keyboard', 'hasPhysicalKeyboard');
        expect(d.isHardware(key('Enter'))).toBe(true);
    });

    it('re-asks the bridge on soft-keyboard show/hide and clears stale key evidence', async () => {
        const t = fakeTarget();
        const native = vi.fn().mockResolvedValue({ hasPhysicalKeyboard: true });
        const d = new HardwareKeyboardDetector(true, t as never, native);
        d.start();
        await flush();
        d.observe(key('ArrowDown'));
        expect(d.isHardware(key('Enter'))).toBe(true);
        // Keyboard detached → soft keyboard appears → bridge now says false.
        native.mockResolvedValue({ hasPhysicalKeyboard: false });
        t.fire('keyboardDidShow');
        await flush();
        expect(native).toHaveBeenCalledTimes(2);
        expect(d.isHardware(key('Enter'))).toBe(false);
    });

    it('falls back to key evidence when the bridge throws or answers garbage', async () => {
        for (const native of [vi.fn().mockRejectedValue(new Error('no plugin')), vi.fn().mockResolvedValue(undefined)]) {
            const d = new HardwareKeyboardDetector(true, fakeTarget() as never, native);
            d.start();
            await flush();
            expect(d.isHardware(key('Enter'))).toBe(false);
            d.observe(key('Tab'));
            expect(d.isHardware(key('Enter'))).toBe(true);
        }
    });

    it('start/stop are idempotent and detach listeners', () => {
        const t = fakeTarget();
        const d = new HardwareKeyboardDetector(true, t as never, null);
        d.start(); d.start();
        expect(t.count('keyboardDidShow')).toBe(1);
        expect(t.count('keyboardDidHide')).toBe(1);
        d.stop(); d.stop();
        expect(t.count('keyboardDidShow')).toBe(0);
        expect(t.count('keyboardDidHide')).toBe(0);
    });

    it('desktop registers no listeners', () => {
        const t = fakeTarget();
        new HardwareKeyboardDetector(false, t as never, null).start();
        expect(t.count('keyboardDidShow')).toBe(0);
    });
});
