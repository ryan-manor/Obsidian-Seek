// Is the user typing on a hardware keyboard right now? Desktop: always. Mobile: usually not, but an
// iPad with a keyboard needs desktop Enter behavior.
//
// WebKit has no web API for this (WebKit bugs 227618, 198671), and visualViewport-height heuristics
// misread the iPad's shortcut bar. So, in order of authority:
//
//   1. The event itself. The soft keyboard cannot send ⌘ or Ctrl.
//   2. Obsidian's native Capacitor bridge, Keyboard.hasPhysicalKeyboard. Undocumented. It reports a
//     snapshot, so re-ask whenever the soft keyboard shows or hides: attaching a hardware keyboard
//     hides it, detaching one with a field focused shows it.
//   3. Hardware-only keys seen this session, for a stale or missing bridge answer.

export interface KeyLike {
    key: string;
    metaKey: boolean;
    ctrlKey: boolean;
}

// Shape of `window.Capacitor.nativePromise` in Obsidian's mobile app.
type NativePromise = (plugin: string, method: string, opts?: unknown) => Promise<unknown>;

// Keys the iPad / iPhone soft keyboard never produces. It sends no keydown for a bare modifier.
const HARDWARE_ONLY_KEYS = new Set([
    'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight',
    'Tab', 'Escape',
    'Shift', 'Control', 'Alt', 'Meta',
]);

const SHOW_HIDE_EVENTS = ['keyboardDidShow', 'keyboardDidHide'] as const;

export class HardwareKeyboardDetector {
    // Last answer from the native bridge; null = never answered / unavailable.
    private bridge: boolean | null = null;
    private sawHardwareKey = false;
    private started = false;
    private readonly onShowHide = (): void => { void this.refresh(); };

    constructor(
        private readonly mobile: boolean,
        private readonly target: Pick<Window, 'addEventListener' | 'removeEventListener'> = window,
        private readonly native: NativePromise | null = defaultNativePromise(),
    ) {}

    // Mobile only; desktop needs nothing. Idempotent.
    start(): void {
        if (!this.mobile || this.started) return;
        this.started = true;
        for (const ev of SHOW_HIDE_EVENTS) this.target.addEventListener(ev, this.onShowHide);
        void this.refresh();
    }

    stop(): void {
        if (!this.started) return;
        this.started = false;
        for (const ev of SHOW_HIDE_EVENTS) this.target.removeEventListener(ev, this.onShowHide);
    }

    // Feed every keydown through here before asking isHardware().
    observe(e: KeyLike): void {
        if (HARDWARE_ONLY_KEYS.has(e.key) || e.metaKey || e.ctrlKey) this.sawHardwareKey = true;
    }

    // Should this key event get keyboard-first (desktop) behavior?
    isHardware(e?: KeyLike): boolean {
        if (!this.mobile) return true;
        if (e && (e.metaKey || e.ctrlKey)) return true;
        return this.bridge === true || this.sawHardwareKey;
    }

    // A `false` answer also clears the key latch: a keyboard may just have been detached, which
    // makes the earlier key evidence stale.
    async refresh(): Promise<void> {
        if (!this.native) return;
        try {
            const res = await this.native('Keyboard', 'hasPhysicalKeyboard');
            const v = (res as { hasPhysicalKeyboard?: unknown } | null)?.hasPhysicalKeyboard;
            if (typeof v !== 'boolean') return;
            this.bridge = v;
            if (!v) this.sawHardwareKey = false;
        } catch {
            // Bridge missing or the method was removed: fall back to key evidence.
        }
    }
}

function defaultNativePromise(): NativePromise | null {
    try {
        const cap = (window as unknown as { Capacitor?: { nativePromise?: NativePromise } }).Capacitor;
        return typeof cap?.nativePromise === 'function' ? cap.nativePromise.bind(cap) : null;
    } catch {
        return null;
    }
}
