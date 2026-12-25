import esbuild from 'esbuild';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';

const prod = process.argv[2] === 'production';

// A typo here would ship the default model, or only fail when the plugin loads.
if (!['', 'jina', 'granite', 'eg2'].includes(process.env.SEEK_MODEL ?? '')) throw new Error(`unknown SEEK_MODEL '${process.env.SEEK_MODEL}'`);
const modelBuild = process.env.SEEK_MODEL_BUILD;
if (modelBuild && ((process.env.SEEK_MODEL || 'jina') !== 'jina' || !existsSync(`src/wgsl-selftest-jina-${modelBuild}.ts`))) {
    throw new Error(`SEEK_MODEL_BUILD=${modelBuild}: needs the Jina model and src/wgsl-selftest-jina-${modelBuild}.ts`);
}

// manifest.json is the version source of truth (the release flow rewrites it), so read it here and don't
// keep a constant that goes stale. Stamped into the diagnostic report (embedder.ts PLUGIN_VERSION).
const pluginVersion = JSON.parse(readFileSync('manifest.json', 'utf8')).version;

// Hash of the BM25 analyzer sources and the MiniSearch version: anything that can change the tokens in the
// persisted index. A new hash invalidates stored BM25 snapshots and forces a refit (bm25.ts
// ANALYZER_VERSION). It hashes raw text, so even a comment edit in these files refits every device.
const analyzerVersion = createHash('sha256')
    .update(readFileSync('src/bm25.ts'))
    .update(readFileSync('src/tokenize.ts'))
    .update(readFileSync('src/prop-normalize.ts'))
    .update(JSON.parse(readFileSync('node_modules/minisearch/package.json', 'utf8')).version)
    .digest('hex')
    .slice(0, 16);

// Bundle the off-thread binary scorer to an IIFE string, injected via `define`. Obsidian plugins ship a
// single main.js, so the worker source rides inline and is started from a Blob URL.
const workerBuild = await esbuild.build({
    entryPoints: ['src/binary-worker.ts'],
    bundle: true,
    format: 'iife',
    target: 'es2022',
    platform: 'browser',
    write: false,
    minify: prod,
    sourcemap: false,
    logLevel: 'silent',
});
const binaryWorkerSrc = workerBuild.outputFiles[0].text;

// The Seek engine (compute option 'wgsl'): the hand-written WebGPU encoder, bundled to an IIFE that sets
// globalThis.__seekWgsl and inlined into the iframe's child script (iframe-runner.ts buildChildScript).
// Keep it under src/, so the promotion to the public repo includes it.
const wgslEngineBuild = await esbuild.build({
    entryPoints: ['src/wgsl-engine/runtime-entry.js'],
    bundle: true,
    format: 'iife',
    target: 'es2022',
    platform: 'browser',
    write: false,
    minify: prod,
    sourcemap: false,
    logLevel: 'silent',
});
const wgslEngineSrc = wgslEngineBuild.outputFiles[0].text;
// The child script is inlined into a srcdoc <script>; a literal closing tag
// inside it would end the script element early.
if (wgslEngineSrc.includes('</script')) throw new Error('WGSL engine bundle contains </script');

const context = await esbuild.context({
    entryPoints: ['src/main.ts'],
    bundle: true,
    external: ['obsidian', 'electron', 'node:*'],
    format: 'cjs',
    target: 'es2022',
    platform: 'browser',
    outfile: 'main.js',
    minify: prod,
    sourcemap: prod ? false : 'inline',
    logLevel: 'info',
    define: {
        'process.env.NODE_ENV': JSON.stringify(prod ? 'production' : 'development'),
        '__BUILD_TS__': JSON.stringify(new Date().toISOString()),
        '__PLUGIN_VERSION__': JSON.stringify(pluginVersion),
        '__SEEK_ANALYZER_VERSION__': JSON.stringify(analyzerVersion),
        '__BINARY_WORKER_SRC__': JSON.stringify(binaryWorkerSrc),
        '__WGSL_ENGINE_SRC__': JSON.stringify(wgslEngineSrc),
        // Default = Jina bc12full. SEEK_MODEL=eg2 / granite builds that spec (src/model-registry.ts).
        ...(process.env.SEEK_MODEL ? { '__SEEK_MODEL__': JSON.stringify(process.env.SEEK_MODEL) } : {}),
        // SEEK_MODEL_BUILD=bc12 picks a weight build of the Jina model (JINA_BUILDS).
        ...(process.env.SEEK_MODEL_BUILD ? { '__SEEK_MODEL_BUILD__': JSON.stringify(process.env.SEEK_MODEL_BUILD) } : {}),
        ...(process.env.SEEK_MODEL_DIR ? { '__SEEK_MODEL_DIR__': JSON.stringify(process.env.SEEK_MODEL_DIR) } : {}),
    },
});

if (prod) {
    await context.rebuild();
    await context.dispose();
    console.log('Seek: production build complete');
} else {
    await context.watch();
    console.log('Seek: dev build in watch mode');
}
