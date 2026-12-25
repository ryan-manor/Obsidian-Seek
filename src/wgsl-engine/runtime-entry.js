// Production entry for the Seek engine. esbuild.config.mjs bundles it to an IIFE string
// (__WGSL_ENGINE_SRC__), inlined at the top of the iframe's child script (src/iframe-runner.ts).
import { loadGraniteWeights, detachEmbedding, loadEG2Weights, loadJinaWeights } from './onnx-weights.js';
import { WgslEncoderJina } from './engine-webgpu-jina.js';
import { WgslEncoder } from './engine-webgpu.js';
import { WgslEncoderEG2 } from './engine-webgpu-eg2.js';
import { TokenTable, idbSource } from './token-table.js';
import { createPreviewScorer } from './preview-scorer.js';
import { modelFingerprint } from './model-fingerprint.js';

globalThis.__seekWgsl = { loadGraniteWeights, detachEmbedding, WgslEncoder, loadEG2Weights, WgslEncoderEG2, TokenTable, idbSource, modelFingerprint, loadJinaWeights, WgslEncoderJina, createPreviewScorer };
