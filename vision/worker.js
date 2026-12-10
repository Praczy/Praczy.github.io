/*
 * Looks at a meal photo on the phone itself. The photo never leaves the browser: only the model is downloaded (once).
 * Model: SigLIP 2 (Google, Apache 2.0) as ONNX; runtime: onnxruntime-web (Microsoft, MIT), copied here by scripts/build-web.mjs.
 *
 * In:  { photo: Blob } once, then { view: number } for each part of the photo (0 = the whole photo)
 * Out: { type: 'download', done, total } | { type: 'ready', views, cached } | { type: 'view', view, vector } | { type: 'error', code }
 */
/* global importScripts, ort */
const MODEL_URL =
  'https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/dedd1e35000301332db9d8d769b3c0f9d5af72ad/onnx/vision_model_q4.onnx';
const MODEL_BYTES = 63267466;
const MODEL_SHA256 = '03e61be280fb24114facd87a1e1e6b2b654aad49845686da2f930c72740914aa';
const CACHE = 'steady-vision-1';
const SIZE = 224;
/** A part of the photo is a square of this share of the short side. */
const PART = 0.6;
/** Where the parts sit (0 = left/top, 1 = right/bottom), most useful first. */
const PARTS = [[0.5, 0.5], [0, 0], [1, 1], [1, 0], [0, 1], [0.5, 0], [0.5, 1], [0, 0.5], [1, 0.5]];
const fail = (code) => Object.assign(new Error(code), { code });

/** Other workers can load the model without a download of their own. */
let cached = false;

async function readModel() {
  const cache = await caches.open(CACHE).catch(() => null);
  const hit = await cache?.match(MODEL_URL);
  if (hit) {
    const saved = await hit.arrayBuffer();
    if (saved.byteLength === MODEL_BYTES) {
      cached = true;
      return saved;
    }
    await cache.delete(MODEL_URL);
  }
  const bytes = new Uint8Array(MODEL_BYTES);
  let done = 0;
  try {
    const res = await fetch(MODEL_URL);
    if (!res.ok || !res.body) throw fail('download');
    const reader = res.body.getReader();
    let shown = 0;
    for (;;) {
      const part = await reader.read();
      if (part.done) break;
      if (done + part.value.length > MODEL_BYTES) throw fail('download');
      bytes.set(part.value, done);
      done += part.value.length;
      if (done - shown > 500000) {
        shown = done;
        postMessage({ type: 'download', done, total: MODEL_BYTES });
      }
    }
  } catch {
    throw fail('download');
  }
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  if (Array.from(hash, (b) => b.toString(16).padStart(2, '0')).join('') !== MODEL_SHA256) throw fail('download');
  // Full storage only means that the next scan downloads again.
  if (cache) cached = await cache.put(MODEL_URL, new Response(bytes)).then(() => true, () => false);
  return bytes.buffer;
}

async function loadModel() {
  try {
    importScripts('/vision/ort.wasm.min.js');
  } catch {
    throw fail('download');
  }
  ort.env.wasm.wasmPaths = '/vision/';
  // Threads need special server headers, which GitHub Pages does not send. The app starts several workers instead.
  ort.env.wasm.numThreads = 1;
  return ort.InferenceSession.create(await readModel(), { executionProviders: ['wasm'] });
}

let image = null;
let model = null;

async function look(view) {
  const { width, height } = image;
  const side = Math.min(width, height) * PART;
  const [px, py] = PARTS[view - 1] ?? [0, 0];
  const [x, y, w, h] = view === 0 ? [0, 0, width, height] : [(width - side) * px, (height - side) * py, side, side];
  const canvas = new OffscreenCanvas(SIZE, SIZE);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(image, x, y, w, h, 0, 0, SIZE, SIZE);
  const { data } = ctx.getImageData(0, 0, SIZE, SIZE);
  const n = SIZE * SIZE;
  const input = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) input[c * n + i] = data[i * 4 + c] / 127.5 - 1;
  const out = await model.run({ pixel_values: new ort.Tensor('float32', input, [1, 3, SIZE, SIZE]) });
  return Float32Array.from(out.pooler_output.data);
}

self.onmessage = async ({ data }) => {
  try {
    if (data.photo) {
      image = await createImageBitmap(data.photo).catch(() => {
        throw fail('photo');
      });
      model = await loadModel();
      postMessage({ type: 'ready', views: PARTS.length + 1, cached });
    } else {
      postMessage({ type: 'view', view: data.view, vector: await look(data.view) });
    }
  } catch (e) {
    postMessage({ type: 'error', code: (e && e.code) || 'failed' });
  }
};
