// Our model on the CPU: llama.cpp compiled to WebAssembly (wllama) running the Fadi Haddad GGUF.
// No graphics card is used, so the computer's display stays smooth. Multi-threaded when the page is
// cross-origin isolated (coi-serviceworker.js), single-threaded otherwise.
import { Wllama } from '@wllama/wllama';
import wasmUrl from '@wllama/wllama/esm/wasm/wllama.wasm?url';
import { MODEL, MODELS } from './model-config.js';
import { chooseGpuLayers, probeGpu } from './gpu-probe.js';

async function streamTo(url, writable, onBytes) {
  for (let attempt = 0; ; attempt++) {
    try {
      const r = await fetch(url);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const reader = r.body.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) return;
        await writable.write(value);
        onBytes(value.length);
      }
    } catch (e) {
      if (attempt >= 3) throw e;
      await new Promise((res) => setTimeout(res, 1500 * (attempt + 1)));
    }
  }
}

/** Download the model as its gguf-split files, in order, straight into the browser's private disk storage
 *  (OPFS). The returned File objects are disk-backed, so a 2 GB model never has to sit in memory as Blobs
 *  (Chrome fails to read those back), and later visits load instantly from disk. */
export async function downloadModel(onProgress, model = MODEL) {
  const manifest = await (await fetch(model.cpu.baseUrl + 'parts.json', { cache: 'no-cache' })).json();
  const root = await navigator.storage.getDirectory();
  const dirName = 'fadi-' + model.id;
  const keep = new Set(Object.values(MODELS).map((m) => 'fadi-' + m.id)); // never delete another current model's cache
  for await (const [name] of root.entries()) if (name.startsWith('fadi-') && !keep.has(name)) await root.removeEntry(name, { recursive: true });
  const dir = await root.getDirectoryHandle(dirName, { create: true });
  try { await navigator.storage.persist?.(); } catch { /* optional */ }
  let loaded = 0;
  const tick = (n) => { loaded += n; onProgress(Math.min(1, loaded / manifest.bytes)); };
  const files = new Array(manifest.files.length);
  let next = 0;
  const worker = async () => {
    while (next < manifest.files.length) {
      const i = next++;
      const f = manifest.files[i];
      const handle = await dir.getFileHandle(f.file, { create: true });
      let file = await handle.getFile();
      if (file.size !== f.bytes) {               // not cached yet (or a partial earlier download)
        const w = await handle.createWritable();
        for (const p of f.parts) await streamTo(model.cpu.baseUrl + p.file, w, tick);
        await w.close();
        file = await handle.getFile();
        if (file.size !== f.bytes) throw new Error(`model file ${f.file} incomplete (${file.size} of ${f.bytes} bytes)`);
      } else {
        tick(f.bytes);
      }
      files[i] = file;
    }
  };
  await Promise.all([worker(), worker(), worker()]);
  return files;
}

const FAIL_KEY = 'fadi-gpu-failed';
const lsGet = (k) => { try { return localStorage.getItem(k); } catch { return null; } };
const lsSet = (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } };

export function threadCount(hwc = navigator.hardwareConcurrency || 4) {
  // llama.cpp is fastest with roughly the physical cores; hyper-threads / E-cores slow it down and make the PC sluggish.
  return Math.max(2, Math.min(8, Math.floor(hwc / 2)));
}

export class CpuLLM {
  constructor() { this.wllama = null; this.ctrl = null; this.stats = null; this.engine = 'cpu'; }

  async _load(files, gpuLayers, threads) {
    this.wllama = new Wllama({ default: wasmUrl }, { suppressNativeLog: true });
    await this.wllama.loadModel(files, {
      n_ctx: 4096,
      n_batch: 512,
      n_parallel: 1,          // one slot: every request reuses the cached system prompt
      n_gpu_layers: gpuLayers,
      n_threads: self.crossOriginIsolated ? threads : 1,
    });
  }

  async load(onProgress, model = MODEL) {
    this.model = model;
    const files = await downloadModel((f) => onProgress({ phase: 'download', progress: f }), model);
    onProgress({ phase: 'start', progress: 1 });
    const params = new URLSearchParams(location.search);
    const override = params.has('gpu_layers') ? parseInt(params.get('gpu_layers'), 10) : null;
    const threads = params.has('threads') ? Math.max(1, parseInt(params.get('threads'), 10) || 1) : threadCount();
    const forceCpu = params.get('engine') === 'cpu';
    const adapter = forceCpu ? null : await probeGpu();
    let gpuLayers = forceCpu ? 0 : chooseGpuLayers(adapter, model.nLayers, { overrideLayers: override, failedBefore: lsGet(FAIL_KEY) === '1' && override === null });
    try {
      await this._load(files, gpuLayers, threads);
    } catch (e) {
      if (gpuLayers === 0) throw e;
      console.warn('GPU offload failed, continuing on the CPU only', e);
      lsSet(FAIL_KEY, '1');
      try { await this.wllama.exit(); } catch { /* already gone */ }
      gpuLayers = 0;
      await this._load(files, 0, threads);
    }
    this.engine = gpuLayers ? `hybrid (${gpuLayers} GPU layers)` : 'cpu';
    window.__fadiEngine = { engine: this.engine, threads, adapter, crossOriginIsolated: self.crossOriginIsolated };
  }

  /** Process the fixed system prompt once in the background so the first question starts faster. */
  async warmUp(systemPrompt) {
    try {
      await this.wllama.createChatCompletion({ messages: [{ role: 'system', content: systemPrompt }, { role: 'user', content: 'hi' }],
        max_tokens: 1, cache_prompt: true });
    } catch (e) { console.warn('warm-up skipped', e); }
  }

  async *chat(messages, opts = {}) {
    this.ctrl = new AbortController();
    const queue = [];
    let done = false;
    let error = null;
    let wake = null;
    this.wllama.createChatCompletion({
      messages,
      max_tokens: opts.maxTokens ?? 700,
      temperature: opts.temperature ?? 0.3,
      top_p: 0.9,
      abortSignal: this.ctrl.signal,
      cache_prompt: true,
      return_progress: true,
      stream: true,
      onData: (chunk) => {
        if (chunk?.prompt_progress && opts.onProgress) {
          const p = chunk.prompt_progress;
          opts.onProgress(p.total ? (p.processed + (p.cache || 0)) / p.total : 0);
        }
        if (chunk?.timings) this.stats = chunk.timings;
        const d = chunk?.choices?.[0]?.delta?.content;
        if (d) { queue.push(d); wake?.(); }
      },
    }).then(() => { done = true; wake?.(); }, (e) => { error = e; done = true; wake?.(); });
    for (;;) {
      if (queue.length) { yield queue.shift(); continue; }
      if (done) break;
      await new Promise((res) => { wake = res; });
      wake = null;
    }
    if (error && error.name !== 'AbortError' && !/abort/i.test(String(error))) throw error;
  }

  interrupt() { this.ctrl?.abort(); }
}
