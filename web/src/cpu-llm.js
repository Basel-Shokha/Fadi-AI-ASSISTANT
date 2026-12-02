// Our model on the CPU: llama.cpp compiled to WebAssembly (wllama) running the Fadi Haddad GGUF.
// No graphics card is used, so the computer's display stays smooth. Multi-threaded when the page is
// cross-origin isolated (coi-serviceworker.js), single-threaded otherwise.
import { Wllama } from '@wllama/wllama';
import wasmUrl from '@wllama/wllama/esm/wasm/wllama.wasm?url';
import { MODEL } from './model-config.js';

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
export async function downloadModel(onProgress) {
  const manifest = await (await fetch(MODEL.cpu.baseUrl + 'parts.json', { cache: 'no-cache' })).json();
  const root = await navigator.storage.getDirectory();
  const dirName = 'fadi-' + MODEL.id;
  for await (const [name] of root.entries()) if (name.startsWith('fadi-') && name !== dirName) await root.removeEntry(name, { recursive: true });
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
        for (const p of f.parts) await streamTo(MODEL.cpu.baseUrl + p.file, w, tick);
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

export class CpuLLM {
  constructor() { this.wllama = null; this.ctrl = null; }

  async load(onProgress) {
    const files = await downloadModel((f) => onProgress({ phase: 'download', progress: f }));
    onProgress({ phase: 'start', progress: 1 });
    this.wllama = new Wllama({ default: wasmUrl }, { suppressNativeLog: true });
    const threads = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1));
    await this.wllama.loadModel(files, {
      n_ctx: 4096,
      n_batch: 512,
      n_gpu_layers: 0, // CPU only: keeps the graphics card (and the display) free
      n_threads: self.crossOriginIsolated ? threads : 1,
    });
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
      stream: true,
      onData: (chunk) => {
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
