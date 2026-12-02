// Dual inference: (1) WebLLM in the browser (WebGPU), (2) local OpenAI-compatible server
// (llama.cpp `llama-server` on :8080, Ollama on :11434, LM Studio, ...).
import { CreateWebWorkerMLCEngine, prebuiltAppConfig } from '@mlc-ai/web-llm';
import { parseSSE } from './llm-sse.js';
import { MODEL } from './model-config.js';

export { parseSSE };

export function webgpuAvailable() {
  return typeof navigator !== 'undefined' && 'gpu' in navigator;
}

/** WebLLM config containing only our model. IndexedDB cache backend: it downloads through fetch(), which
 *  llm-worker.js routes to the GitHub-hosted (partly split) weight files. */
export function buildAppConfig() {
  const base = prebuiltAppConfig.model_list.find((m) => m.model_id === MODEL.baseModelId);
  if (!base) throw new Error(`WebLLM has no prebuilt library for ${MODEL.baseModelId}`);
  return {
    model_list: [{
      model: MODEL.virtualUrl,
      model_id: MODEL.id,
      model_lib: base.model_lib,
      overrides: { context_window_size: 4096 },
      vram_required_MB: base.vram_required_MB,
      low_resource_required: base.low_resource_required,
    }],
    cacheBackend: 'indexeddb',
  };
}

export class BrowserLLM {
  constructor() { this.engine = null; this.modelId = null; }

  async load(onProgress) {
    if (!webgpuAvailable()) throw new Error('NO_WEBGPU');
    if (this.engine) return;
    this.engine = await CreateWebWorkerMLCEngine(
      new Worker(new URL('./llm-worker.js', import.meta.url), { type: 'module' }),
      MODEL.id, { appConfig: buildAppConfig(), initProgressCallback: onProgress });
  }

  async *chat(messages, opts = {}) {
    const stream = await this.engine.chat.completions.create({
      messages, stream: true, temperature: opts.temperature ?? 0.3, top_p: 0.9,
      max_tokens: opts.maxTokens ?? 900, repetition_penalty: 1.05,
    });
    for await (const chunk of stream) {
      const d = chunk.choices?.[0]?.delta?.content;
      if (d) yield d;
    }
  }

  interrupt() { this.engine?.interruptGenerate(); }
}

export class LocalLLM {
  constructor(baseUrl, model) {
    this.baseUrl = baseUrl.replace(/\/+$/, '');
    this.model = model || 'local';
    this.ctrl = null;
  }

  async ping() {
    const r = await fetch(`${this.baseUrl}/v1/models`, { signal: AbortSignal.timeout(4000) });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const j = await r.json();
    return (j.data || []).map((m) => m.id);
  }

  async *chat(messages, opts = {}) {
    this.ctrl = new AbortController();
    const r = await fetch(`${this.baseUrl}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: this.model, messages, stream: true, temperature: opts.temperature ?? 0.3,
        max_tokens: opts.maxTokens ?? 1200 }),
      signal: this.ctrl.signal,
    });
    if (!r.ok) throw new Error(`Local server error: HTTP ${r.status} ${await r.text()}`);
    yield* parseSSE(r.body);
  }

  interrupt() { this.ctrl?.abort(); }
}
