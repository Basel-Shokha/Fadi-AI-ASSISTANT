// Dual inference: (1) WebLLM in the browser (WebGPU), (2) local OpenAI-compatible server
// (llama.cpp `llama-server` on :8080, Ollama on :11434, LM Studio, ...).
import { CreateWebWorkerMLCEngine, prebuiltAppConfig } from '@mlc-ai/web-llm';
import { parseSSE } from './llm-sse.js';

export { parseSSE };

export const BROWSER_MODELS = [
  { id: 'Qwen2.5-1.5B-Instruct-q4f16_1-MLC', label: 'Qwen2.5 1.5B Instruct (default, ~1 GB)' },
  { id: 'Qwen2.5-3B-Instruct-q4f16_1-MLC', label: 'Qwen2.5 3B Instruct (~2 GB, best quality)' },
  { id: 'Llama-3.2-3B-Instruct-q4f16_1-MLC', label: 'Llama 3.2 3B Instruct (~2 GB)' },
  { id: 'Qwen3-4B-q4f16_1-MLC', label: 'Qwen3 4B (~2.5 GB)' },
  { id: 'Llama-3.2-1B-Instruct-q4f16_1-MLC', label: 'Llama 3.2 1B Instruct (~0.9 GB, low-end GPUs)' },
  { id: 'Qwen2.5-0.5B-Instruct-q4f16_1-MLC', label: 'Qwen2.5 0.5B Instruct (~0.4 GB, fastest)' },
];
export const DEFAULT_BROWSER_MODEL = BROWSER_MODELS[0].id;
export const CUSTOM_MODEL_ID = 'Fadi-Haddad-Custom-MLC';

export function webgpuAvailable() {
  return typeof navigator !== 'undefined' && 'gpu' in navigator;
}

/** Build the WebLLM appConfig. A custom fine-tuned model reuses the compiled WebGPU library of the
 *  base architecture it was fine-tuned from (same architecture + quantisation => same kernels). */
export function buildAppConfig(custom) {
  const list = [...prebuiltAppConfig.model_list];
  if (custom && custom.url) {
    const base = list.find((m) => m.model_id === custom.baseModelId);
    if (!base) throw new Error(`Unknown base model ${custom.baseModelId}`);
    list.push({
      model: custom.url,
      model_id: CUSTOM_MODEL_ID,
      model_lib: custom.libUrl || base.model_lib,
      overrides: { context_window_size: 4096 },
      vram_required_MB: base.vram_required_MB,
      low_resource_required: base.low_resource_required,
    });
  }
  return { ...prebuiltAppConfig, model_list: list };
}

export class BrowserLLM {
  constructor() { this.engine = null; this.modelId = null; }

  async load(modelId, custom, onProgress) {
    if (!webgpuAvailable()) throw new Error('WebGPU is not available in this browser. Use Chrome/Edge 113+ or switch to Local mode.');
    if (this.engine && this.modelId === modelId) return;
    const appConfig = buildAppConfig(custom);
    if (this.engine) await this.engine.reload(modelId);
    else {
      this.engine = await CreateWebWorkerMLCEngine(
        new Worker(new URL('./llm-worker.js', import.meta.url), { type: 'module' }),
        modelId, { appConfig, initProgressCallback: onProgress });
    }
    this.modelId = modelId;
  }

  async *chat(messages, opts = {}) {
    const stream = await this.engine.chat.completions.create({
      messages, stream: true, temperature: opts.temperature ?? 0.4, top_p: 0.9,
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
      body: JSON.stringify({ model: this.model, messages, stream: true, temperature: opts.temperature ?? 0.4,
        max_tokens: opts.maxTokens ?? 1200 }),
      signal: this.ctrl.signal,
    });
    if (!r.ok) throw new Error(`Local server error: HTTP ${r.status} ${await r.text()}`);
    yield* parseSSE(r.body);
  }

  interrupt() { this.ctrl?.abort(); }
}
