// The only model the app uses: our fine-tuned Fadi Haddad 3B (Qwen2.5-3B-Instruct + QLoRA), WebLLM q4f16_1.
// Weights live on the `model-weights` branch of this repo and are served by raw.githubusercontent.com (CORS-enabled).
// GitHub rejects files > 100 MB, so bigger weight files are split; llm-worker.js re-joins them on the fly.

export const MODEL = {
  id: 'Fadi-Haddad-3B-v1',
  label: 'Fadi Haddad 3B (v1)',
  // Real location of the files.
  baseUrl: 'https://raw.githubusercontent.com/Basel-Shokha/Fadi-AI-ASSISTANT/model-weights/fadi-v1/',
  // Address WebLLM is given; the worker maps it to baseUrl (WebLLM appends "resolve/main/" to model URLs).
  virtualUrl: 'https://fadi-model.invalid/fadi-v1',
  // Same architecture + quantisation as WebLLM's prebuilt Qwen2.5-3B, so its compiled WebGPU kernels are reused.
  baseModelId: 'Qwen2.5-3B-Instruct-q4f16_1-MLC',
  approxDownloadGB: 1.9,
  nLayers: 36, // transformer blocks (for partial GPU offload)
  // CPU engine (default): the same model as GGUF Q4_K_M, cut into 64 MB chunks (see parts.json).
  cpu: {
    baseUrl: 'https://raw.githubusercontent.com/Basel-Shokha/Fadi-AI-ASSISTANT/model-weights/fadi-v1-cpu/',
  },
};
