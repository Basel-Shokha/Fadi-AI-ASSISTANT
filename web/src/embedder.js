// Query embedder: the same Xenova/bge-small-en-v1.5 quantized ONNX model used to build the index.
import { pipeline, env } from '@huggingface/transformers';

env.allowLocalModels = false;

export class Embedder {
  constructor(manifest) {
    this.model = manifest.vectors.model;
    this.prefix = manifest.vectors.query_prefix || '';
    this.pipe = null;
  }

  init(onProgress = () => {}) {
    // single shared promise: concurrent callers must not download/compile the model twice
    this.ready ||= pipeline('feature-extraction', this.model, { dtype: 'q8', progress_callback: onProgress })
      .then((p) => { this.pipe = p; return this; })
      .catch((e) => { this.ready = null; throw e; });
    return this.ready;
  }

  async embedQuery(q) {
    await this.init();
    const out = await this.pipe(this.prefix + q, { pooling: 'cls', normalize: true });
    return out.data; // Float32Array(384)
  }
}
