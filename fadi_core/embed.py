"""ONNX embedder for Xenova/bge-small-en-v1.5 (the exact same quantized ONNX file transformers.js loads
in the browser, so offline document vectors and in-browser query vectors live in the same space)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from . import ROOT

MODEL_ID = "Xenova/bge-small-en-v1.5"
MODEL_FILE = "onnx/model_quantized.onnx"
DIM = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MODEL_DIR = Path(os.environ.get("FADI_MODEL_DIR", ROOT / "models"))


def ensure_model() -> Path:
    # plain HTTPS downloads work behind strict proxies/firewalls (Xet needs extra hosts)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    local = MODEL_DIR / "bge-small-en-v1.5"
    for f in (MODEL_FILE, "tokenizer.json"):
        if not (local / f).exists():
            hf_hub_download(MODEL_ID, f, local_dir=local)
    return local


class Embedder:
    def __init__(self, max_length: int = 512, threads: int | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = ensure_model()
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(max_length)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(d / MODEL_FILE), so, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        # sort by length so padding is minimal
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = self.tok.encode_batch([texts[i] for i in idx])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feeds)[0]
            cls = hidden[:, 0, :]  # BGE uses CLS pooling
            cls /= np.linalg.norm(cls, axis=1, keepdims=True) + 1e-12
            out[idx] = cls
        return out

    def embed_query(self, q: str) -> np.ndarray:
        return self.embed([QUERY_PREFIX + q])[0]
