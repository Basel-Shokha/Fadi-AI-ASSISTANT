"""Convert a (merged) Qwen2 Hugging Face checkpoint to WebLLM/MLC q4f16_1 weights, in pure numpy.

Why: the only Linux build of the official `mlc_llm convert_weight` crashes (segfault in its quantizer JIT).
This reimplements the exact q4f16_1 group quantization; `--verify-against` proves byte-identity with the
official mlc-ai/Qwen2.5-3B-Instruct-q4f16_1-MLC weights when run on the base model.

  python training/convert_mlc.py <hf_model_dir> <out_dir> [--verify-against <official_mlc_dir>]

q4f16_1: groups of 32 along the input dim; scale = f16(max|w| * f16(1/7)); q = round(f16(f16(w/scale) + 7)),
clipped to [0, 14]; 8 nibbles packed little-endian into uint32; weight layout [out, in/8], scale [out, in/32].
Qwen2 fusion: c_attn = concat(q, k, v) (weights and biases), gate_up_proj = concat(gate, up). Tied embeddings.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

SHARD_CAP = 32 * 1024 * 1024
INV7 = np.float16(1 / 7)


def quantize(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = w.astype(np.float16)
    out, inn = w.shape
    assert inn % 32 == 0, w.shape
    g = w.reshape(out, inn // 32, 32)
    scale = (np.abs(g).max(axis=2) * INV7).astype(np.float16)
    x = (g / scale[..., None]).astype(np.float16)
    with np.errstate(invalid="ignore"):
        q = np.round((x + np.float16(7)).astype(np.float16).astype(np.float32))
    q = np.nan_to_num(q, nan=7.0)  # all-zero group: scale 0 -> 0/0; official kernel yields 7 (zero)
    q = np.clip(q, 0, 14).astype(np.uint32).reshape(out, inn // 8, 8)
    packed = np.zeros((out, inn // 8), dtype=np.uint32)
    for j in range(8):
        packed |= q[..., j] << np.uint32(4 * j)
    return packed, scale


class Loader:
    def __init__(self, model_dir: Path):
        import torch
        from safetensors import safe_open
        self.torch = torch
        self.files = {}
        for f in glob.glob(str(model_dir / "*.safetensors")):
            with safe_open(f, "pt") as s:
                for k in s.keys():
                    self.files[k] = f
        self.safe_open = safe_open

    def get(self, name: str) -> np.ndarray:
        with self.safe_open(self.files[name], "pt") as s:
            return s.get_tensor(name).to(self.torch.float16).numpy()


def tensors(model_dir: Path, n_layers: int):
    L = Loader(model_dir)
    w, s = quantize(L.get("model.embed_tokens.weight"))
    yield "model.embed_tokens.q_weight", w
    yield "model.embed_tokens.q_scale", s
    for i in range(n_layers):
        p = f"model.layers.{i}."
        yield p + "input_layernorm.weight", L.get(p + "input_layernorm.weight")
        yield p + "post_attention_layernorm.weight", L.get(p + "post_attention_layernorm.weight")
        qkv = np.concatenate([L.get(p + f"self_attn.{x}_proj.weight") for x in "qkv"], 0)
        w, s = quantize(qkv)
        yield p + "self_attn.c_attn.q_weight", w
        yield p + "self_attn.c_attn.q_scale", s
        yield p + "self_attn.c_attn.bias", np.concatenate([L.get(p + f"self_attn.{x}_proj.bias") for x in "qkv"], 0)
        w, s = quantize(L.get(p + "self_attn.o_proj.weight"))
        yield p + "self_attn.o_proj.q_weight", w
        yield p + "self_attn.o_proj.q_scale", s
        gu = np.concatenate([L.get(p + "mlp.gate_proj.weight"), L.get(p + "mlp.up_proj.weight")], 0)
        w, s = quantize(gu)
        yield p + "mlp.gate_up_proj.q_weight", w
        yield p + "mlp.gate_up_proj.q_scale", s
        w, s = quantize(L.get(p + "mlp.down_proj.weight"))
        yield p + "mlp.down_proj.q_weight", w
        yield p + "mlp.down_proj.q_scale", s
    yield "model.norm.weight", L.get("model.norm.weight")


def write_cache(gen, out: Path) -> dict:
    """tvmjs tensor-cache format: raw shards of concatenated tensors (<= SHARD_CAP unless a single tensor is bigger)."""
    out.mkdir(parents=True, exist_ok=True)
    records, cur, cur_bytes, k = [], [], 0, 0
    total_params, total_bytes = 0, 0

    def flush():
        nonlocal cur, cur_bytes, k
        if not cur:
            return
        name = f"params_shard_{k}.bin"
        buf = b"".join(b for _, b in cur)
        (out / name).write_bytes(buf)
        recs, off = [], 0
        for meta, b in cur:
            recs.append({**meta, "nbytes": len(b), "byteOffset": off})
            off += len(b)
        records.append({"dataPath": name, "format": "raw-shard", "nbytes": len(buf), "records": recs,
                        "md5sum": hashlib.md5(buf).hexdigest()})
        cur, cur_bytes, k = [], 0, k + 1

    for name, arr in gen:
        arr = np.ascontiguousarray(arr)
        b = arr.tobytes()
        if cur and cur_bytes + len(b) > SHARD_CAP:
            flush()
        cur.append(({"name": name, "shape": list(arr.shape), "dtype": str(arr.dtype), "format": "f32-to-bf16"}, b))
        cur_bytes += len(b)
        total_params += 1
        total_bytes += len(b)
        print(f"{name:55s} {str(arr.shape):18s} {arr.dtype}", flush=True)
    flush()
    meta = {"ParamSize": total_params, "ParamBytes": float(total_bytes), "BitsPerParam": 0}
    cache = {"metadata": meta, "records": records}
    for fn in ("tensor-cache.json", "ndarray-cache.json"):
        (out / fn).write_text(json.dumps(cache))
    return cache


def verify(out: Path, ref: Path) -> bool:
    def index(d: Path):
        c = json.loads((d / "tensor-cache.json").read_text())
        return {r["name"]: (rec["dataPath"], r) for rec in c["records"] for r in rec["records"]}
    a, b = index(out), index(ref)
    ok = set(a) == set(b)
    print("same tensor names:", ok, len(a), len(b))
    bad = 0
    for name in sorted(b):
        if name not in a:
            continue
        (fa, ra), (fb, rb) = a[name], b[name]
        if ra["shape"] != rb["shape"] or ra["dtype"] != rb["dtype"]:
            print("SHAPE/DTYPE MISMATCH", name, ra["shape"], rb["shape"])
            bad += 1
            continue
        with open(out / fa, "rb") as f:
            f.seek(ra["byteOffset"])
            xa = f.read(ra["nbytes"])
        with open(ref / fb, "rb") as f:
            f.seek(rb["byteOffset"])
            xb = f.read(rb["nbytes"])
        if xa != xb:
            bad += 1
            na, nb = np.frombuffer(xa, np.uint8), np.frombuffer(xb, np.uint8)
            print("BYTES DIFFER", name, f"{np.mean(na != nb):.6f} of bytes")
    print("tensors with differences:", bad)
    return ok and bad == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--config-from", type=Path, help="copy mlc-chat-config.json + tokenizer files from this dir")
    ap.add_argument("--verify-against", type=Path)
    a = ap.parse_args()
    cfg = json.loads((a.model_dir / "config.json").read_text())
    write_cache(tensors(a.model_dir, cfg["num_hidden_layers"]), a.out_dir)
    if a.config_from:
        for f in a.config_from.iterdir():
            if (f.suffix == ".json" and "cache" not in f.name) or f.name in ("merges.txt", "vocab.json"):
                shutil.copy(f, a.out_dir / f.name)
    if a.verify_against:
        raise SystemExit(0 if verify(a.out_dir, a.verify_against) else 1)


if __name__ == "__main__":
    main()
