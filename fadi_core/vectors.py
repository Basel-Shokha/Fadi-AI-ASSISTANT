"""Sharded int8 vector index.

Layout (web/public/data/):
  manifest.json                      - dims, count, shard list, db file list, checksums
  knowledge_shard_001.bin, ...       - raw int8 matrices, row i == chunks.rowid (i+1) order
Each vector is L2-normalised float32 quantised as round(v * 127). Cosine == dot / 127^2 (monotone).
"""
from __future__ import annotations

import gzip
import hashlib
import shutil
import json
from pathlib import Path

import numpy as np

MAX_SHARD_BYTES = 90 * 1024 * 1024  # GitHub hard limit is 100 MB; stay well below it
SCALE = 127.0


def quantize(vecs: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(vecs * SCALE), -127, 127).astype(np.int8)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_shards(vecs_q: np.ndarray, out_dir: Path, max_bytes: int = MAX_SHARD_BYTES,
                 prefix: str = "knowledge_shard", compress: bool = False) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in list(out_dir.glob(f"{prefix}_*.bin")) + list(out_dir.glob(f"{prefix}_*.bin.*gz")):
        old.unlink()
    n, dim = vecs_q.shape
    rows_per = max(1, max_bytes // dim)
    shards = []
    for k, start in enumerate(range(0, max(n, 1), rows_per), 1):
        part = vecs_q[start:start + rows_per]
        if part.size == 0:
            break
        raw = np.ascontiguousarray(part).tobytes()
        if compress:
            p = out_dir / f"{prefix}_{k:03d}.bin.fgz"
            p.write_bytes(gzip.compress(raw, 9, mtime=0))
        else:
            p = out_dir / f"{prefix}_{k:03d}.bin"
            p.write_bytes(raw)
        shards.append({"file": p.name, "start": int(start), "count": int(part.shape[0]),
                       "bytes": p.stat().st_size, "sha256": sha256(p)})
    return shards


def gzip_file(path: Path) -> Path:
    """Replace `path` with `path.fgz` (gzip data; deliberately NOT named .gz, because static servers add
    `Content-Encoding: gzip` to .gz files and browsers then decompress them behind our back).
    Deterministic: mtime=0, so unchanged data gives identical bytes."""
    out = path.with_name(path.name + ".fgz")
    with open(path, "rb") as r, open(out, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0, filename="") as w:
        shutil.copyfileobj(r, w, 1 << 20)
    path.unlink()
    return out


def split_file(path: Path, max_bytes: int = MAX_SHARD_BYTES) -> list[dict]:
    """Split a large file (e.g. the SQLite db) into numbered parts if it exceeds max_bytes.
    Returns the part list; the browser/local runner concatenates them in order."""
    size = path.stat().st_size
    for old in path.parent.glob(path.name + ".part*"):
        old.unlink()
    if size <= max_bytes:
        return [{"file": path.name, "bytes": size, "sha256": sha256(path)}]
    parts = []
    with open(path, "rb") as f:
        k = 1
        while True:
            b = f.read(max_bytes)
            if not b:
                break
            p = path.parent / f"{path.name}.part{k:03d}"
            p.write_bytes(b)
            parts.append({"file": p.name, "bytes": len(b), "sha256": sha256(p)})
            k += 1
    path.unlink()
    return parts


def load_db_path(data_dir: Path, manifest: dict) -> Path:
    """Return a path to a single SQLite file, reassembling parts if needed."""
    files = manifest["database"]["files"]
    gz = manifest["database"].get("compression") == "gzip"
    if len(files) == 1 and not gz:
        return data_dir / files[0]["file"]
    import tempfile
    key = hashlib.sha256("".join(f.get("sha256") or f["file"] for f in files).encode()).hexdigest()[:16]
    out = Path(tempfile.gettempdir()) / f"fadi_{manifest['build_id']}_{key}.db"
    if not out.exists():
        tmp = out.with_suffix(".tmp")
        with open(tmp, "wb") as w:
            if gz:
                import io
                joined = b"".join((data_dir / f["file"]).read_bytes() for f in files)
                with gzip.GzipFile(fileobj=io.BytesIO(joined)) as g:
                    shutil.copyfileobj(g, w, 1 << 20)
            else:
                for f in files:
                    w.write((data_dir / f["file"]).read_bytes())
        tmp.replace(out)
    return out


class VectorIndex:
    def __init__(self, data_dir: Path):
        self.dir = Path(data_dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        v = self.manifest["vectors"]
        def read(f):
            b = (self.dir / f).read_bytes()
            return gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b
        mats = [np.frombuffer(read(s["file"]), dtype=np.int8).reshape(-1, v["dim"]) for s in v["shards"]]
        self.mat = np.concatenate(mats) if mats else np.zeros((0, v["dim"]), np.int8)
        self.matf = self.mat.astype(np.float32) / SCALE

    def search(self, qvec: np.ndarray, k: int = 20) -> list[tuple[int, float]]:
        if not len(self.matf):
            return []
        scores = self.matf @ qvec.astype(np.float32)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i) + 1, float(scores[i])) for i in top]  # rowid is 1-based
