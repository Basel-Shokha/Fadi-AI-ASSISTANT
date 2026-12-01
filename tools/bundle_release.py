"""Bundle full multi-GB archives (raw HTTP cache, staging JSONL, embeddings cache, knowledge base, SFT data)
into GitHub-Release-sized parts (< 2 GB each, GitHub's per-asset limit) with a SHA-256 manifest.

  python tools/bundle_release.py                      # -> release/fadi-archive-<date>.tar.gz.part001 ...
  python tools/bundle_release.py --upload --tag kb-2026-12-01 --repo owner/repo   (needs GITHUB_TOKEN)
  python tools/bundle_release.py --restore release/  # reassemble + extract
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PART_BYTES = 1900 * 1024 * 1024
INCLUDE = ["data/raw", "data/staging", "data/state", "data/cache", "web/public/data", "training/data"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bundle(out_dir: Path, part_bytes: int = PART_BYTES) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"fadi-archive-{time.strftime('%Y%m%d')}.tar.gz"
    tar_path = out_dir / name
    with tarfile.open(tar_path, "w:gz", compresslevel=6) as tar:
        for rel in INCLUDE:
            if (ROOT / rel).exists():
                tar.add(ROOT / rel, arcname=rel)
    parts = []
    with open(tar_path, "rb") as f:
        k = 1
        while chunk := f.read(part_bytes):
            p = out_dir / f"{name}.part{k:03d}"
            p.write_bytes(chunk)
            parts.append({"file": p.name, "bytes": len(chunk), "sha256": sha256(p)})
            k += 1
    tar_path.unlink()
    manifest = {"archive": name, "parts": parts, "includes": INCLUDE, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out_dir / f"{name}.manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def restore(src: Path, dest: Path = ROOT):
    man = json.loads(next(src.glob("*.manifest.json")).read_text())
    tar_path = src / man["archive"]
    with open(tar_path, "wb") as w:
        for p in man["parts"]:
            fp = src / p["file"]
            assert sha256(fp) == p["sha256"], f"checksum mismatch: {fp}"
            w.write(fp.read_bytes())
    with tarfile.open(tar_path) as tar:
        tar.extractall(dest, filter="data")
    tar_path.unlink()
    print("restored", man["archive"], "->", dest)


def upload(manifest: dict, out_dir: Path, repo: str, tag: str):
    import requests
    tok = os.environ["GITHUB_TOKEN"]
    h = {"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"}
    r = requests.get(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=h)
    if r.status_code == 404:
        r = requests.post(f"https://api.github.com/repos/{repo}/releases", headers=h,
                          json={"tag_name": tag, "name": f"Knowledge archive {tag}",
                                "body": "Full Fadi Haddad AI Assistant data archive. Restore with `python tools/bundle_release.py --restore <dir>`."})
    r.raise_for_status()
    up = r.json()["upload_url"].split("{")[0]
    files = [p["file"] for p in manifest["parts"]] + [f"{manifest['archive']}.manifest.json"]
    for fn in files:
        with open(out_dir / fn, "rb") as f:
            u = requests.post(up, params={"name": fn}, headers={**h, "Content-Type": "application/octet-stream"}, data=f)
        u.raise_for_status()
        print("uploaded", u.json()["browser_download_url"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "release")
    ap.add_argument("--part-mb", type=int, default=1900)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--repo")
    ap.add_argument("--tag", default=f"kb-{time.strftime('%Y-%m-%d')}")
    ap.add_argument("--restore", type=Path)
    a = ap.parse_args()
    if a.restore:
        restore(a.restore)
        return
    m = bundle(a.out, a.part_mb * 1024 * 1024)
    print(json.dumps(m, indent=1))
    if a.upload:
        upload(m, a.out, a.repo, a.tag)


if __name__ == "__main__":
    main()
