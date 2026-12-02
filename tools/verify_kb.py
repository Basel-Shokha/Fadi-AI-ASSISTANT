"""Verify a compressed knowledge base against an uncompressed reference build.

  python tools/verify_kb.py --ref <dir built with --no-compress> --test web/public/data
Checks: manifest checksums, byte-identical database after decompression (when both builds come from the
same staging data), identical vectors, and identical top-k retrieval for a fixed set of 50 diverse queries."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fadi_core.retrieval import Retriever  # noqa: E402
from fadi_core.vectors import VectorIndex, load_db_path  # noqa: E402

QUERIES = [
    "my knees hurt after squats", "patellar tendinopathy heavy slow resistance", "achilles tendon stiff in the morning",
    "hamstring strain return to sprinting", "ACL reconstruction rehabilitation timeline", "lateral ankle sprain balance training",
    "rotator cuff pain overhead press", "low back pain after deadlifts", "tennis elbow grip pain", "shin splints in runners",
    "plantar fasciitis treatment", "concussion return to play protocol", "mechanical tension vs metabolic stress",
    "how many sets per week for hypertrophy", "training to failure and muscle growth", "Henneman size principle",
    "VO2max interval training 4x4", "lactate threshold training", "polarized endurance training", "concurrent training interference",
    "creatine supplementation sprint performance", "caffeine dose before exercise", "protein intake per kg for muscle gain",
    "carbohydrate loading marathon", "iron deficiency in female athletes", "foods highest in protein", "calories in banana",
    "sleep deprivation and performance", "overtraining syndrome symptoms", "heart rate variability monitoring",
    "delayed onset muscle soreness recovery", "cold water immersion after training", "static stretching before sprinting",
    "plyometric training jump height", "velocity based training", "Romanian deadlift muscles worked", "bench press biomechanics",
    "pull up lats", "offside rule football", "basketball shot clock", "boxing weight classes", "powerlifting rules",
    "World Cup 2022 xG", "Olympic 100m gold medallists", "body profile of Olympic rowers", "marathon world record progression",
    "altitude training red blood cells", "heat acclimation", "youth athletes resistance training safety", "sarcopenia power training",
]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--test", type=Path, default=ROOT / "web" / "public" / "data")
    ap.add_argument("--dense", action="store_true", help="also compare dense retrieval (loads the embedding model)")
    a = ap.parse_args()
    ok = True
    mt = json.loads((a.test / "manifest.json").read_text())
    for f in mt["database"]["files"] + mt["vectors"]["shards"]:
        good = sha(a.test / f["file"]) == f["sha256"]
        ok &= good
        print(("OK  " if good else "BAD ") + f"checksum {f['file']}")
    big = [p.name for p in a.test.iterdir() if p.stat().st_size >= 90 * 1024 * 1024]
    print(("OK  " if not big else "BAD ") + f"files >= 90 MB: {big}")
    ok &= not big
    mr = json.loads((a.ref / "manifest.json").read_text())
    same_db = sha(load_db_path(a.ref, mr)) == sha(load_db_path(a.test, mt))
    print(("OK  " if same_db else "BAD ") + "decompressed database is byte-identical to reference")
    ok &= same_db
    vr, vt = VectorIndex(a.ref), VectorIndex(a.test)
    same_vec = np.array_equal(vr.mat, vt.mat)
    print(("OK  " if same_vec else "BAD ") + f"vectors identical ({vt.mat.shape})")
    ok &= same_vec
    emb = None
    if a.dense:
        from fadi_core.embed import Embedder
        emb = Embedder()
    rr, rt = Retriever(a.ref, emb), Retriever(a.test, emb)
    mism = 0
    for q in QUERIES:
        hr = [h["id"] for h in rr.search(q, k=6)]
        ht = [h["id"] for h in rt.search(q, k=6)]
        if hr != ht or not hr:
            mism += 1
            print("BAD query:", q, hr, ht)
    print(("OK  " if not mism else "BAD ") + f"retrieval identical for {len(QUERIES) - mism}/{len(QUERIES)} queries "
          f"({'hybrid' if emb else 'lexical'})")
    ok &= not mism
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
