"""Build fadi_sports_core.db (SQLite + FTS5) and the sharded int8 vector index from staging JSONL.

Steps: load staging -> deduplicate documents -> chunk -> write structured tables + chunks + FTS5
-> embed chunks (cached by content hash, resumable) -> write vector shards (<90 MB each)
-> split the DB into parts if it exceeds 90 MB -> write manifest.json.
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import time
from pathlib import Path

import numpy as np

from fadi_core import DATA_DIR, DB_OUT_DIR
from fadi_core.text import Deduper, chunk_text, content_hash
from fadi_core.vectors import MAX_SHARD_BYTES, gzip_file, quantize, split_file, write_shards
from ingest.common import STAGING_DIR, read_jsonl

log = logging.getLogger("build_db")
DB_NAME = "fadi_sports_core.db"
CACHE = DATA_DIR / "cache" / "embeddings"

SCHEMA = """
PRAGMA page_size = 4096;
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE documents (id INTEGER PRIMARY KEY, doc_id TEXT UNIQUE, source TEXT, kind TEXT, title TEXT,
  url TEXT, citation TEXT, license TEXT, n_chunks INTEGER);
-- passages store only a reference to their document; title/citation/url live once in documents
CREATE TABLE chunk_text (id INTEGER PRIMARY KEY, doc_ref INTEGER NOT NULL, text TEXT);
CREATE INDEX idx_chunk_doc ON chunk_text(doc_ref);
CREATE VIEW chunks AS SELECT c.id AS id, d.doc_id AS doc_id, d.source AS source, d.kind AS kind, d.title AS title,
  c.text AS text, d.citation AS citation, d.url AS url FROM chunk_text c JOIN documents d ON d.id = c.doc_ref;
-- detail=column: no token positions (we never run phrase/NEAR queries) -> ~45% smaller index; top-10 identical to
-- detail=full on the 50 queries in tools/verify_kb.py (term frequency is capped per column, so ties can differ)
CREATE VIRTUAL TABLE chunks_fts USING fts5(title, text, content='chunks', content_rowid='id',
  tokenize='porter unicode61', detail=column);
CREATE TABLE exercises (id TEXT PRIMARY KEY, name TEXT, category TEXT, level TEXT, force TEXT, mechanic TEXT,
  equipment TEXT, movement_pattern TEXT, joint_actions TEXT, joints TEXT, primary_muscles TEXT,
  secondary_muscles TEXT, instructions TEXT, prescription TEXT, images TEXT);
CREATE TABLE exercise_muscles (exercise_id TEXT, muscle TEXT, role TEXT);
CREATE INDEX idx_em_muscle ON exercise_muscles(muscle);
CREATE VIRTUAL TABLE exercises_fts USING fts5(name, primary_muscles, secondary_muscles, equipment, instructions,
  content='exercises', tokenize='porter unicode61');
CREATE TABLE muscle_groups (name TEXT PRIMARY KEY, muscles TEXT, actions TEXT, joints TEXT, nerve TEXT, notes TEXT,
  exercise_count INTEGER);
CREATE TABLE papers (paper_id TEXT PRIMARY KEY, pmid TEXT, pmcid TEXT, doi TEXT, title TEXT, authors TEXT, year TEXT,
  journal TEXT, cited_by INTEGER, license TEXT, topic TEXT, keywords TEXT, url TEXT, citation TEXT, has_fulltext INTEGER);
CREATE INDEX idx_papers_topic ON papers(topic);
CREATE TABLE sport_rules (title TEXT, sport_category TEXT, url TEXT, summary TEXT, sections INTEGER);
CREATE TABLE matches (match_id INTEGER PRIMARY KEY, competition TEXT, season TEXT, date TEXT, stage TEXT, home TEXT,
  away TEXT, home_score INTEGER, away_score INTEGER, stadium TEXT, referee TEXT);
CREATE TABLE team_season_tables (competition TEXT, season TEXT, team TEXT, p INTEGER, w INTEGER, d INTEGER, l INTEGER,
  gf INTEGER, ga INTEGER, pts INTEGER);
CREATE TABLE team_match_stats (match_id INTEGER, competition TEXT, season TEXT, team TEXT, stats TEXT);
CREATE TABLE foods (fdc_id INTEGER PRIMARY KEY, name TEXT, category TEXT, nutrients TEXT);
CREATE TABLE olympic_results (games TEXT, year INTEGER, season TEXT, sport TEXT, event TEXT, medal TEXT, athlete TEXT,
  team TEXT, noc TEXT);
"""


def paper_docs() -> list[dict]:
    secs = {r["paper_id"]: r["sections"] for r in read_jsonl(STAGING_DIR / "paper_sections.jsonl")}
    docs = []
    for p in read_jsonl(STAGING_DIR / "papers.jsonl"):
        base = dict(source="europepmc", kind=f"paper:{p['topic']}", url=p["url"], citation=p["citation"],
                    license=p.get("license") or "open access")
        docs.append({**base, "doc_id": f"paper:{p['paper_id']}", "title": p["title"],
                     "text": f"{p['title']}. {p['abstract']}"})
        for k, s in enumerate(secs.get(p["paper_id"], [])):
            docs.append({**base, "doc_id": f"paper:{p['paper_id']}:sec{k}", "title": f"{p['title']} - {s['section']}",
                         "text": s["text"]})
    return docs


def load_documents() -> list[dict]:
    docs = []
    for name in ("docs_exercises", "docs_openstax", "docs_wikipedia", "docs_statsbomb", "docs_usda", "docs_olympics"):
        docs.extend(read_jsonl(STAGING_DIR / f"{name}.jsonl"))
    docs.extend(paper_docs())
    return docs


def embed_cached(texts: list[str], hashes: list[str], batch: int = 64) -> np.ndarray:
    """Embeddings cached per content hash in data/cache/embeddings/*.npz (resumable, incremental)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache: dict[str, np.ndarray] = {}
    for f in sorted(CACHE.glob("*.npz")):
        z = np.load(f)
        for h, v in zip(z["hashes"], z["vecs"]):
            cache[str(h)] = v
    todo = [i for i, h in enumerate(hashes) if h not in cache]
    log.info("embeddings: %d cached, %d to compute", len(hashes) - len(todo), len(todo))
    if todo:
        from fadi_core.embed import Embedder
        emb = Embedder()
        step = 2048
        t0 = time.time()
        for s in range(0, len(todo), step):
            idx = todo[s:s + step]
            vecs = emb.embed([texts[i] for i in idx], batch_size=batch)
            np.savez(CACHE / f"part_{int(time.time() * 1000)}.npz", hashes=np.array([hashes[i] for i in idx]),
                     vecs=vecs.astype(np.float32))
            for i, v in zip(idx, vecs):
                cache[hashes[i]] = v
            done = s + len(idx)
            log.info("embedded %d/%d (%.1f chunks/s)", done, len(todo), done / (time.time() - t0))
    return np.stack([cache[h] for h in hashes]) if hashes else np.zeros((0, 384), np.float32)


def build(out_dir: Path = DB_OUT_DIR, max_words: int = 180, overlap: int = 30, embed: bool = True,
          max_shard_bytes: int = MAX_SHARD_BYTES, compress: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / DB_NAME
    tmp = out_dir / (DB_NAME + ".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript(SCHEMA)

    # ---- documents + chunks (deduplicated) ----
    docs = load_documents()
    doc_dedup, chunk_dedup = Deduper(jaccard=0.9), Deduper(jaccard=0.95)
    n_dup_docs = n_dup_chunks = 0
    chunk_rows = []
    seen_ids = set()
    for d in docs:
        if d["doc_id"] in seen_ids or doc_dedup.is_duplicate(d["text"]):
            n_dup_docs += 1
            continue
        seen_ids.add(d["doc_id"])
        pieces = [d["text"]] if d.get("kind") == "exercise" else chunk_text(d["text"], max_words, overlap)
        kept_text = []
        for c in pieces:
            if len(c.split()) < 12 or chunk_dedup.is_duplicate(c):
                n_dup_chunks += 1
                continue
            kept_text.append(c)
        doc_ref = con.execute(
            "INSERT INTO documents(doc_id,source,kind,title,url,citation,license,n_chunks) VALUES (?,?,?,?,?,?,?,?)",
            (d["doc_id"], d["source"], d.get("kind"), d["title"], d.get("url"), d.get("citation"),
             d.get("license"), len(kept_text))).lastrowid
        for c in kept_text:
            # (doc_ref, title, text, hash); chunk ids are assigned in this order (1..N) == vector row order
            chunk_rows.append((doc_ref, d["title"], c, content_hash(d["title"] + "\n" + c)))
    con.executemany("INSERT INTO chunk_text(id, doc_ref, text) VALUES (?,?,?)",
                    [(i, r[0], r[2]) for i, r in enumerate(chunk_rows, 1)])
    con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
    log.info("documents: %d loaded, %d duplicates removed; chunks: %d kept, %d dropped (dup/short)",
             len(docs), n_dup_docs, len(chunk_rows), n_dup_chunks)

    # ---- structured tables ----
    j = json.dumps
    for e in read_jsonl(STAGING_DIR / "exercises.jsonl"):
        con.execute("INSERT OR REPLACE INTO exercises VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (e["id"], e["name"], e["category"], e["level"], e["force"], e["mechanic"], e["equipment"],
                     e["movement_pattern"], e["joint_actions"], ", ".join(e["joints"]), ", ".join(e["primary_muscles"]),
                     ", ".join(e["secondary_muscles"]), j(e["instructions"]), e["prescription"], j(e["images"])))
        con.executemany("INSERT INTO exercise_muscles VALUES (?,?,?)",
                        [(e["id"], m, "primary") for m in e["primary_muscles"]] +
                        [(e["id"], m, "secondary") for m in e["secondary_muscles"]])
    con.execute("INSERT INTO exercises_fts(exercises_fts) VALUES ('rebuild')")
    for g in read_jsonl(STAGING_DIR / "muscle_groups.jsonl"):
        con.execute("INSERT INTO muscle_groups VALUES (?,?,?,?,?,?,?)",
                    (g["name"], g["muscles"], g["actions"], g["joints"], g["nerve"], g["notes"], g["exercise_count"]))
    ft = {r["paper_id"] for r in read_jsonl(STAGING_DIR / "paper_sections.jsonl") if r["sections"]}
    for p in read_jsonl(STAGING_DIR / "papers.jsonl"):
        con.execute("INSERT OR IGNORE INTO papers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (p["paper_id"], p.get("pmid"), p.get("pmcid"), p.get("doi"), p["title"], p.get("authors"),
                     p.get("year"), p.get("journal"), p.get("cited_by"), p.get("license"), p["topic"],
                     ", ".join(k for k in (p.get("keywords") or []) if k), p["url"], p["citation"], int(p["paper_id"] in ft)))
    for r in read_jsonl(STAGING_DIR / "sport_rules.jsonl"):
        con.execute("INSERT INTO sport_rules VALUES (?,?,?,?,?)",
                    (r["title"], r["sport_category"], r["url"], r["summary"], r["sections"]))
    for m in read_jsonl(STAGING_DIR / "matches.jsonl"):
        con.execute("INSERT OR IGNORE INTO matches VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (m["match_id"], m["competition"], m["season"], m["date"], m["stage"], m["home"], m["away"],
                     m["home_score"], m["away_score"], m["stadium"], m["referee"]))
    for t in read_jsonl(STAGING_DIR / "team_season_tables.jsonl"):
        con.execute("INSERT INTO team_season_tables VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (t["competition"], t["season"], t["team"], t["p"], t["w"], t["d"], t["l"], t["gf"], t["ga"], t["pts"]))
    for s in read_jsonl(STAGING_DIR / "team_match_stats.jsonl"):
        stats = {k: v for k, v in s.items() if k not in ("match_id", "competition", "season", "team")}
        con.execute("INSERT INTO team_match_stats VALUES (?,?,?,?,?)",
                    (s["match_id"], s["competition"], s["season"], s["team"], j(stats)))

    for f in read_jsonl(STAGING_DIR / "foods.jsonl"):
        con.execute("INSERT OR IGNORE INTO foods VALUES (?,?,?,?)", (f["fdc_id"], f["name"], f["category"],
                    j({k: v for k, v in f.items() if k not in ("fdc_id", "name", "category")})))
    con.executemany("INSERT INTO olympic_results VALUES (?,?,?,?,?,?,?,?,?)",
                    [(r["games"], r["year"], r["season"], r["sport"], r["event"], r["medal"], r["athlete"], r["team"], r["noc"])
                     for r in read_jsonl(STAGING_DIR / "olympic_results.jsonl")])
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in
              ("documents", "chunks", "exercises", "muscle_groups", "papers", "sport_rules", "matches",
               "team_season_tables", "team_match_stats", "foods", "olympic_results")}
    sources = dict(con.execute("SELECT source, COUNT(*) FROM chunks GROUP BY source").fetchall())
    # content-derived: identical data -> identical build id -> byte-identical database (verifiable builds)
    import hashlib
    h = hashlib.sha256()
    for r in chunk_rows:
        h.update(r[3].encode())
    h.update(json.dumps(counts, sort_keys=True).encode())
    build_id = h.hexdigest()[:16]
    con.executemany("INSERT INTO meta VALUES (?,?)", [("build_id", build_id), ("counts", j(counts)),
                                                     ("embedding_model", "Xenova/bge-small-en-v1.5")])
    con.commit()
    con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
    con.commit()
    con.execute("VACUUM")
    con.close()
    db_path.unlink(missing_ok=True)
    for old in out_dir.glob(DB_NAME + ".part*"):
        old.unlink()
    tmp.replace(db_path)

    # ---- vectors ----
    shards = []
    if embed:
        texts = [f"{r[1]}\n{r[2]}" for r in chunk_rows]
        vecs = embed_cached(texts, [r[3] for r in chunk_rows])
        shards = write_shards(quantize(vecs), out_dir, max_shard_bytes, compress=compress)

    raw_db_bytes = db_path.stat().st_size
    for old in out_dir.glob(DB_NAME + ".*gz*"):
        old.unlink()
    db_files = split_file(gzip_file(db_path) if compress else db_path, max_shard_bytes)
    manifest = {
        "name": "Fadi Haddad AI Assistant knowledge base", "build_id": build_id,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "database": {"name": DB_NAME, "files": db_files, "bytes": sum(f["bytes"] for f in db_files),
                     "compression": "gzip" if compress else None, "uncompressed_bytes": raw_db_bytes},
        "vectors": {"model": "Xenova/bge-small-en-v1.5", "dim": 384, "dtype": "int8", "scale": 127,
                    "pooling": "cls", "normalize": True,
                    "query_prefix": "Represent this sentence for searching relevant passages: ",
                    "count": len(chunk_rows) if embed else 0, "shards": shards,
                    "compression": "gzip" if compress else None},
        "counts": counts, "chunks_by_source": sources,
        "max_file_bytes": max_shard_bytes,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for f in list(db_files) + shards:
        assert f["bytes"] <= max_shard_bytes, f
    log.info("manifest written: %s", json.dumps(counts))
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DB_OUT_DIR)
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--no-compress", action="store_true", help="write raw .db/.bin instead of gzip")
    ap.add_argument("--max-words", type=int, default=180)
    ap.add_argument("--overlap", type=int, default=30)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    build(args.out, args.max_words, args.overlap, embed=not args.no_embed, compress=not args.no_compress)


if __name__ == "__main__":
    main()
