// Loads the knowledge base (SQLite FTS5 DB + sharded int8 vectors) into the browser.
// Files are cached with the Cache API keyed by build_id, so the second visit is instant and offline.
import sqlite3InitModule from '@sqlite.org/sqlite-wasm';
import { gunzip } from './kb-gzip.js';

const CACHE_PREFIX = 'fadi-kb-';

async function fetchCached(url, cache, onBytes) {
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = new Uint8Array(await hit.arrayBuffer());
      onBytes(buf.length);
      return buf;
    }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url}: HTTP ${res.status}`);
  const reader = res.body.getReader();
  const parts = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    total += value.length;
    onBytes(value.length);
  }
  const buf = new Uint8Array(total);
  let off = 0;
  for (const p of parts) { buf.set(p, off); off += p.length; }
  if (cache) {
    try { await cache.put(url, new Response(buf)); } catch (e) { console.warn('cache put failed', e); }
  }
  return buf;
}

function concat(chunks) {
  if (chunks.length === 1) return chunks[0];
  const out = new Uint8Array(chunks.reduce((a, c) => a + c.length, 0));
  let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  return out;
}

export async function loadKnowledgeBase(baseUrl, onProgress = () => {}) {
  const manifest = await (await fetch(`${baseUrl}/manifest.json`, { cache: 'no-cache' })).json();
  let cache = null;
  try {
    if ('caches' in self) {
      const name = CACHE_PREFIX + manifest.build_id;
      for (const k of await caches.keys()) if (k.startsWith(CACHE_PREFIX) && k !== name) await caches.delete(k);
      cache = await caches.open(name);
    }
  } catch (e) { cache = null; }

  const files = [...manifest.database.files, ...manifest.vectors.shards];
  const totalBytes = files.reduce((a, f) => a + f.bytes, 0);
  let loaded = 0;
  const tick = (n) => { loaded += n; onProgress({ loaded, total: totalBytes }); };

  const [dbParts, vecParts, sqlite3] = await Promise.all([
    Promise.all(manifest.database.files.map((f) => fetchCached(`${baseUrl}/${f.file}`, cache, tick))),
    Promise.all(manifest.vectors.shards.map((f) => fetchCached(`${baseUrl}/${f.file}`, cache, tick))),
    sqlite3InitModule({ print: () => {}, printErr: console.warn }),
  ]);

  let bytes = concat(dbParts);
  if (manifest.database.compression === 'gzip') bytes = await gunzip(bytes);
  const p = sqlite3.wasm.allocFromTypedArray(bytes);
  const db = new sqlite3.oo1.DB();
  const rc = sqlite3.capi.sqlite3_deserialize(db.pointer, 'main', p, bytes.length, bytes.length,
    sqlite3.capi.SQLITE_DESERIALIZE_FREEONCLOSE | sqlite3.capi.SQLITE_DESERIALIZE_READONLY);
  if (rc) throw new Error(`sqlite3_deserialize failed: ${rc}`);

  const vecPlain = manifest.vectors.compression === 'gzip'
    ? await Promise.all(vecParts.map((b, i) => gunzip(b)))
    : vecParts;
  const vb = concat(vecPlain);
  const vectors = new Int8Array(vb.buffer, vb.byteOffset, vb.byteLength);
  return { db, vectors, dim: manifest.vectors.dim, manifest };
}
