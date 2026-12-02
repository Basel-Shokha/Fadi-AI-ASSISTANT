// Hybrid retrieval (FTS5 BM25 + int8 dense vectors, fused with RRF). Mirrors fadi_core/retrieval.py.

const STOPWORDS = new Set(`a an and are as at be but by can do does did for from has have how i if in into is it its
me my of on or our should so that the their them then there these they this to was we what when where which
who why will with would you your am been being any about after again all also just very more most much`.split(/\s+/));

export const RRF_K = 60;

// wiki:Title:3 -> wiki:Title, paper:PMC1:sec0 -> paper:PMC1 (diversify results across articles)
export const parentDoc = (docId) => docId.replace(/:(sec)?\d+$/, '');

export function ftsQuery(text) {
  const toks = text.toLowerCase().match(/[a-z0-9]+/g) || [];
  // keep one-letter tokens only where they carry meaning ("vitamin d")
  const words = toks.filter((w, i) => (!STOPWORDS.has(w) && w.length > 1) || (w.length === 1 && /[a-z]/.test(w) && i > 0 && toks[i - 1] === 'vitamin'));
  const terms = [...new Set(words)].map((w) => (w.length > 3 ? `"${w}"*` : `"${w}"`));
  return terms.slice(0, 24).join(' OR ');
}

export function rrf(rankLists, weights = null, k = RRF_K) {
  const scores = new Map();
  rankLists.forEach((lst, li) => {
    const w = weights ? weights[li] : 1;
    lst.forEach((doc, r) => scores.set(doc, (scores.get(doc) || 0) + w / (k + r + 1)));
  });
  return [...scores.entries()].sort((a, b) => b[1] - a[1]);
}

// int8 matrix (rows x dim) dot float32 query -> top-k [rowid(1-based), cosine]
export function denseSearch(mat, dim, query, k = 30, scale = 127) {
  const n = mat.length / dim;
  const scores = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    const off = i * dim;
    for (let j = 0; j < dim; j++) s += mat[off + j] * query[j];
    scores[i] = s / scale;
  }
  // partial selection of top-k
  const top = [];
  for (let i = 0; i < n; i++) {
    const v = scores[i];
    if (top.length < k) {
      top.push([i, v]);
      if (top.length === k) top.sort((a, b) => b[1] - a[1]);
    } else if (v > top[k - 1][1]) {
      let pos = k - 1;
      while (pos > 0 && top[pos - 1][1] < v) pos--;
      top.splice(pos, 0, [i, v]);
      top.pop();
    }
  }
  if (top.length < k) top.sort((a, b) => b[1] - a[1]);
  return top.map(([i, v]) => [i + 1, v]);
}

export class Retriever {
  constructor(kb, embedder) {
    this.kb = kb; // { db, vectors: Int8Array, dim, manifest }
    this.embedder = embedder;
    this.lastTopSimilarity = null;
  }

  lexical(q, k = 30) {
    const m = ftsQuery(q);
    if (!m) return [];
    return this.kb.db
      .selectArrays('SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts, 2.0, 1.0) LIMIT ?', [m, k])
      .map((r) => r[0]);
  }

  async dense(q, k = 30) {
    if (!this.embedder || !this.kb.vectors) return [];
    const v = await this.embedder.embedQuery(q);
    return denseSearch(this.kb.vectors, this.kb.dim, v, k, this.kb.manifest.vectors.scale);
  }

  // demoteKinds: kinds ranked after everything else, e.g. ['exercise'] for symptom questions
  async search(q, k = 6, perDoc = 2, demoteKinds = []) {
    const lex = this.lexical(q);
    let den = [];
    try { den = await this.dense(q); } catch (e) { console.warn('dense search unavailable', e); }
    this.lastTopSimilarity = den.length ? den[0][1] : null;
    const fused = rrf([lex, den.map((d) => d[0])], [1.0, 1.2]);
    let rows = [];
    for (const [rowid, score] of fused) {
      const r = this.kb.db.selectObject('SELECT id, doc_id, source, kind, title, text, citation, url FROM chunks WHERE id=?', [rowid]);
      if (r) rows.push([r, score]);
    }
    if (demoteKinds.length) rows = [...rows.filter(([r]) => !demoteKinds.includes(r.kind)), ...rows.filter(([r]) => demoteKinds.includes(r.kind))];
    const out = [];
    const per = new Map();
    for (const [r, score] of rows) {
      const key = parentDoc(r.doc_id);
      if ((per.get(key) || 0) >= perDoc) continue;
      per.set(key, (per.get(key) || 0) + 1);
      out.push({ ...r, score });
      if (out.length >= k) break;
    }
    return out;
  }
}
