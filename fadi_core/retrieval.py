"""Hybrid retrieval: SQLite FTS5 (BM25) + dense vectors, fused with Reciprocal Rank Fusion.
web/src/rag.js implements the same algorithm in the browser."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from .vectors import VectorIndex, load_db_path

STOPWORDS = set("""a an and are as at be but by can do does did for from has have how i if in into is it its
me my of on or our should so that the their them then there these they this to was we what when where which
who why will with would you your am been being any about after again all also just very more most much
""".split())

RRF_K = 60
_SECTION_SUFFIX = re.compile(r":(sec)?\d+$")


def parent_doc(doc_id: str) -> str:
    """wiki:Title:3 -> wiki:Title, paper:PMC1:sec0 -> paper:PMC1 (diversify results across articles)."""
    return _SECTION_SUFFIX.sub("", doc_id)


def fts_query(text: str) -> str:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    # keep one-letter tokens only where they carry meaning: "vitamin d", "vitamin b12" is already long enough
    words = [w for i, w in enumerate(toks)
             if (w not in STOPWORDS and len(w) > 1) or (len(w) == 1 and w.isalpha() and i and toks[i - 1] == "vitamin")]
    seen, terms = set(), []
    for w in words:
        if w not in seen:
            seen.add(w)
            terms.append(f'"{w}"*' if len(w) > 3 else f'"{w}"')
    return " OR ".join(terms[:24])


def rrf(rank_lists: list[list[int]], k: int = RRF_K, weights: list[float] | None = None) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    weights = weights or [1.0] * len(rank_lists)
    for w, lst in zip(weights, rank_lists):
        for r, doc in enumerate(lst):
            scores[doc] = scores.get(doc, 0.0) + w / (k + r + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


class Retriever:
    def __init__(self, data_dir: Path, embedder=None):
        self.vi = VectorIndex(data_dir)
        self.db = sqlite3.connect(str(load_db_path(Path(data_dir), self.vi.manifest)), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.embedder = embedder
        self.last_top_similarity: float | None = None

    def lexical(self, q: str, k: int = 30) -> list[int]:
        m = fts_query(q)
        if not m:
            return []
        rows = self.db.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts, 2.0, 1.0) LIMIT ?",
            (m, k)).fetchall()
        return [r[0] for r in rows]

    def dense(self, q: str, k: int = 30) -> list[tuple[int, float]]:
        if self.embedder is None:
            return []
        return self.vi.search(self.embedder.embed_query(q), k)

    def search(self, q: str, k: int = 6, per_doc: int = 2, demote_kinds: tuple[str, ...] = ()) -> list[dict]:
        """demote_kinds: document kinds to rank after everything else (e.g. ('exercise',) for symptom questions,
        so injury/physiology evidence comes before exercise-catalogue entries)."""
        lex = self.lexical(q)
        den = self.dense(q)
        self.last_top_similarity = den[0][1] if den else None
        fused = rrf([lex, [i for i, _ in den]], weights=[1.0, 1.2])
        rows = []
        for rowid, score in fused:
            r = self.db.execute("SELECT id, doc_id, source, kind, title, text, citation, url FROM chunks WHERE id=?",
                                (rowid,)).fetchone()
            if r:
                rows.append((r, score))
        if demote_kinds:
            rows.sort(key=lambda rs: rs[0]["kind"] in demote_kinds)  # stable: keeps RRF order within groups
        out, per = [], {}
        for r, score in rows:
            key = parent_doc(r["doc_id"])
            if per.get(key, 0) >= per_doc:
                continue
            per[key] = per.get(key, 0) + 1
            d = dict(r)
            d["score"] = score
            out.append(d)
            if len(out) >= k:
                break
        return out
