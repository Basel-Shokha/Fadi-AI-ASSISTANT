"""Text cleaning, hashing, deduplication and chunking."""
from __future__ import annotations

import hashlib
import html
import re
import unicodedata

_WS = re.compile(r"\s+")
_TAG = re.compile(r"<[^>]+>")


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    text = html.unescape(text)
    text = _TAG.sub(" ", text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace(" ", " ")
    return _WS.sub(" ", text).strip()


def norm_key(text: str) -> str:
    """Aggressive normalisation used for duplicate detection."""
    t = clean_text(text).lower()
    t = re.sub(r"[^a-z0-9 ]", "", t)
    return _WS.sub(" ", t).strip()


def content_hash(text: str) -> str:
    return hashlib.sha1(norm_key(text).encode("utf-8")).hexdigest()


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENT.split(text) if s.strip()]


def chunk_text(text: str, max_words: int = 180, overlap_words: int = 30) -> list[str]:
    """Sentence-aware chunking with word overlap. Sentences longer than max_words are hard-split."""
    text = clean_text(text)
    if not text:
        return []
    sentences: list[list[str]] = []
    for s in split_sentences(text):
        w = s.split()
        while len(w) > max_words:
            sentences.append(w[:max_words])
            w = w[max_words:]
        if w:
            sentences.append(w)
    chunks, cur, fresh = [], [], False
    for sw in sentences:
        if cur and fresh and len(cur) + len(sw) > max_words:
            chunks.append(" ".join(cur))
            cur = cur[-overlap_words:] if overlap_words else []
            # never let overlap alone push the next sentence over the limit
            if len(cur) + len(sw) > max_words:
                cur = []
        cur.extend(sw)
        fresh = True
    if cur and fresh:
        chunks.append(" ".join(cur))
    return chunks


class Deduper:
    """Exact (normalised hash) dedup plus near-duplicate detection via word-shingle Jaccard on a bucketed index."""

    def __init__(self, jaccard: float = 0.9, shingle: int = 5):
        self.seen: set[str] = set()
        self.jaccard = jaccard
        self.k = shingle
        self.buckets: dict[str, list[frozenset]] = {}

    def _shingles(self, text: str) -> frozenset:
        w = norm_key(text).split()
        if len(w) < self.k:
            return frozenset([" ".join(w)])
        return frozenset(" ".join(w[i:i + self.k]) for i in range(len(w) - self.k + 1))

    def is_duplicate(self, text: str) -> bool:
        h = content_hash(text)
        if h in self.seen:
            return True
        sh = self._shingles(text)
        # bucket by the lexicographically smallest shingles (cheap minhash-like blocking)
        keys = sorted(sh)[:3]
        for key in keys:
            for other in self.buckets.get(key, []):
                inter = len(sh & other)
                if inter and inter / len(sh | other) >= self.jaccard:
                    return True
        self.seen.add(h)
        for key in keys:
            self.buckets.setdefault(key, []).append(sh)
        return False
