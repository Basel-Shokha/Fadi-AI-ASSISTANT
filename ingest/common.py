"""HTTP with retry/backoff + on-disk cache, staging JSONL writer and resumable state."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Iterable, Iterator

import requests

from fadi_core import DATA_DIR

RAW_DIR = DATA_DIR / "raw"
STAGING_DIR = DATA_DIR / "staging"
STATE_DIR = DATA_DIR / "state"
USER_AGENT = "FadiHaddadAIAssistant-Ingest/1.0 (open-source sports-science RAG; https://github.com/)"

log = logging.getLogger("ingest")
_session = requests.Session()
_session.headers["User-Agent"] = USER_AGENT


def http_get(url: str, params: dict | None = None, cache: bool = True, retries: int = 6,
             timeout: int = 60, as_json: bool = True, min_interval: float = 0.0):
    """GET with exponential backoff on 429/5xx and a content-addressed raw cache (makes reruns resumable)."""
    key = hashlib.sha1((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()
    cpath = RAW_DIR / "http" / key[:2] / key
    if cache and cpath.exists():
        data = cpath.read_bytes()
        return json.loads(data) if as_json else data.decode("utf-8", "replace")
    delay = 2.0
    last = None
    for attempt in range(retries):
        if min_interval:
            time.sleep(min_interval)
        try:
            r = _session.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                if cache:
                    cpath.parent.mkdir(parents=True, exist_ok=True)
                    cpath.write_bytes(r.content)
                return r.json() if as_json else r.text
            if r.status_code == 404:
                return None
            last = f"HTTP {r.status_code}"
            ra = r.headers.get("Retry-After")
            wait = float(ra) if ra and ra.isdigit() else delay
        except requests.RequestException as e:  # network hiccup
            last = str(e)
            wait = delay
        log.warning("GET %s failed (%s); retry %d in %.0fs", url, last, attempt + 1, wait)
        time.sleep(min(wait, 60))
        delay *= 2
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last}")


def write_jsonl(path: Path, records: Iterable[dict], append: bool = False) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:  # truncated last line after a crash
                    continue


def load_state(name: str) -> dict:
    p = STATE_DIR / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(name: str, state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_DIR / f"{name}.json.tmp"
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(STATE_DIR / f"{name}.json")
