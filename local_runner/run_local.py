#!/usr/bin/env python3
"""Fadi Haddad AI Assistant - fully offline local runner (RAG + llama-cpp-python on CPU).

  python local_runner/run_local.py                         # default GGUF (downloaded once), interactive chat
  python local_runner/run_local.py --model path/to/fadi-haddad-3b-Q4_K_M.gguf
  python local_runner/run_local.py --model https://github.com/<you>/<repo>/releases/download/v1.0/fadi-haddad-3b-Q4_K_M.gguf
  python local_runner/run_local.py --server http://localhost:8080   # use a running llama.cpp / Ollama server
  python local_runner/run_local.py --retrieval-only -q "eccentric training for patellar tendinopathy"

Chat commands: /checkin  /show  /sources  /reset  /quit
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fadi_core.persona import (CheckIn, build_messages, domain_gate, is_multi_question, is_symptom_message,  # noqa: E402
                               load_persona, needs_assessment, strip_pasted_greeting)

DEFAULT_GGUF_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
DEFAULT_GGUF_FILE = "qwen2.5-3b-instruct-q4_k_m.gguf"
DATA_DIR = ROOT / "web" / "public" / "data"
MODELS_DIR = Path(os.environ.get("FADI_MODEL_DIR", ROOT / "models"))
CHECKIN_FILE = Path.home() / ".fadi_haddad_checkin.json"


def resolve_model(spec: str | None) -> Path:
    if spec and Path(spec).exists():
        return Path(spec)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if spec and spec.startswith(("http://", "https://")):
        dest = MODELS_DIR / spec.rstrip("/").split("/")[-1]
        if not dest.exists():
            print(f"Downloading {spec} -> {dest}")
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(spec, tmp, _progress)
            tmp.replace(dest)
            print()
        return dest
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download
    repo, fname = (spec.split(":", 1) if spec and ":" in spec else (DEFAULT_GGUF_REPO, DEFAULT_GGUF_FILE))
    print(f"Fetching {repo}/{fname} (cached after first run)…")
    return Path(hf_hub_download(repo, fname, local_dir=MODELS_DIR))


def _progress(blocks, bsize, total):
    if total > 0:
        pct = min(100, blocks * bsize * 100 / total)
        print(f"\r  {pct:5.1f}% of {total / 1e9:.2f} GB", end="", flush=True)


class LlamaCppBackend:
    def __init__(self, model_path: Path, n_ctx: int, threads: int | None, gpu_layers: int):
        try:
            from llama_cpp import Llama
        except ImportError:
            sys.exit("llama-cpp-python is not installed: pip install -r local_runner/requirements.txt")
        self.llm = Llama(model_path=str(model_path), n_ctx=n_ctx, n_threads=threads, n_gpu_layers=gpu_layers,
                         verbose=False)

    def stream(self, messages, max_tokens=900, temperature=0.4):
        for ch in self.llm.create_chat_completion(messages=messages, stream=True, max_tokens=max_tokens,
                                                  temperature=temperature, top_p=0.9, repeat_penalty=1.05):
            d = ch["choices"][0]["delta"].get("content")
            if d:
                yield d


class HTTPBackend:
    """Any OpenAI-compatible server: llama.cpp llama-server, Ollama (/v1), LM Studio, vLLM."""

    def __init__(self, base: str, model: str | None):
        self.base = base.rstrip("/")
        self.model = model or "local"

    def stream(self, messages, max_tokens=1200, temperature=0.4):
        import requests
        r = requests.post(f"{self.base}/v1/chat/completions", stream=True, timeout=600,
                          json={"model": self.model, "messages": messages, "stream": True,
                                "max_tokens": max_tokens, "temperature": temperature})
        r.raise_for_status()
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                d = json.loads(data)["choices"][0]["delta"].get("content")
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
            if d:
                yield d


def load_checkin() -> CheckIn:
    if CHECKIN_FILE.exists():
        try:
            return CheckIn(**json.loads(CHECKIN_FILE.read_text()))
        except (TypeError, json.JSONDecodeError):
            pass
    return CheckIn()


def prompt_checkin(c: CheckIn) -> CheckIn:
    def ask(label, cur, cast):
        v = input(f"  {label} [{'' if cur is None else cur}]: ").strip()
        if not v:
            return cur
        try:
            return cast(v)
        except ValueError:
            return cur
    print("Athlete check-in (enter to keep current value):")
    c.soreness = ask("Muscle soreness 0-10", c.soreness, int)
    c.fatigue = ask("Fatigue 0-10", c.fatigue, int)
    c.sleep_hours = ask("Sleep hours/night", c.sleep_hours, float)
    c.sleep_quality = ask("Sleep quality 0-10", c.sleep_quality, int)
    c.training_split = ask("Training split", c.training_split, str) or ""
    c.goal = ask("Goal", c.goal, str) or ""
    c.injury_notes = ask("Injury / pain notes", c.injury_notes, str) or ""
    CHECKIN_FILE.write_text(json.dumps({k: v for k, v in c.__dict__.items() if k != "extra"}))
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="GGUF path, URL (e.g. GitHub Release asset) or 'hf_repo:file.gguf'")
    ap.add_argument("--server", help="use an OpenAI-compatible server instead, e.g. http://localhost:8080")
    ap.add_argument("--server-model", default=None, help="model name for --server (needed for Ollama)")
    ap.add_argument("--data", type=Path, default=DATA_DIR, help="knowledge base directory (manifest.json)")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--gpu-layers", type=int, default=0, help="offload layers to GPU if llama.cpp was built with GPU")
    ap.add_argument("-k", type=int, default=6, help="passages to retrieve")
    ap.add_argument("-q", "--query", help="answer a single question and exit")
    ap.add_argument("--retrieval-only", action="store_true", help="show retrieved evidence without an LLM")
    ap.add_argument("--no-dense", action="store_true", help="lexical (FTS5) retrieval only, no embedding model")
    args = ap.parse_args()

    if not (args.data / "manifest.json").exists():
        sys.exit(f"No knowledge base at {args.data}. Build it first: python -m ingest.run_pipeline")
    from fadi_core.retrieval import Retriever
    embedder = None
    if not args.no_dense:
        from fadi_core.embed import Embedder
        embedder = Embedder()
    retriever = Retriever(args.data, embedder)
    persona = load_persona()
    m = retriever.vi.manifest
    print(f"Knowledge base: {m['counts']['chunks']:,} passages, {m['counts']['papers']:,} papers, "
          f"{m['counts']['exercises']} exercises (build {m['build_id']})")

    backend = None
    if not args.retrieval_only:
        backend = HTTPBackend(args.server, args.server_model) if args.server else \
            LlamaCppBackend(resolve_model(args.model), args.ctx, args.threads, args.gpu_layers)

    checkin = load_checkin()
    history: list[dict] = []
    last_hits: list[dict] = []

    def answer(q: str):
        nonlocal last_hits
        q = strip_pasted_greeting(q)
        prev = next((h["content"] for h in reversed(history) if h["role"] == "user"), "")
        query = f"{prev}\n{q}" if prev else q
        hits = retriever.search(query, k=args.k, demote_kinds=("exercise",) if is_symptom_message(query) else ())
        gate = domain_gate(q, retriever.last_top_similarity, in_conversation=bool(history))
        if not gate.allowed:
            print("\nFadi: " + persona["refusal"] + "\n")
            history.extend([{"role": "user", "content": q}, {"role": "assistant", "content": persona["refusal"]}])
            return
        last_hits = hits
        if backend is None:
            for i, h in enumerate(hits, 1):
                print(f"\n[{i}] {h['citation']}\n    {' '.join(h['text'].split()[:70])}…")
            print()
            return
        multi = is_multi_question(q)
        assess = not multi and needs_assessment(q, history, checkin)
        # assessment turns use no evidence block (as in training); sources are still listed below the answer
        msgs = build_messages(q, [] if assess else hits, history[-8:], checkin, assessment=assess, multi=multi)
        print("\nFadi: ", end="", flush=True)
        out = []
        for d in backend.stream(msgs, max_tokens=350 if assess else 1500 if multi else 900):
            out.append(d)
            print(d, end="", flush=True)
        print("\n")
        for i, h in enumerate(hits, 1):
            print(f"  [{i}] {h['citation']}")
        print()
        history.extend([{"role": "user", "content": q}, {"role": "assistant", "content": "".join(out)}])

    if args.query:
        answer(args.query)
        return
    print("\n" + persona["greeting"] + "\nCommands: /checkin /show /sources /reset /quit\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q == "/checkin":
            checkin = prompt_checkin(checkin)
            continue
        if q == "/show":
            print(checkin.render() or "(no check-in data)")
            continue
        if q == "/reset":
            history.clear()
            print("Conversation reset.")
            continue
        if q == "/sources":
            for i, h in enumerate(last_hits, 1):
                print(f"[{i}] {h['citation']} {h.get('url') or ''}")
            continue
        answer(q)


if __name__ == "__main__":
    main()
