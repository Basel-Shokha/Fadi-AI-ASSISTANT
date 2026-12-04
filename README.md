# Fadi Haddad AI Assistant

An open-source, PhD-level **sports scientist, exercise physiologist, biomechanics coach and sports analyst** that runs entirely on your own machine or in your browser. There's no backend server and nothing to pay for: it's hosted on GitHub + GitHub Pages.

* **Assesses before it prescribes.** For pain, fatigue or recovery problems it asks targeted diagnostic questions first: tendon vs. muscle belly, onset, load changes, sleep, nutrition, range of motion and red flags.
* **Explains mechanisms.** It covers mechanical tension vs. metabolic stress, motor-unit recruitment, energy systems, tendon load, CNS fatigue, joint angles and moment arms.
* **Grounds answers in evidence.** Hybrid retrieval (SQLite FTS5 + dense vectors) over peer-reviewed open-access papers, an exercise and muscle database, an anatomy textbook, sports rules and match statistics, with inline `[n]` citations.
* **Stays in its lane.** A strict domain lockout politely refuses anything that isn't sports, training, anatomy or human performance.
* **Adapts to you.** The *Athlete Condition Check-In* (soreness, fatigue, sleep, split, goal, injury notes) is injected into every answer.

```
┌────────────── ingest/ (Python ETL, resumable) ──────────────┐
│ free-exercise-db · Europe PMC OA · OpenStax A&P · Wikipedia │
│ StatsBomb open data                                          │
└──────────────┬───────────────────────────────────────────────┘
               ▼ dedupe → chunk → embed (bge-small, ONNX)
┌──────── web/public/data/ (committed, every file < 90 MB) ────┐
│ fadi_sports_core.db (SQLite + FTS5) · knowledge_shard_NNN.bin │
│ manifest.json                                                 │
└──────┬───────────────────────────┬────────────────────────────┘
       ▼                           ▼
 web/ (GitHub Pages)          local_runner/ (offline CLI)
 SQLite-WASM + transformers.js     sqlite3 + onnxruntime
 WebLLM (WebGPU) or localhost      llama-cpp-python (GGUF)
       ▲
 training/ → fadi_haddad_sft.jsonl → Kaggle QLoRA → GGUF + MLC → GitHub Release / HF Hub
```

## Repository layout

| Path | What it is |
|---|---|
| `shared/persona.json` | System prompt, refusal text and domain vocabulary, shared by Python and JS |
| `fadi_core/` | Shared Python core: text cleaning/dedup/chunking, ONNX embedder, sharded vector index, hybrid retriever, domain gate, prompt builder |
| `ingest/` | Resumable ETL. `python -m ingest.run_pipeline` |
| `database/build_db.py` | Builds `fadi_sports_core.db` (FTS5), the int8 vector shards and `manifest.json` |
| `web/` | Static Vite app for GitHub Pages |
| `local_runner/` | `run_local.py`: offline RAG chat on a laptop CPU |
| `training/` | SFT dataset builder, curated clinical scenarios, Kaggle notebook generator + notebook |
| `tools/bundle_release.py` | Packs the full multi-GB archive into GitHub-Release-sized parts |
| `.github/workflows/` | `deploy-pages.yml` (auto deploy) and `update-knowledge.yml` (manual data refresh) |

## Data sources and licences

| Source | Content | Licence |
|---|---|---|
| [yuhonas/free-exercise-db](https://github.com/yuhonas/free-exercise-db) | ~870 exercises: muscles, equipment, mechanics, cues, with derived movement pattern, joint actions and programming | Unlicense (public domain) |
| [Europe PMC REST API](https://europepmc.org/RestfulWebService) | Open-access abstracts across 73 sports-science topics (31k papers), plus Introduction/Discussion/Conclusion sections from the full text | Per-article OA licence (stored in `papers.license`) |
| [OpenStax Anatomy & Physiology 2e](https://openstax.org/details/books/anatomy-and-physiology-2e) (CNXML from GitHub) | Muscle, bone, joint, nervous, cardiovascular, respiratory and metabolism chapters | **CC BY-NC-SA 4.0** (OpenStax, Rice University) |
| Wikipedia (MediaWiki) | Rules, tactics and history for football, basketball, combat sports, track & field, strength sports and more, plus sports-science reference articles | CC BY-SA 4.0 |
| [USDA FoodData Central](https://fdc.nal.usda.gov/) SR Legacy | 7,793 foods with full nutrient profiles + 'richest sources' rankings | Public domain |
| [120 years of Olympic history](https://github.com/rfordatascience/tidytuesday/tree/master/data/2021/2021-07-27) | 271k athlete entries 1896-2016: gold medallists per event, medal tables, athlete body profiles per sport/event | CC0 |
| [StatsBomb Open Data](https://github.com/statsbomb/open-data) | Results from all open competitions; World Cup 2022 and Euro 2024 event data aggregated into team xG, shots, passing and pressing | StatsBomb open-data user agreement (attribution required) |

> **Note.** The OpenStax A&P book is CC BY-**NC**-SA. If you use this project commercially, drop that stage with `--stages exercises,europepmc,wikipedia,statsbomb`.

---

## 1. Build the sports knowledge base

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python -m ingest.run_pipeline          # fetch all sources → build DB → embed → shard
python -m pytest                        # optional: run the test suite
```

The pipeline is **resumable**. Every HTTP response is cached in `data/raw/`, each source writes `data/staging/*.jsonl`, Europe PMC keeps a cursor per topic in `data/state/`, and embeddings are cached by content hash in `data/cache/`. If a run is interrupted, re-run the same command and it continues where it stopped.

Useful options:

```bash
python -m ingest.run_pipeline --papers-per-topic 400 --fulltext 1500   # bigger literature pull
python -m ingest.run_pipeline --stages wikipedia --force wikipedia      # refresh one source
python -m ingest.run_pipeline --no-build                                # fetch only
python -m database.build_db                                             # rebuild DB/shards from staging
```

**Compact storage.** The database (passages stored once per document, metadata normalised) and vectors are gzip-compressed (`.fgz`: a name static servers don't auto-decode); the first visit downloads ~95 MB for ~129k passages (from ~293 MB uncompressed); `python tools/verify_kb.py --ref <--no-compress build>` proves the compressed files decode byte-identically. **The GitHub size rule is enforced automatically.** Vector shards are cut at 90 MB (`knowledge_shard_001.bin`, `_002`, …). If the SQLite file grows past 90 MB it is split into `fadi_sports_core.db.fgz.part001…`. `manifest.json` lists every file with its SHA-256, and the browser and local runner reassemble the parts transparently.

To archive everything (raw cache, staging, embeddings, multiple GB) as a GitHub Release:

```bash
python tools/bundle_release.py                                          # → release/*.tar.gz.partNNN (< 2 GB each)
GITHUB_TOKEN=... python tools/bundle_release.py --upload --repo you/fadi-ai-assistant
python tools/bundle_release.py --restore release/                       # reassemble on another machine
```

## 2. Publish on GitHub Pages (2 clicks)

1. Push the repository to GitHub, including `web/public/data/` (the knowledge base is committed).
2. On GitHub, open **Settings → Pages → Build and deployment → Source: GitHub Actions**.

That's it. `.github/workflows/deploy-pages.yml` runs the JS tests, builds `web/` and deploys it on every push to `main`. Your assistant will be live at `https://<user>.github.io/<repo>/`.

To refresh the data from GitHub itself, go to **Actions → Update knowledge base → Run workflow**. It re-runs ingestion, rebuilds the shards and SFT data, checks that no file is over 90 MB, and commits the result. That push redeploys Pages.

### Using the web app

Open the page and chat. That's all. The page shows only the conversation; **our own fine-tuned model (Fadi Haddad 3B) starts loading automatically** and runs on the visitor's **CPU** with llama.cpp compiled to WebAssembly (`wllama`, multi-threaded via `public/coi-serviceworker.js`), so the graphics card and display are left alone. The first visit downloads ~1.9 GB into the browser's private disk storage (OPFS); later visits load in seconds. `?engine=gpu` switches to WebGPU (WebLLM), which is faster but loads the graphics card. Messages typed while it loads are answered as soon as it is ready. Answers are grounded in the in-browser knowledge base and list their sources.

* **Where the model lives:** the `model-weights` branch of this repo: `fadi-v1-cpu/` (GGUF Q4_K_M as gguf-split files; the 255 MB embedding file is byte-chunked, see `parts.json`) for the CPU engine, and `fadi-v1/` (WebLLM q4f16_1), served by raw.githubusercontent.com. GitHub rejects files over 100 MB, so the 155 MB embedding shard is split in two (`split.json`) and `web/src/llm-worker.js` re-joins it while downloading. Model settings: `web/src/model-config.js`.
* **Browser format conversion:** `python training/convert_mlc.py <merged_hf_model> <out_dir>` (pure numpy q4f16_1; reproduces the official WebLLM Qwen2.5-3B weights byte-for-byte when run on the base model).
* **Engine selection (automatic, nothing to click):** the page probes the graphics chip. Discrete GPUs (NVIDIA/AMD/Apple) with 16-bit shader support get the model's layers offloaded to WebGPU through wllama while the rest stays on the CPU; Intel integrated graphics stay CPU-only by default (full GPU use made such a PC glitch); a GPU load failure silently falls back to CPU-only and is remembered. Hidden test switches: `?gpu_layers=N` (e.g. `6` on Intel), `?engine=cpu`, `?threads=N`, `?engine=gpu` (WebLLM full GPU).
* **Faster answers on CPU:** the fixed instructions are processed once right after loading and reused for every question (prompt cache, one llama.cpp slot); assessment turns send no evidence block; the bubble shows "Fadi is reading the evidence… x%" while the prompt is processed; thread count ≈ physical cores.
* **Conversation rules:** several numbered questions are answered in order (with evidence looked up per question); a first pain/fatigue message gets "restate what you said, likely cause, one safe change, then only 2-3 missing questions"; recent results the model has no source for are declined honestly; a pasted copy of Fadi's greeting is ignored; invented "(I can see from your profile…)" lines are removed.
* **Models:** Fadi Haddad 3B v1 (default; ~1.9 GB) and Fadi Haddad 1.5B v1 (`?model=1.5b`; ~1 GB, ~1.5-2x faster on CPU but noticeably weaker in our evaluation, so not the default). Each is cached in its own browser folder, so switching never re-downloads. The 1.5B was trained on the improved v3 data and is served with the v3 prompt set (`persona.prompt_sets.v3`).
* **Hidden developer option:** `?server=http://localhost:1234` uses our GGUF model served by LM Studio / llama.cpp instead of the in-browser engine. Timings of each answer are in `window.__fadiStats`.

Development: `cd web && npm install && npm run dev`.

## 3. Run fully offline on a laptop CPU

```bash
./local_runner/run_local.sh            # creates .venv, installs deps, builds KB if missing, starts chat
# or
pip install -r local_runner/requirements.txt
python local_runner/run_local.py                                   # downloads Qwen2.5-3B-Instruct Q4_K_M once
python local_runner/run_local.py --model path/or/URL/to/fadi-haddad-3b-Q4_K_M.gguf
python local_runner/run_local.py --server http://localhost:8080    # use a running llama.cpp/Ollama server
python local_runner/run_local.py --retrieval-only -q "eccentric training for patellar tendinopathy"
```

Chat commands: `/checkin` (log soreness, fatigue, sleep, split, goal, injuries; saved to `~/.fadi_haddad_checkin.json`), `/show`, `/sources`, `/reset`, `/quit`.

## 4. Fine-tune your own Fadi Haddad model on Kaggle (free 2x T4)

1. Build the dataset:
   ```bash
   python training/build_sft.py --max-papers 12000   # most-cited papers; keeps one Kaggle run under 12 h. → training/data/fadi_haddad_sft_part*.jsonl (+ _val.jsonl, dataset_stats.json)
   ```
   It contains exercise biomechanics breakdowns, muscle-group anatomy, literature-grounded Q&A with `[n]` citations (in the same CONTEXT format the app uses at inference), multi-turn **assess-then-prescribe** dialogues across several check-in states, physiology concept explanations, and strict domain-refusal examples (including refusals mid-conversation).
2. On Kaggle, create a **Dataset** from `training/data/`.
3. Import `training/notebooks/train_fadi_haddad_kaggle.ipynb` (regenerate it with `python training/make_notebook.py`) and add the dataset. Set **Accelerator → GPU T4 x2** and turn **Internet** on.
4. Optionally add Kaggle **Secrets**: `HF_TOKEN`, `GITHUB_TOKEN` and `GITHUB_REPO` (`owner/repo`).
5. **Save Version → Save & Run All.**

The notebook does the following:
* QLoRA training (4-bit NF4 + LoRA r=32 on all projection layers, fp16 for T4), with loss on assistant tokens only. Default base model: `Qwen/Qwen2.5-3B-Instruct`; `Qwen/Qwen3-4B` and `meta-llama/Llama-3.2-3B-Instruct` are one-line switches.
* A checkpoint **every 30 minutes**, and a clean stop before the 12 h limit. To resume, add the previous version's output as an input and run again; it continues from the last `checkpoint-*`.
* Merges the adapter and exports **GGUF Q4_K_M** (llama.cpp) and **MLC q4f16_1** (WebLLM).
* Publishes the results:
  * The GGUF file and an MLC tarball go to a **GitHub Release**. Use them with `run_local.py --model <release URL>`.
  * The MLC weights go to the **Hugging Face Hub**. Paste that URL into the web app's *Custom fine-tuned weights*. This step is needed because GitHub Release downloads don't send CORS headers, so browsers can't stream weights from Releases directly, while the Hub can.

## Design notes

* **Assessment mode.** When the athlete's first message describes a symptom ("my knees hurt…", "I'm exhausted…"), the app and the local runner add an explicit instruction to ask complaint-specific diagnostic questions and stop. This enforces the assess-before-prescribe behaviour even on small untuned models. The fine-tuning set teaches it natively.
* **Domain lockout runs twice.** A deterministic gate (sports vs. off-topic vocabulary, conversation context, semantic similarity to the knowledge base) refuses off-topic requests before any model call. The system prompt and the refusal training examples back it up. Python and JS share the same fixtures (`tests/fixtures/`), so both implementations behave identically.
* **SQLite in the browser uses the official SQLite WASM build** (`@sqlite.org/sqlite-wasm`) rather than `sql.js`, because the stock `sql.js` build ships without FTS5. The same `.db` file serves Python (`sqlite3`) and the browser.
* **Same embedding space everywhere.** Document vectors are computed offline with the exact quantised ONNX file (`Xenova/bge-small-en-v1.5`, CLS pooling, normalised) that transformers.js loads in the browser for queries. Vectors are stored as int8 (384 bytes per passage).

## Testing

```bash
python -m pytest            # chunking, dedup, domain gate, shards, DB build, retrieval, SFT, release bundling
cd web && npm test          # retrieval math, domain gate parity with Python, prompt building, markdown safety, SSE parsing
cd web && npm run build     # production build
```

## Safety

The assistant gives educational guidance, not medical diagnosis. It's instructed to flag red-flag symptoms and refer the user to a physician or physiotherapist.
