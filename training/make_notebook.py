"""Generate training/notebooks/train_fadi_haddad_kaggle.ipynb (Kaggle, 2x NVIDIA T4, QLoRA).

Run:  python training/make_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "notebooks" / "train_fadi_haddad_kaggle.ipynb"


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


CELLS = [
    md("""
# Fadi Haddad AI Assistant: QLoRA fine-tuning on Kaggle (2x T4)

This notebook fine-tunes a compact open model on `fadi_haddad_sft.jsonl` (built by `python training/build_sft.py`) and exports:

* **GGUF Q4_K_M** for `local_runner/run_local.py`, llama.cpp and Ollama
* **WebLLM / MLC (q4f16_1)** weights for the GitHub Pages app (reusing WebLLM's prebuilt WebGPU kernels for the same architecture)

**Setup (once):**
1. Upload `training/data/` (`fadi_haddad_sft_part*.jsonl`, `fadi_haddad_sft_val.jsonl`) as a Kaggle Dataset, e.g. `fadi-haddad-sft`, and add it to this notebook.
2. *Settings → Accelerator → GPU T4 x2*, *Internet → On*.
3. Optional *Add-ons → Secrets*: `HF_TOKEN` (needed for gated Llama models and for pushing the MLC weights to the Hub), `GITHUB_TOKEN` + `GITHUB_REPO` (`owner/repo`) to attach the exports to a GitHub Release.

**Surviving the 12 h limit:** a checkpoint is written every 30 minutes and training stops cleanly before `MAX_HOURS`. Use *Save Version → Save & Run All (Commit)* so `/kaggle/working` is kept as output. To continue, add that notebook version's output as an input: the resume cell copies the latest `checkpoint-*` and training continues from it.
"""),
    code("""
%%capture
!pip install -q -U "transformers>=4.46,<5" "peft>=0.13" "accelerate>=1.0" "bitsandbytes>=0.44" "datasets>=3.0" sentencepiece
"""),
    code("""
import os, glob, json, math, time, shutil, subprocess
import torch

# ---------------- configuration ----------------
BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"        # alternatives: "Qwen/Qwen3-4B", "meta-llama/Llama-3.2-3B-Instruct" (needs HF_TOKEN)
MLC_BASE_MODEL_ID = "Qwen2.5-3B-Instruct-q4f16_1-MLC"   # WebLLM prebuilt model whose WebGPU library the fine-tune reuses
MLC_CONV_TEMPLATE = "qwen2"                     # "llama-3_1" for Llama 3.2, "qwen3" for Qwen3
RUN_NAME = "fadi-haddad-3b-v2"
OUTPUT_DIR = "/kaggle/working/fadi-out"
MAX_SEQ_LEN = 2048
EPOCHS = 1               # v1 used 2 epochs at 2e-4 and memorised templates (train loss 0.007)
LR = 1e-4
PER_DEVICE_BATCH = 2
GRAD_ACCUM = 8
LORA_R, LORA_ALPHA, LORA_DROPOUT = 32, 64, 0.05
CHECKPOINT_EVERY_MIN = 30
MAX_HOURS = 10.5          # leave time for merge + GGUF + MLC export inside the 12 h session
SKIP_TRAINING = False     # set True to only export from an existing adapter

print(torch.__version__, torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
START = time.time()
"""),
    code("""
# ---------------- secrets (optional) ----------------
HF_TOKEN = GITHUB_TOKEN = GITHUB_REPO = None
try:
    from kaggle_secrets import UserSecretsClient
    s = UserSecretsClient()
    for name in ("HF_TOKEN", "GITHUB_TOKEN", "GITHUB_REPO"):
        try:
            globals()[name] = s.get_secret(name)
        except Exception:
            pass
except ImportError:
    pass
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
print("HF token:", bool(HF_TOKEN), "| GitHub release upload:", bool(GITHUB_TOKEN and GITHUB_REPO))
"""),
    code("""
# ---------------- locate dataset + resume checkpoint ----------------
def find(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    return hits[0] if hits else None

TRAIN_FILES = sorted(glob.glob("/kaggle/input/**/fadi_haddad_sft_part*.jsonl", recursive=True)) or \
    sorted(glob.glob("/kaggle/input/**/fadi_haddad_sft.jsonl", recursive=True))
TRAIN_FILE = TRAIN_FILES[0]
VAL_FILE = find("fadi_haddad_sft_val.jsonl")
print("train:", TRAIN_FILES, "| val:", VAL_FILE)

os.makedirs(OUTPUT_DIR, exist_ok=True)
prev = sorted(glob.glob("/kaggle/input/**/fadi-out/checkpoint-*", recursive=True),
              key=lambda p: int(p.rsplit("-", 1)[-1]))
if prev and not glob.glob(f"{OUTPUT_DIR}/checkpoint-*"):
    dst = os.path.join(OUTPUT_DIR, os.path.basename(prev[-1]))
    shutil.copytree(prev[-1], dst)
    print("Restored checkpoint from previous session:", dst)
"""),
    code("""
# ---------------- tokenizer + chat-formatted, assistant-only labels ----------------
from datasets import load_dataset
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(BASE_MODEL, token=HF_TOKEN)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"

def ct(msgs, **kw):
    out = tok.apply_chat_template(msgs, tokenize=True, **kw)
    return out["input_ids"] if hasattr(out, "keys") else out

def encode(example):
    msgs = example["messages"]
    ids = ct(msgs)
    labels = [-100] * len(ids)
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        start = len(ct(msgs[:i], add_generation_prompt=True))
        end = len(ct(msgs[: i + 1]))
        labels[start:end] = ids[start:end]
    ids, labels = ids[:MAX_SEQ_LEN], labels[:MAX_SEQ_LEN]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}

files = {"train": TRAIN_FILES}
if VAL_FILE:
    files["validation"] = VAL_FILE
raw = load_dataset("json", data_files=files)
cols = raw["train"].column_names
ds = raw.map(encode, remove_columns=cols, num_proc=4)
ds = ds.filter(lambda x: any(l != -100 for l in x["labels"]))
print(ds)
print("max len:", max(len(x) for x in ds["train"]["input_ids"]))
"""),
    code("""
# ---------------- 4-bit base model + LoRA (QLoRA) ----------------
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)   # T4 has no bf16
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto",
                                             torch_dtype=torch.float16, token=HF_TOKEN,
                                             attn_implementation="sdpa")
model.config.use_cache = False
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lora = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none", task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
model.print_trainable_parameters()
"""),
    code("""
# ---------------- trainer with time-based checkpoints ----------------
from transformers import Trainer, TrainingArguments, TrainerCallback, DataCollatorForSeq2Seq
from transformers.trainer_utils import get_last_checkpoint

class TimeCheckpoint(TrainerCallback):
    \"\"\"Save every CHECKPOINT_EVERY_MIN minutes and stop cleanly before the Kaggle session limit.\"\"\"
    def __init__(self, every_min, max_hours):
        self.every, self.deadline, self.last = every_min * 60, START + max_hours * 3600, time.time()
    def on_step_end(self, args, state, control, **kw):
        now = time.time()
        if now - self.last >= self.every:
            control.should_save = True
            self.last = now
            print(f"[{(now - START) / 3600:.2f} h] time-based checkpoint at step {state.global_step}")
        if now >= self.deadline:
            control.should_save = True
            control.should_training_stop = True
            print("Approaching session limit: saving and stopping. Commit this version and resume in a new session.")
        return control

args = TrainingArguments(
    output_dir=OUTPUT_DIR, run_name=RUN_NAME, num_train_epochs=EPOCHS, learning_rate=LR,
    per_device_train_batch_size=PER_DEVICE_BATCH, per_device_eval_batch_size=PER_DEVICE_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM, lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.0,
    fp16=True, logging_steps=10, save_strategy="steps", save_steps=10**9,   # saving is driven by TimeCheckpoint
    save_total_limit=2, eval_strategy="steps" if VAL_FILE else "no", eval_steps=200,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    optim="paged_adamw_8bit", group_by_length=True, report_to="none", dataloader_num_workers=2,
    ddp_find_unused_parameters=False,
)
trainer = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds.get("validation"),
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8),
                  callbacks=[TimeCheckpoint(CHECKPOINT_EVERY_MIN, MAX_HOURS)])
if not SKIP_TRAINING:
    last = get_last_checkpoint(OUTPUT_DIR)
    print("resuming from", last)
    trainer.train(resume_from_checkpoint=last)
    trainer.save_model(f"{OUTPUT_DIR}/adapter")
    tok.save_pretrained(f"{OUTPUT_DIR}/adapter")
    if VAL_FILE:
        print(trainer.evaluate())
"""),
    code("""
# ---------------- quick behavioural check ----------------
import sys
model.eval(); model.config.use_cache = True
SYSTEM = json.loads(open(TRAIN_FILE).readline())["messages"][0]["content"].split("\\n\\nCONTEXT")[0]
for q in ["My knees hurt after squats. What should I do?", "Write me a Python web scraper."]:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    x = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        y = model.generate(x, max_new_tokens=300, do_sample=False)
    print("Q:", q, "\\nA:", tok.decode(y[0, x.shape[1]:], skip_special_tokens=True), "\\n" + "-" * 80)
"""),
    code("""
# ---------------- merge LoRA into fp16 base ----------------
import gc
from peft import PeftModel
del model, trainer; gc.collect(); torch.cuda.empty_cache()
MERGED = "/kaggle/working/merged"
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16, device_map="cpu", token=HF_TOKEN)
merged = PeftModel.from_pretrained(base, f"{OUTPUT_DIR}/adapter").merge_and_unload()
merged.save_pretrained(MERGED, safe_serialization=True, max_shard_size="2GB")
tok.save_pretrained(MERGED)
del base, merged; gc.collect()
print(os.listdir(MERGED))
"""),
    code("""
# ---------------- export GGUF (Q4_K_M) with llama.cpp ----------------
EXPORT = "/kaggle/working/export"; os.makedirs(EXPORT, exist_ok=True)
GGUF_F16 = f"/kaggle/working/{RUN_NAME}-f16.gguf"
GGUF_Q4 = f"{EXPORT}/{RUN_NAME}-Q4_K_M.gguf"
!git clone --depth 1 https://github.com/ggml-org/llama.cpp /kaggle/working/llama.cpp
!pip install -q -r /kaggle/working/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
!python /kaggle/working/llama.cpp/convert_hf_to_gguf.py {MERGED} --outtype f16 --outfile {GGUF_F16}
!cmake -S /kaggle/working/llama.cpp -B /kaggle/working/llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF > /dev/null
!cmake --build /kaggle/working/llama.cpp/build --target llama-quantize -j 4 > /dev/null
!/kaggle/working/llama.cpp/build/bin/llama-quantize {GGUF_F16} {GGUF_Q4} Q4_K_M
!rm -f {GGUF_F16}
!ls -lh {EXPORT}
"""),
    code("""
# ---------------- export WebLLM / MLC (q4f16_1) ----------------
# Weights only: the browser reuses WebLLM's prebuilt WebGPU library for MLC_BASE_MODEL_ID (same architecture + quantisation).
MLC_DIR = f"{EXPORT}/{RUN_NAME}-q4f16_1-MLC"
# Wheel names change over time: try CUDA builds, then the CPU build (enough for weight conversion + config).
import importlib, subprocess, sys
for pkgs in (["mlc-llm-nightly-cu123", "mlc-ai-nightly-cu123"], ["mlc-llm-nightly-cu122", "mlc-ai-nightly-cu122"],
             ["mlc-llm-nightly-cpu", "mlc-ai-nightly-cpu"]):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--pre", "-U", "-f", "https://mlc.ai/wheels", *pkgs],
                       capture_output=True, text=True)
    if r.returncode == 0 and subprocess.run([sys.executable, "-c", "import mlc_llm"], capture_output=True).returncode == 0:
        print("installed", pkgs); break
    print("failed", pkgs, r.stderr[-500:])
else:
    raise RuntimeError("Could not install mlc-llm; see errors above")
def run(cmd):
    print("$", " ".join(cmd)); r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    if r.returncode: raise RuntimeError(f"command failed: {cmd[:3]}")
run([sys.executable, "-m", "mlc_llm", "convert_weight", MERGED, "--quantization", "q4f16_1", "--device", "cpu", "-o", MLC_DIR])
run([sys.executable, "-m", "mlc_llm", "gen_config", MERGED, "--quantization", "q4f16_1", "--conv-template", MLC_CONV_TEMPLATE,
     "--context-window-size", "4096", "--prefill-chunk-size", "1024", "-o", MLC_DIR])
shards = [f for f in os.listdir(MLC_DIR) if f.startswith("params_shard")]
assert shards and os.path.exists(f"{MLC_DIR}/mlc-chat-config.json"), f"MLC export incomplete: {os.listdir(MLC_DIR)}"
print(len(shards), "weight shards")
!cd {EXPORT} && tar -cf {RUN_NAME}-q4f16_1-MLC.tar {RUN_NAME}-q4f16_1-MLC && ls -lh
"""),
    code("""
# ---------------- publish (optional) ----------------
# 1) Hugging Face Hub: CORS-enabled hosting the browser app can stream directly.
if HF_TOKEN:
    from huggingface_hub import HfApi
    api = HfApi(token=HF_TOKEN)
    user = api.whoami()["name"]
    repo = f"{user}/{RUN_NAME}-q4f16_1-MLC"
    api.create_repo(repo, exist_ok=True)
    api.upload_folder(folder_path=MLC_DIR, repo_id=repo)
    print("WebLLM weights URL for the web app's 'Custom fine-tuned weights':", f"https://huggingface.co/{repo}")
    print("Base architecture to select:", MLC_BASE_MODEL_ID)

# 2) GitHub Release: GGUF + MLC archive (assets must be < 2 GB each).
if GITHUB_TOKEN and GITHUB_REPO:
    import requests
    H = {"Authorization": f"Bearer {GITHUB_TOKEN}", "Accept": "application/vnd.github+json"}
    tag = f"model-{time.strftime('%Y%m%d-%H%M')}"
    r = requests.post(f"https://api.github.com/repos/{GITHUB_REPO}/releases", headers=H,
                      json={"tag_name": tag, "name": f"Fadi Haddad model {tag}",
                            "body": f"Fine-tuned from {BASE_MODEL} with QLoRA. GGUF Q4_K_M for local_runner; MLC q4f16_1 for WebLLM (base library: {MLC_BASE_MODEL_ID})."})
    r.raise_for_status(); rel = r.json()
    for path in [GGUF_Q4, f"{EXPORT}/{RUN_NAME}-q4f16_1-MLC.tar"]:
        size = os.path.getsize(path)
        assert size < 2 * 1024**3, f"{path} exceeds GitHub's 2 GB asset limit"
        with open(path, "rb") as f:
            u = requests.post(rel["upload_url"].split("{")[0], params={"name": os.path.basename(path)},
                              headers={**H, "Content-Type": "application/octet-stream"}, data=f)
        u.raise_for_status(); print("uploaded", u.json()["browser_download_url"])
    print("Run locally: python local_runner/run_local.py --model", u.json()["browser_download_url"].replace("-q4f16_1-MLC.tar", "-Q4_K_M.gguf"))
print(f"Total time {(time.time() - START) / 3600:.2f} h")
"""),
]


def main():
    nb = {"cells": CELLS, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
        "nbformat": 4, "nbformat_minor": 5}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
