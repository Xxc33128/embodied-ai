"""S4-2: merge LLM2Vec-mntp LoRA into local Llama-3-8B base -> full-model dir.

Output dir is a drop-in `base_model_name_or_path` for kimodo's vendored
LLM2Vec.from_pretrained (which applies bidirectional masking itself; weights here
are plain merged Llama + mntp LoRA -- mathematically identical to the HF full repo).

Run with the encoder venv (tf 5.8.1 / peft 0.21.2 / torch 2.6 cpu):
  /data/homebody-vlm-sonic-generative-20261104/.venv-encoder-01/bin/python /data/halo/ops/s4_merge_mntp.py
"""
import glob
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HUB = "/data/halo/hf-cache/hub"
BASE = glob.glob(f"{HUB}/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/*")[0]
ADAPTER = glob.glob(f"{HUB}/models--McGill-NLP--LLM2Vec-Meta-Llama-3-8B-Instruct-mntp/snapshots/*")[0]
OUT = "/data/halo/weights/llm2vec-mntp-full"

print(f"base   = {BASE}", flush=True)
print(f"adapter= {ADAPTER}", flush=True)

model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
print("base loaded", flush=True)
model = PeftModel.from_pretrained(model, ADAPTER)
print("adapter applied", flush=True)
model = model.merge_and_unload()
print("merged", flush=True)

os.makedirs(OUT, exist_ok=True)
model.save_pretrained(OUT)
AutoTokenizer.from_pretrained(BASE).save_pretrained(OUT)
print(f"saved -> {OUT}", flush=True)

# sanity: reload and confirm no peft remnants, correct dtype/size
del model
chk = AutoModelForCausalLM.from_pretrained(OUT, dtype=torch.bfloat16)
n = sum(p.numel() for p in chk.parameters())
print(f"reload ok, params={n/1e9:.2f}B", flush=True)
print("S4-2-DONE", flush=True)
