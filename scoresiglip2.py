"""
Score every generated image against its prompt with SigLIP 2.

Install (once):
    py -m pip install -U torch transformers pillow sentencepiece protobuf pandas
(If torch won't install on Python 3.14, make a venv with Python 3.12 or 3.13.)

Run:
    py score_siglip2.py

Reads:  data/prompts_800.csv, images/flux/*.jpg, images/sdxl/*.png
Writes: data/scores_siglip2.csv  (resume-safe, re-run to add new images)

Columns:
  siglip2_cos      cosine similarity between image and text embeddings (main score)
  siglip2_prob     sigmoid match probability the model itself would output
  prompt_truncated True if the prompt is over 64 tokens (SigLIP 2's text limit)
"""
import os

import pandas as pd
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

# Swap for "google/siglip2-base-patch16-224" if the so400m model is too slow on your CPU
MODEL_ID = "google/siglip2-so400m-patch14-384"
PROMPTS = "data/prompts_800.csv"
OUT = "data/scores_siglip2.csv"
MODELS = {"flux": "jpg", "sdxl": "png"}
BATCH = 16
MAX_LEN = 64

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
proc = AutoProcessor.from_pretrained(MODEL_ID)

prompts = pd.read_csv(PROMPTS)

done = set()
if os.path.exists(OUT):
    old = pd.read_csv(OUT)
    done = set(zip(old.Prompt_ID, old.Model))

# build the work list
todo = []
for r in prompts.itertuples():
    for m, ext in MODELS.items():
        path = f"images/{m}/{r.Prompt_ID}.{ext}"
        if os.path.exists(path) and (r.Prompt_ID, m) not in done:
            todo.append((r.Prompt_ID, m, path, r.Prompt))
print(f"{len(todo)} images to score")


def score_batch(batch):
    images = [Image.open(p).convert("RGB") for _, _, p, _ in batch]
    # SigLIP 2 was trained on lowercase text with padding to 64 tokens
    texts = [t.lower() for _, _, _, t in batch]
    inputs = proc(
        text=texts, images=images, padding="max_length", max_length=MAX_LEN,
        truncation=True, return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        out = model(**inputs)
        img = out.image_embeds
        txt = out.text_embeds
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        cos = (img * txt).sum(-1)
        prob = torch.sigmoid(cos * model.logit_scale.exp() + model.logit_bias)
    rows = []
    for (pid, m, _, t), c, p in zip(batch, cos.tolist(), prob.tolist()):
        n_tokens = len(proc.tokenizer(t.lower()).input_ids)
        rows.append({
            "Prompt_ID": pid, "Model": m, "siglip2_cos": c, "siglip2_prob": p,
            "prompt_truncated": n_tokens > MAX_LEN,
        })
    return rows


for i in range(0, len(todo), BATCH):
    rows = score_batch(todo[i : i + BATCH])
    pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    print(f"scored {min(i + BATCH, len(todo))}/{len(todo)}")

print("Done ->", OUT)
