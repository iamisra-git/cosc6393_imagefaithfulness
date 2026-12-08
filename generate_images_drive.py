"""
Generate images for all 800 prompts with FLUX (Cloudflare) and SDXL (Replicate),
saving to local folders. Safe to stop and re-run: anything already saved is skipped.

Setup (PowerShell, from your project folder):
    py -m pip install replicate pandas requests
    $env:REPLICATE_API_TOKEN   = "your_replicate_token"      # always needed (SDXL)

FLUX backend (choose one, default is cloudflare):
    $env:FLUX_BACKEND = "replicate"      # FLUX on Replicate, about $3 per 1,000 images, no daily cap
    -- or --
    $env:CLOUDFLARE_ACCOUNT_ID = "your_account_id"            # FLUX on Cloudflare Workers AI
    $env:CLOUDFLARE_API_TOKEN  = "your_workers_ai_token"      # (free tier stops after ~66 images/day)

Usage:
    py generate_images_drive.py --limit 20       # quick test on first 20 prompts
    py generate_images_drive.py                  # all 800 prompts
    py generate_images_drive.py --make-review    # blind human-review sheet

Reads:  data/prompts_800.csv
Saves:  images/flux/  and  images/sdxl/
"""
import argparse
import base64
import os
import random
import shutil
import time

import pandas as pd
import replicate
import requests

# ---------------------------------------------------------------- paths
BASE = "."
PROMPTS_CSV = f"{BASE}/data/prompts_800.csv"
IMG_DIR = f"{BASE}/images"

MODELS = {
    "flux": {"ext": "jpg"},
    "sdxl": {"ext": "png"},
}

SDXL_VERSION = "stability-ai/sdxl:7762fd07cf82c948538e41f63f77d685e02b063e37e496e96eefd46c929f9bdc"


FLUX_BACKEND = os.environ.get("FLUX_BACKEND", "cloudflare").lower()


def check_keys():
    needed = ["REPLICATE_API_TOKEN"]
    if FLUX_BACKEND == "cloudflare":
        needed += ["CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"]
    missing = [k for k in needed if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"Missing environment variables: {', '.join(missing)}")
    print("FLUX backend:", FLUX_BACKEND)


def img_path(model, pid):
    return f"{IMG_DIR}/{model}/{pid}.{MODELS[model]['ext']}"


# ---------------------------------------------------------------- generators
class QuotaExceeded(Exception):
    pass


def gen_flux(prompt):
    """Returns JPEG bytes. Raises QuotaExceeded when the Cloudflare daily free allowance is gone."""
    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{os.environ['CLOUDFLARE_ACCOUNT_ID']}"
        "/ai/run/@cf/black-forest-labs/flux-1-schnell"
    )
    headers = {"Authorization": f"Bearer {os.environ['CLOUDFLARE_API_TOKEN']}"}
    r = requests.post(url, headers=headers, json={"prompt": prompt, "steps": 4}, timeout=120)

    if r.status_code == 429 or "neurons" in r.text.lower() or "allocation" in r.text.lower():
        raise QuotaExceeded(r.text[:200])
    r.raise_for_status()

    data = r.json()
    b64 = data.get("result", {}).get("image") or data.get("image")
    if not b64:
        raise RuntimeError(f"No image in response: {str(data)[:200]}")
    return base64.b64decode(b64)


def gen_flux_replicate(prompt):
    """FLUX.1 schnell on Replicate. Returns JPEG bytes."""
    out = replicate.run(
        "black-forest-labs/flux-schnell",
        input={
            "prompt": prompt,
            "num_outputs": 1,
            "num_inference_steps": 4,
            "aspect_ratio": "1:1",
            "output_format": "jpg",
        },
    )
    item = out[0] if isinstance(out, (list, tuple)) else out
    if hasattr(item, "read"):
        return item.read()
    return requests.get(str(item), timeout=120).content


def gen_sdxl(prompt):
    """Returns PNG bytes."""
    out = replicate.run(
        SDXL_VERSION,
        input={
            "prompt": prompt,
            "width": 768,
            "height": 768,
            "num_inference_steps": 25,
            "num_outputs": 1,
            "refine": "no_refiner",
            "apply_watermark": False,
        },
    )
    item = out[0]
    if hasattr(item, "read"):
        return item.read()
    return requests.get(str(item), timeout=120).content


GENERATORS = {
    "flux": gen_flux_replicate if FLUX_BACKEND == "replicate" else gen_flux,
    "sdxl": gen_sdxl,
}


def with_retries(fn, prompt, tries=4):
    for attempt in range(tries):
        try:
            return fn(prompt)
        except QuotaExceeded:
            raise
        except Exception as e:
            if attempt == tries - 1:
                raise
            wait = 2 ** attempt + random.random()
            print(f"   retry in {wait:.1f}s ({e})")
            time.sleep(wait)


# ---------------------------------------------------------------- main loops
def generate(limit=None):
    check_keys()
    df = pd.read_csv(PROMPTS_CSV)
    total = len(df)
    if limit:
        df = df.head(limit)

    for m in MODELS:
        os.makedirs(f"{IMG_DIR}/{m}", exist_ok=True)

    #active = list(MODELS)
    active = ["flux"]
    failures = []

    for i, row in enumerate(df.itertuples(index=False), 1):
        pid, prompt = row.Prompt_ID, row.Prompt

        for name in list(active):
            path = img_path(name, pid)
            if os.path.exists(path):
                continue
            try:
                img = with_retries(GENERATORS[name], prompt)
                with open(path, "wb") as f:
                    f.write(img)
                print(f"[{i}/{len(df)}] {name} {pid} ok")
            except QuotaExceeded as e:
                print(f"!! {name}: daily quota hit, skipping it for this run. Re-run tomorrow. ({e})")
                active.remove(name)
            except Exception as e:
                print(f"!! {name} {pid} failed: {e}")
                failures.append((name, pid, str(e)))

        if not active:
            break

    if failures:
        pd.DataFrame(failures, columns=["model", "Prompt_ID", "error"]).to_csv(
            f"{BASE}/data/generation_failures.csv", index=False
        )
        print(f"{len(failures)} failures logged to data/generation_failures.csv (just re-run to retry)")

    for name in MODELS:
        n = len(os.listdir(f"{IMG_DIR}/{name}"))
        print(f"{name}: {n}/{total} images saved")


def make_review_sheet(n_prompts=200, seed=42):
    """
    Blind human-review sheet for a random subset of prompts (both models' images each).
    Copies images into review/ under neutral names (R0001.jpg...) so the model isn't obvious.
    review_key.csv maps review IDs back to prompt + model.
    """
    prompts = pd.read_csv(PROMPTS_CSV)
    both = [
        r.Prompt_ID for r in prompts.itertuples()
        if os.path.exists(img_path("flux", r.Prompt_ID)) and os.path.exists(img_path("sdxl", r.Prompt_ID))
    ]
    pool = prompts[prompts.Prompt_ID.isin(both)]
    subset = pool.sample(n=min(n_prompts, len(pool)), random_state=seed)

    rows = []
    for r in subset.itertuples():
        for m in MODELS:
            rows.append({"Prompt_ID": r.Prompt_ID, "Model": m, "Prompt": r.Prompt, "Src": img_path(m, r.Prompt_ID)})

    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "Review_ID", [f"R{i:04d}" for i in range(1, len(df) + 1)])

    os.makedirs(f"{BASE}/review", exist_ok=True)
    files = []
    for r in df.itertuples():
        dst = f"{BASE}/review/{r.Review_ID}.{os.path.splitext(r.Src)[1][1:]}"
        shutil.copyfile(r.Src, dst)
        files.append(os.path.basename(dst))
    df["Image_File"] = files

    df[["Review_ID", "Prompt_ID", "Model"]].to_csv(f"{BASE}/data/review_key.csv", index=False)
    sheet = df[["Review_ID", "Prompt", "Image_File"]].copy()
    sheet["Human_Rating"] = ""
    sheet.to_csv(f"{BASE}/data/human_review.csv", index=False)
    print(f"Review sheet: {len(sheet)} images from {len(subset)} prompts")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--make-review", action="store_true")
    ap.add_argument("--review-prompts", type=int, default=200)
    args = ap.parse_args()

    if args.make_review:
        make_review_sheet(args.review_prompts)
    else:
        generate(args.limit)
