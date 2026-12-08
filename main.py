"""
main.py: prepare the prompts (clean, balance, sample 800, chart them).

This file does NOT generate images. Use generate_images_drive.py for that.

The sampling logic is identical to your original code (random_state=42, same order),
so every prompt keeps the same Prompt_ID as before.

Safety check: if data/prompts_800.csv already exists and this run would produce a DIFFERENT
set of prompts or IDs, it will NOT overwrite it (that would pair your existing images with
the wrong prompts). It writes data/prompts_800_NEW.csv and warns you instead.

Run:  py main.py
Needs: data/PartiPrompts.tsv
Install once: py -m pip install pandas matplotlib
"""
import csv
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")  # save charts to files, never open windows (nothing can freeze a long run)

os.makedirs("data", exist_ok=True)
os.makedirs("figures", exist_ok=True)

SAMPLE_SIZE = 800
OUT = "data/prompts_800.csv"

# ------------------------------------------------------------------ load
df = pd.read_csv("data/PartiPrompts.tsv", sep="\t", quoting=csv.QUOTE_NONE)

print(df.head())
print("Total prompts:", len(df))
print("Columns:", df.columns.tolist())

# ------------------------------------------------------------------ clean
df = df.dropna(subset=["Prompt"]).copy()            # remove rows with missing prompts
df["Prompt"] = df["Prompt"].str.strip()             # remove extra spaces at the ends
df = df[df["Prompt"] != ""]                         # remove empty prompts
df = df.drop_duplicates(subset=["Prompt"])          # remove duplicates

df["Challenge"] = df["Challenge"].fillna("Unspecified")
df["Category"] = df["Category"].fillna("Unspecified")

print("\nOriginal challenge distribution:")
print(df["Challenge"].value_counts())

if len(df) < SAMPLE_SIZE:
    raise ValueError(f"Not enough unique prompts to select {SAMPLE_SIZE}.")

# ------------------------------------------------------------------ balanced sampling
# shuffle the prompts inside each challenge group
groups = {
    name: group.sample(frac=1, random_state=42)
    for name, group in df.groupby("Challenge")
}

# hand out the 800 slots one at a time to each challenge in turn (as equal as possible)
quotas = {name: 0 for name in groups}
remaining = SAMPLE_SIZE
while remaining > 0:
    for name in groups:
        if remaining == 0:
            break
        if quotas[name] < len(groups[name]):
            quotas[name] += 1
            remaining -= 1

selected = pd.concat([groups[name].iloc[: quotas[name]] for name in groups])
selected = selected.sample(frac=1, random_state=42).reset_index(drop=True)
selected.insert(0, "Prompt_ID", [f"P{i:04d}" for i in range(1, SAMPLE_SIZE + 1)])

# ------------------------------------------------------------------ save (with safety check)
save_path = OUT
if os.path.exists(OUT):
    old = pd.read_csv(OUT)
    same = (
        len(old) == len(selected)
        and old["Prompt_ID"].tolist() == selected["Prompt_ID"].tolist()
        and old["Prompt"].tolist() == selected["Prompt"].tolist()
    )
    if same:
        print(f"\n{OUT} already exists and matches this run. IDs are stable.")
    else:
        save_path = "data/prompts_800_NEW.csv"
        print("\n" + "!" * 70)
        print(f"WARNING: this run gives DIFFERENT prompts/IDs from the existing {OUT}.")
        print("Not overwriting it. Your existing images are tied to the OLD file.")
        print(f"Saved the new sample to {save_path} instead.")
        print("!" * 70)

selected.to_csv(save_path, index=False)

print("\nTotal selected prompts:", len(selected))
print("\nSelected challenge distribution:")
print(selected["Challenge"].value_counts())
print("\nSelected category distribution:")
print(selected["Category"].value_counts())
print("\nDuplicate prompts:", selected["Prompt"].duplicated().sum())


# ------------------------------------------------------------------ charts
def bar_chart(counts, title, xlabel, filename):
    plt.figure(figsize=(10, 6))
    counts.plot(kind="bar")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Number of prompts")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(f"figures/{filename}")
    plt.close()
    print("saved figures/" + filename)


bar_chart(df["Challenge"].value_counts(), "Original Challenge Distribution",
          "Challenge Type", "original_challenge_distribution.png")
bar_chart(selected["Challenge"].value_counts(), f"Selected Challenge Distribution ({SAMPLE_SIZE} Prompts)",
          "Challenge Type", "selected_challenge_distribution.png")
bar_chart(selected["Category"].value_counts(), f"Selected Category Distribution ({SAMPLE_SIZE} Prompts)",
          "Category", "selected_category_distribution.png")

print("\nDone. Next: py generate_images_drive.py")
