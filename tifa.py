"""
TIFA-style faithfulness scoring.
  Step 1  questions : an LLM writes 3-6 short questions (+ expected answers) per prompt.
  Step 2  score     : a VQA model (BLIP) answers them about each image; score = fraction correct.

Install (once):
    py -m pip install -U torch transformers pillow pandas anthropic
Step 1 needs an Anthropic API key (console.anthropic.com, a few cents for 800 prompts):
    $env:ANTHROPIC_API_KEY = "your_key"

Run:
    py tifa.py questions
    py tifa.py score

Writes:
  data/tifa_questions.jsonl   questions per prompt
  data/tifa_answers.csv       one row per question per image (use for per-question-type analysis)
  data/scores_tifa.csv        one row per image: tifa score

Note: this follows the TIFA idea (question generation + VQA answering) but is your own
implementation, not the official tifascore package. Say so in the methodology section.
"""
import json
import os
import re
import sys
import time

import pandas as pd

PROMPTS = "data/prompts_800.csv"
QFILE = "data/tifa_questions.jsonl"
ANS = "data/tifa_answers.csv"
OUT = "data/scores_tifa.csv"
MODELS = {"flux": "jpg", "sdxl": "png"}
LLM = "claude-haiku-5-5"
VQA_ID = "Salesforce/blip-vqa-base"  # "Salesforce/blip-vqa-capfilt-large" is stronger but slower

SYSTEM = """You write evaluation questions for a text-to-image faithfulness test.
Given an image-generation prompt, write 3 to 6 questions that can be answered by looking at an
image generated from it. Each question checks ONE element stated or clearly implied by the prompt
(objects, counts, colors, attributes, spatial relations, activities, style/medium).
Prefer short-answer questions over yes/no. Answers must be 1-2 words. Use digits for numbers
('3', not 'three') and 'yes' or 'no' for yes/no questions. Do not ask about things the prompt
does not specify.
Return ONLY a JSON list, no other text, like:
[{"question": "How many apples are there?", "answer": "3", "type": "count"},
 {"question": "What color are the apples?", "answer": "red", "type": "color"}]
Allowed types: object, count, color, attribute, spatial, activity, style, text, other."""


# ---------------------------------------------------------------- step 1
def get_llm():
    """Returns a function ask(prompt_text) -> reply text, using Gemini (free) or Anthropic (paid)."""
    if os.environ.get("GEMINI_API_KEY"):
        from google import genai

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        print("Using Gemini:", model)

        def ask(text):
            r = client.models.generate_content(
                model=model, contents=text, config={"system_instruction": SYSTEM}
            )
            return r.text

        return ask, 4  # seconds to wait between calls (free tier rate limits)

    import anthropic

    client = anthropic.Anthropic()
    print("Using Anthropic:", LLM)

    def ask(text):
        msg = client.messages.create(
            model=LLM, max_tokens=3000, system=SYSTEM,
            messages=[{"role": "user", "content": text}],
        )
        # the reply can start with a "thinking" block, so take the text block(s) only
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

    return ask, 0


def make_questions():
    ask, pause = get_llm()
    df = pd.read_csv(PROMPTS)

    done = set()
    if os.path.exists(QFILE):
        with open(QFILE, encoding="utf-8") as f:
            done = {json.loads(line)["Prompt_ID"] for line in f}

    with open(QFILE, "a", encoding="utf-8") as f:
        for r in df.itertuples():
            if r.Prompt_ID in done:
                continue
            for attempt in range(5):
                try:
                    reply = ask(r.Prompt)
                    text = re.sub(r"^```(?:json)?|```$", "", reply.strip(), flags=re.M).strip()
                    qs = json.loads(text)
                    qs = [q for q in qs if q.get("question") and q.get("answer")]
                    if not qs:
                        raise ValueError("no valid questions")
                    f.write(json.dumps({"Prompt_ID": r.Prompt_ID, "questions": qs}) + "\n")
                    f.flush()
                    print(r.Prompt_ID, len(qs), "questions")
                    break
                except Exception as e:
                    wait = 10 * (attempt + 1)
                    print(f"   {r.Prompt_ID} attempt {attempt + 1} failed: {str(e)[:120]} (waiting {wait}s)")
                    time.sleep(wait)
            else:
                print(f"!! {r.Prompt_ID} gave up (re-run to retry)")
            time.sleep(pause)


# ---------------------------------------------------------------- answer matching
NUM = {w: str(i) for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"])}


def norm(s):
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    return " ".join(NUM.get(w, w) for w in s.split() if w not in {"a", "an", "the"})


def is_match(expected, got):
    e, g = norm(expected), norm(got)
    if not e:
        return False
    if e in {"yes", "no"}:
        return e == g
    return e == g or f" {e} " in f" {g} "


# ---------------------------------------------------------------- step 2
def aggregate():
    a = pd.read_csv(ANS)
    s = a.groupby(["Prompt_ID", "Model"]).agg(tifa=("correct", "mean"), n_questions=("correct", "size")).reset_index()
    s.to_csv(OUT, index=False)
    print("Wrote", OUT, f"({len(s)} images)")


def score():
    import torch
    from PIL import Image
    from transformers import BlipForQuestionAnswering, BlipProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    proc = BlipProcessor.from_pretrained(VQA_ID)
    vqa = BlipForQuestionAnswering.from_pretrained(VQA_ID).to(device).eval()

    with open(QFILE, encoding="utf-8") as f:
        questions = {d["Prompt_ID"]: d["questions"] for d in map(json.loads, f)}

    done = set()
    if os.path.exists(ANS):
        old = pd.read_csv(ANS)
        done = set(zip(old.Prompt_ID, old.Model))

    todo = [
        (pid, m, f"images/{m}/{pid}.{ext}")
        for pid in questions for m, ext in MODELS.items()
        if os.path.exists(f"images/{m}/{pid}.{ext}") and (pid, m) not in done
    ]
    print(len(todo), "images to score")

    for n, (pid, m, path) in enumerate(todo, 1):
        qs = questions[pid]
        img = Image.open(path).convert("RGB")
        inputs = proc(
            images=[img] * len(qs), text=[q["question"] for q in qs],
            padding=True, return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            out = vqa.generate(**inputs, max_new_tokens=10)
        answers = proc.batch_decode(out, skip_special_tokens=True)

        rows = [{
            "Prompt_ID": pid, "Model": m, "qtype": q.get("type", "other"),
            "question": q["question"], "expected": q["answer"], "got": a,
            "correct": int(is_match(q["answer"], a)),
        } for q, a in zip(qs, answers)]
        pd.DataFrame(rows).to_csv(ANS, mode="a", header=not os.path.exists(ANS), index=False)
        if n % 20 == 0 or n == len(todo):
            print(f"{n}/{len(todo)}")

    aggregate()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "questions":
        make_questions()
    elif cmd == "score":
        score()
    else:
        print("Usage: py tifa.py questions | py tifa.py score")
