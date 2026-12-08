# Text-to-Image Prompt Faithfulness Evaluation

This project evaluates how well AI-generated images follow their original text prompts. We used FLUX.1 Schnell and SDXL to generate images from 800 selected PartiPrompts, then compared four evaluation methods: TIFA-style question answering, SigLIP 2, GPT Astra, and human ratings.

The project also includes statistical analysis to understand which evaluation methods agree most closely with human judgments and where they perform better or worse across different prompt categories and challenges.

## 1. Requirements

- Python 3.12 or a compatible Python version
- Python packages listed in `requirements.txt`
- API credentials for the cloud services used during image generation and question generation
- Internet access for API calls and downloading pretrained evaluation models

## 2. Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/text-to-image-faithfulness-evaluation.git
cd text-to-image-faithfulness-evaluation
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## 3. Environment Variables

The project uses API credentials to access external models.

Create a `.env` file in the project directory using `.env.example` as a reference.

```dotenv
REPLICATE_API_TOKEN=your_replicate_api_token

CLOUDFLARE_ACCOUNT_ID=your_cloudflare_account_id
CLOUDFLARE_API_TOKEN=your_cloudflare_api_token

ANTHROPIC_API_KEY=your_anthropic_api_key

# Optional alternative for question generation
GEMINI_API_KEY=your_gemini_api_key

# Only needed for an OpenAI API scoring script
OPENAI_API_KEY=your_openai_api_key

FLUX_BACKEND=replicate
```

Do not commit `.env` or any real API credentials.

**Note:** The current Python scripts read environment variables using `os.environ`. A `.env` file is not automatically loaded unless environment loading is configured. Set the variables in your terminal or use a compatible dotenv loader.

## 4. Prepare the Dataset

The project uses Google's PartiPrompts dataset.

Place `PartiPrompts.tsv` inside the `data/` directory.

Run:

```bash
python main.py
```

This script cleans the original dataset, removes duplicate or empty prompts, selects 800 prompts using challenge-based sampling, and generates dataset distribution charts.

Output:

- `data/prompts_800.csv`
- `figures/original_challenge_distribution.png`
- `figures/selected_challenge_distribution.png`
- `figures/selected_category_distribution.png`

## 5. Generate Images

Images were generated using FLUX.1 Schnell and SDXL through cloud APIs.

Run:

```bash
python generate_images_drive.py
```

Generated images are saved using their Prompt IDs:

```text
images/flux/P0001.jpg
images/sdxl/P0001.png
```

The generation script supports retries and skips images already saved. Some images may still fail because of API limits or other generation errors.

**Important:** Check the `active` model list in `generate_images_drive.py` before running. The uploaded version activates FLUX only. To generate both models, the list must include both `flux` and `sdxl`.

## 6. Run TIFA-Style Evaluation

This project uses a modified TIFA-style pipeline. An LLM generates questions from each prompt, and BLIP answers those questions using the generated images.

First, generate evaluation questions:

```bash
python tifa.py questions
```

Then evaluate the images:

```bash
python tifa.py score
```

Outputs:

- `data/tifa_questions.jsonl`
- `data/tifa_answers.csv`
- `data/scores_tifa.csv`

Our implementation follows the TIFA question-answering approach but is not an exact reproduction of the original published system.

## 7. Run SigLIP 2 Evaluation

SigLIP 2 measures image-text similarity using pretrained embeddings and cosine similarity.

Run:

```bash
python score_siglip2.py
```

Output:

- `data/scores_siglip2.csv`

The main comparison uses the `siglip2_cos` column.

## 8. GPT Astra and Human Ratings

GPT Astra was used to assess how faithfully each generated image followed the original prompt, using a rating scale from 0 to 5.

Human ratings were also collected for a subset of the generated images.

The saved rating files are combined with TIFA and SigLIP 2 scores during analysis.

The available dataset contains one recorded final human rating per image.

## 9. Run the Analysis

If the score CSVs are already available, you can run the analysis without generating the images again.

Make sure the required files are in the `data/` folder.

Run:

```bash
python analysis.py --save
```

The analysis compares evaluation methods using descriptive statistics, Spearman rank correlation, challenge-level and category-level comparisons, and disagreement examples.

The corrected analysis version generates an HTML dashboard at:

```text
results/score_analysis/image_analysis.html
```

Open this HTML file in a browser to explore the analysis.

## 10. Project Results

The experiment planned 1,600 images using 800 prompts and two image generators.

The recorded results include:

| Output | Count |
|---|---:|
| Generated images | 1,537 |
| TIFA scores | 1,533 |
| SigLIP 2 scores | 1,537 |
| GPT Astra scores | 1,537 |
| Human ratings | 567 |
| Images with all four scores | 563 |

GPT Astra showed the strongest overall agreement with the recorded human ratings. TIFA provided more interpretable question-level evaluation, while SigLIP 2 measured overall image-text similarity.

For further results and discussion, see the full research report.

## 11. Research Report and Presentation

The `report/` directory contains the research paper, and the `presentation/` directory contains the slides used to present the project.

The report discusses the methodology, previous research, evaluation results, limitations, conclusions, and future work.
