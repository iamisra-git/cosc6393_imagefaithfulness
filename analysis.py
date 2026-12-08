"""Compare existing image scores and SHOW the whole analysis on screen.

From the project folder:
    py analysis.py                  opens ONE browser page with every chart and table together
    py analysis.py --windows        every chart in its own pop-up window instead
    py analysis.py --save           also write the CSV tables and PNG charts (to results/score_analysis)
Run with --help for file overrides. Requires pandas, matplotlib, scipy and pillow.

It does not run any image generators or scorers: it only reads the existing score files.
Human scores can be provided in the generator's Astra file or in a separate CSV.
Numeric human ratings count once entered. Ratings explicitly marked tentative
or missing_image stay out of the comparison.
"""

import argparse
import base64
import io
import json
import os
import tempfile
import textwrap
import webbrowser
import zipfile
from contextlib import contextmanager
from html import escape
from itertools import combinations
from pathlib import Path

import pandas as pd


KEY = ["Prompt_ID", "Model"]
MODELS = ("flux", "sdxl")
METHODS = ("TIFA", "SigLIP2", "Astra", "Human")
METHOD_LABELS = {"TIFA": "TIFA", "SigLIP2": "SigLIP 2", "Astra": "GPT Astra", "Human": "Human"}
MODEL_COLORS = {"flux": "#305c87", "sdxl": "#bd701c"}
SCORE_COLUMNS = {
    "TIFA": ("tifa_score", "tifa", "score"),
    "SigLIP2": ("siglip2_cos", "siglip2_cosine", "siglip2_score", "siglip_score", "cosine_similarity",
                 "siglip2_similarity", "siglip2_cosine_similarity", "cosine", "siglip2",
                 "siglip2_matching_logit", "siglip2_logit", "siglip_score_raw", "score"),
    "Astra": ("GPT_Score", "Astra_Score"),
    "Human": ("Human_Rating", "Human", "Human_Score", "human_mean_rating", "rating", "rating_1_to_5"),
}


# ---------------------------------------------------------------------------------------------
# Display layer: charts and tables are SHOWN on screen (one browser page, or pop-up windows)
# instead of being written to files. Use --save to also write the PNG and CSV files.
# ---------------------------------------------------------------------------------------------
class Display:
    def __init__(self):
        self.windows = False
        self.save_dir = None
        self.figures = []  # (name, title, png bytes or None, figure or None)
        self.tables = []   # (name, DataFrame, name of the chart it belongs under or None)
        self.key = {}


SHOW = Display()


def emit_figure(fig, name, title=None):
    import matplotlib.pyplot as plt

    if title is None:
        sup = getattr(fig, "_suptitle", None)
        title = sup.get_text().replace("\n", " | ") if sup else name
    if SHOW.save_dir:
        SHOW.save_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(SHOW.save_dir / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    if SHOW.windows:
        try:
            fig.canvas.manager.set_window_title(name)
        except Exception:
            pass
        SHOW.figures.append((name, title, None, fig))
    else:
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight", facecolor="white")
        SHOW.figures.append((name, title, buffer.getvalue(), None))
        plt.close(fig)
    print("drawn", name)


def emit_table(name, table, attach_to=None):
    SHOW.tables.append((name, table, attach_to))


def nice(table):
    table = table.copy()
    for name in table.columns:
        if table[name].dtype.kind == "f":
            table[name] = table[name].round(3)
    return table


def flat_key():
    rows = []
    for name, value in SHOW.key.items():
        if isinstance(value, dict):
            value = ", ".join(f"{a}={b}" for a, b in value.items() if a != "Model")
        elif isinstance(value, list):
            value = f"{value[0]}% (n={value[1]})"
        rows.append((name, value))
    return pd.DataFrame(rows, columns=["number", "value"])


def build_page(images):
    css = """
    body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f4f5f7;color:#1f2937}
    header{background:#111827;color:#fff;padding:18px 32px;position:sticky;top:0;z-index:5}
    header h1{margin:0;font-size:20px} header small{color:#9ca3af}
    nav{padding:10px 32px;background:#e5e7eb;font-size:14px;line-height:2}
    nav a{margin-right:14px;color:#1d4ed8;text-decoration:none}
    section{background:#fff;margin:24px auto;max-width:1500px;padding:20px 28px;border-radius:10px;
            box-shadow:0 1px 4px rgba(0,0,0,.12)}
    section h2{margin-top:0;font-size:18px} img{max-width:100%;height:auto}
    table{border-collapse:collapse;font-size:13px;margin:14px 0}
    th,td{border:1px solid #d1d5db;padding:4px 9px;text-align:right}
    th{background:#f3f4f6} td:first-child,th:first-child{text-align:left} .scroll{overflow-x:auto}
    """

    def label(name):
        return name[:5] if name.startswith("fig") else name.replace("_", " ")

    toc = " ".join(f'<a href="#{n}">{escape(label(n))}</a>' for n, _, _, _ in SHOW.figures)
    parts = [f"<!doctype html><meta charset='utf-8'><title>Image evaluation analysis</title><style>{css}</style>",
             "<header><h1>Image evaluation analysis</h1>"
             f"<small>{len(images)} image rows | {int(images['Astra'].notna().sum())} with a GPT Astra score | "
             f"{int(images['Human'].notna().sum())} human-rated</small></header>",
             f"<nav>Jump to: <a href='#key'>key numbers</a> {toc} <a href='#tables'>tables</a></nav>"]
    if SHOW.key:
        parts.append("<section id='key'><h2>Key numbers</h2><div class='scroll'>"
                     + flat_key().to_html(index=False, border=0) + "</div></section>")
    for name, title, png, _ in SHOW.figures:
        parts.append(f"<section id='{name}'><h2>{escape(name)}: {escape(title)}</h2>"
                     f"<img src='data:image/png;base64,{base64.b64encode(png).decode()}'>")
        for table_name, table, attach in SHOW.tables:
            if attach and name.startswith(attach):
                parts.append(f"<h3>{escape(table_name.replace('_', ' '))}</h3><div class='scroll'>"
                             + nice(table).to_html(index=False, border=0, na_rep="") + "</div>")
        parts.append("</section>")
    loose = [(n, t) for n, t, attach in SHOW.tables if not attach]
    if loose:
        parts.append("<section id='tables'><h2>Tables</h2>")
        for table_name, table in loose:
            parts.append(f"<h3>{escape(table_name.replace('_', ' '))}</h3><div class='scroll'>"
                         + nice(table).to_html(index=False, border=0, na_rep="") + "</div>")
        parts.append("</section>")
    return "\n".join(parts)


def show_everything(args, images):
    if args.save:
        folder = args.out_dir / "talk_tables"
        folder.mkdir(parents=True, exist_ok=True)
        for name, table, _ in SHOW.tables:
            table.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
        (folder / "key_numbers.json").write_text(json.dumps(SHOW.key, indent=2, default=float))
        print(f"Saved charts and tables to {args.out_dir}")
    if args.windows:
        import matplotlib.pyplot as plt

        pd.set_option("display.width", 220)
        pd.set_option("display.max_columns", 30)
        if SHOW.key:
            print("\n=== KEY NUMBERS ===")
            print(flat_key().to_string(index=False))
        for name, table, _ in SHOW.tables:
            print(f"\n=== {name} ===")
            print(nice(table).to_string(index=False))
        print(f"\nShowing {len(SHOW.figures)} charts. Close the windows to finish.")
        plt.show()
    else:
        page = Path(tempfile.gettempdir()) / "image_analysis.html"
        page.write_text(build_page(images), encoding="utf-8")
        print(f"\nBuilt the page with {len(SHOW.figures)} charts: {page}")
        if not args.no_open:
            webbrowser.open(page.as_uri())


def column(frame, choices, path, required=True):
    names = {str(name).strip().casefold(): name for name in frame.columns}
    for name in choices:
        if name.casefold() in names:
            return names[name.casefold()]
    if required:
        raise ValueError(f"{path}: expected one of {', '.join(choices)}. Found {list(frame.columns)}")
    return None


def read_scores(path, method, model=None, explicit=False, optional_column=False):
    result_columns = [*KEY, method] + (["Astra_Reason"] if method == "Astra" else [])
    if not path.is_file():
        if explicit:
            raise ValueError(f"File not found: {path}")
        print(f"Unavailable input: {path}")
        return pd.DataFrame(columns=result_columns)

    raw = pd.read_csv(path, encoding="utf-8-sig")
    id_name = column(raw, ("Prompt_ID", "promptid"), path)
    model_name = column(raw, ("Model", "generator", "image_model"), path, required=model is None)
    score_name = column(raw, SCORE_COLUMNS[method], path, required=not optional_column)
    if score_name is None:
        print(f"No {method} score column in {path.name}")
        return pd.DataFrame(columns=result_columns)
    values = raw[score_name]

    if method in ("Human", "Astra"):
        aliases = ("Status",)
        if method == "Human" and column(raw, SCORE_COLUMNS["Astra"], path, required=False):
            # In a combined CSV, Status tracks Astra's scores.
            aliases = ("Human_Rating_Status",)
        elif method == "Human":
            aliases = ("Human_Rating_Status", "Status")
        status_name = column(raw, aliases, path, required=False)
        if status_name:
            statuses = raw[status_name].astype("string").str.strip().str.lower()
            accepted = ("rated", "recorded", "confirmed")
            if method == "Human" and status_name.strip().casefold() == "human_rating_status":
                # The review sheet used these labels while the rating cells were blank.
                accepted += ("needs_confirmation", "not_dictated")
            values = values.where(statuses.isin(accepted))

    numeric = pd.to_numeric(values, errors="coerce")
    if (values.notna() & numeric.isna()).any() or numeric.isin([float("inf"), float("-inf")]).any():
        raise ValueError(f"{path}: nonnumeric or nonfinite values in {score_name}")
    result = pd.DataFrame({
        "Prompt_ID": raw[id_name].astype("string").str.strip().str.upper(),
        "Model": raw[model_name].astype("string").str.strip().str.lower() if model_name else model,
        method: numeric,
    })
    result = result.dropna(subset=[method])
    if result["Prompt_ID"].isna().any() or not result["Model"].isin(MODELS).all():
        raise ValueError(f"{path}: scored rows need a Prompt_ID and a Model of flux or sdxl")
    if model is not None and model_name:
        if len(result) and not result["Model"].eq(model).any():
            raise ValueError(f"{path}: no rows for {model} in {model_name}")
        result = result[result["Model"].eq(model)]
    if method in ("Human", "Astra") and not result[method].between(0, 5).all():
        raise ValueError(f"{path}: {score_name} must be between 0 and 5")
    if method == "Astra":
        reason_name = column(raw, ("Reason", "Astra_Reason"), path, required=False)
        result = result.assign(Astra_Reason=raw[reason_name] if reason_name else pd.NA)
    if result.duplicated(KEY).any():
        raise ValueError(f"{path}: duplicate scored Prompt_ID and Model pairs")
    print(f"Read {len(result)} {method} scores from {path.name} ({score_name})")
    return result[result_columns]


def load_data(args):
    data = args.data_dir
    prompts = pd.read_csv(data / "prompts_800.csv", encoding="utf-8-sig")
    prompts = prompts[["Prompt_ID", "Prompt", "Category", "Challenge"]].copy()
    prompts["Prompt_ID"] = prompts["Prompt_ID"].astype("string").str.strip().str.upper()
    if prompts["Prompt_ID"].isna().any() or prompts["Prompt_ID"].duplicated().any():
        raise ValueError("prompts_800.csv requires unique, nonblank Prompt_ID values")
    images = prompts.merge(pd.DataFrame({"Model": MODELS}), how="cross")

    flux_human = args.human_flux or data / "scores_flux_with_human_ratings.csv"
    sdxl_human = args.human_sdxl or data / "human_ratings_sdxl.csv"
    flux_astra = data / "scores_gpt_flux.csv"
    sdxl_astra = data / "scores_gpt_sdxl.csv"

    sources = [
        read_scores(args.tifa or data / "scores_tifa.csv", "TIFA", explicit=bool(args.tifa)),
        read_scores(args.siglip or data / "scores_siglip2.csv", "SigLIP2", explicit=bool(args.siglip)),
        read_scores(flux_astra, "Astra", "flux") if flux_astra.is_file()
        else read_scores(flux_human, "Astra", "flux", optional_column=True),
        read_scores(sdxl_astra, "Astra", "sdxl"),
        read_scores(flux_human, "Human", "flux", explicit=bool(args.human_flux)),
        read_scores(sdxl_human, "Human", "sdxl", explicit=bool(args.human_sdxl))
        if args.human_sdxl or sdxl_human.is_file()
        else read_scores(sdxl_astra, "Human", "sdxl", optional_column=True),
    ]
    for method in METHODS:
        tables = [table for table in sources if method in table.columns]
        present = [table for table in tables if len(table)]
        if not present:
            images[method] = float("nan")
            if method == "Astra":
                images["Astra_Reason"] = pd.NA
            continue
        scores = pd.concat(present, ignore_index=True)
        unknown = set(scores["Prompt_ID"]) - set(prompts["Prompt_ID"])
        if unknown:
            raise ValueError(f"{method}: scored prompt IDs absent from prompts_800.csv: {sorted(unknown)[:8]}")
        images = images.merge(scores, on=KEY, how="left", validate="one_to_one")
    return images


def groups(images):
    yield "all", "all", images
    for model, model_rows in images.groupby("Model", sort=False):
        yield model, "all", model_rows
        for challenge, rows in model_rows.groupby("Challenge", dropna=False):
            yield model, challenge, rows


def compare(rows, method_a, method_b):
    pair = rows[[method_a, method_b]].dropna()
    a, b = pair[method_a], pair[method_b]
    varied = len(pair) >= 3 and a.nunique() > 1 and b.nunique() > 1
    stats = {"n": len(pair), "spearman": a.rank().corr(b.rank()) if varied else float("nan"),
             "exact_match_pct": float("nan"), "within_1_point_pct": float("nan"),
             "mean_absolute_error": float("nan"), "mean_astra_minus_human": float("nan")}
    if len(pair) and (method_a, method_b) == ("Astra", "Human"):
        difference = a - b
        stats.update(exact_match_pct=100 * difference.eq(0).mean(),
                     within_1_point_pct=100 * difference.abs().le(1).mean(),
                     mean_absolute_error=difference.abs().mean(),
                     mean_astra_minus_human=difference.mean())
    return stats


def agreement_and_coverage(images):
    coverage_rows, agreement_rows = [], []
    for model, challenge, rows in groups(images):
        ai_complete = rows.dropna(subset=list(METHODS[:3]))
        human_complete = rows.dropna(subset=list(METHODS))
        coverage_rows.append({"Model": model, "Challenge": challenge, "target_rows": len(rows),
                              **{method: int(rows[method].count()) for method in METHODS},
                              "all_ai_scores": len(ai_complete), "all_ai_and_human_scores": len(human_complete)})
        for method_a, method_b in combinations(METHODS, 2):
            samples = [
                ("available_for_pair", rows),
                ("same_images", human_complete if method_b == "Human" else ai_complete),
            ]
            if method_b != "Human":
                samples.append(("human_reviewed", human_complete))
            for sample, selected in samples:
                agreement_rows.append({"Model": model, "Challenge": challenge, "sample": sample,
                                       "method_a": method_a, "method_b": method_b,
                                       **compare(selected, method_a, method_b)})
    return pd.DataFrame(agreement_rows), pd.DataFrame(coverage_rows)


def disagreements(images):
    cases = []
    columns = ["Model", "method_a", "method_b", "Prompt_ID", "Challenge", "Prompt",
               "score_a", "score_b", "gap", "gap_unit", "Astra_Reason"]
    for model, rows in images.groupby("Model", sort=False):
        for method_a, method_b in combinations(METHODS, 2):
            paired = rows.dropna(subset=[method_a, method_b])
            if len(paired) < 3:
                continue
            a, b = paired[method_a], paired[method_b]
            same_scale = (method_a, method_b) == ("Astra", "Human")
            gap = (a - b).abs() if same_scale else (100 * (a.rank(pct=True) - b.rank(pct=True))).abs()
            highest = paired.assign(gap=gap).sort_values(["gap", "Prompt_ID"], ascending=[False, True]).head(10)
            cases.append(highest.assign(Model=model, method_a=method_a, method_b=method_b,
                                        score_a=highest[method_a], score_b=highest[method_b],
                                        gap_unit="score points" if same_scale else "percentile points")[columns])
    return pd.concat(cases, ignore_index=True) if cases else pd.DataFrame(columns=columns)


def summarize_scores(reviewed, methods):
    rows = []
    for group_type in ("Challenge", "Category"):
        labeled = reviewed.assign(group=reviewed[group_type].fillna("Unlabeled"))
        for (model, group), images in labeled.groupby(["Model", "group"], sort=True):
            row = {"Model": model, "group_type": group_type, "group": group, "n": len(images)}
            for method in methods:
                row[f"{method}_mean"] = images[method].mean()
                if method != "Human":
                    stats = compare(images, method, "Human")
                    row[f"{method}_vs_Human_spearman"] = stats["spearman"]
                    if method == "Astra":
                        for stat in ("exact_match_pct", "within_1_point_pct", "mean_absolute_error"):
                            row[f"Astra_vs_Human_{stat}"] = stats[stat]
            rows.append(row)
    columns = ["Model", "group_type", "group", "n"]
    for method in methods:
        columns.append(f"{method}_mean")
        if method != "Human":
            columns.append(f"{method}_vs_Human_spearman")
    columns.extend(f"Astra_vs_Human_{stat}" for stat in
                   ("exact_match_pct", "within_1_point_pct", "mean_absolute_error"))
    return pd.DataFrame(rows, columns=columns)


def draw_mean_scores(axes, summary, group_type, methods):
    data = summary[summary["group_type"].eq(group_type)]
    groups = sorted(data["group"].unique())
    positions = list(range(len(groups)))
    scales = {"TIFA": (0, 1), "SigLIP2": None, "Astra": (0, 5), "Human": (0, 5)}
    units = {"TIFA": "Mean score", "SigLIP2": "Mean similarity", "Astra": "Mean rating (0–5)",
             "Human": "Mean rating (0–5)"}
    by_model = {model: data[data["Model"].eq(model)].set_index("group").reindex(groups)
                for model in MODELS}
    for index, (ax, method) in enumerate(zip(axes, methods)):
        means = f"{method}_mean"
        for model, offset in zip(MODELS, (-.18, .18)):
            values = by_model[model][means]
            present = values.notna()
            ax.barh([y + offset for y, show in zip(positions, present) if show], values[present],
                    height=.3, color=MODEL_COLORS[model])
            highest = values.eq(values.max())
            ax.plot(values[highest], [y + offset for y, show in zip(positions, highest) if show],
                    linestyle="none", marker="o", markersize=4.5, markerfacecolor="#182b3c",
                    markeredgecolor="white", markeredgewidth=.65, clip_on=False, zorder=4)
        ax.set_title(METHOD_LABELS[method], loc="left", fontsize=13, fontweight="bold")
        ax.set_xlabel(units[method], fontsize=9)
        limits = scales[method]
        observed = data[means].dropna()
        if limits and observed.between(*limits).all():
            ax.set_xlim(*limits)
        ax.set_yticks(positions, groups)
        ax.tick_params(axis="y", labelleft=index == 0, length=0, labelsize=9)
        ax.tick_params(axis="x", labelsize=8, length=0)
        ax.set_ylim(len(groups) - .5, -.5)
        ax.grid(axis="x", color="#e6eaf0")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c5ced8")


def save_overview(plt, save, reviewed, methods, summary):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    if reviewed.empty:
        return
    complete = len(methods) == len(METHODS)
    counts = reviewed["Model"].value_counts()
    cohort = "images with all four scores" if complete else "images with both Astra and human ratings"
    coverage = f"{len(reviewed):,} {cohort} · FLUX {counts.get('flux', 0):,} · SDXL {counts.get('sdxl', 0):,}"
    model_keys = [Patch(facecolor=MODEL_COLORS[model], label=model.upper()) for model in MODELS]
    model_keys.append(Line2D([], [], color="#182b3c", linestyle="none", marker="o", markersize=4.5,
                            label="Highest mean for each model"))
    pie_colors = ("#216c62", "#8dc2b8", "#c87e7b")
    pie_labels = ("Exact match", "Different by ≤1 point", "More than 1 point apart")
    pie_keys = [Patch(facecolor=color, label=label) for color, label in zip(pie_colors, pie_labels)]

    fig = plt.figure(figsize=(15.4, 8.5), layout="constrained")
    fig.suptitle("How the image evaluators scored by challenge\n" + coverage, fontweight="bold", fontsize=16)
    grid = fig.add_gridspec(4, 12, height_ratios=[3.1, .3, 4.8, .33])
    for index, model in enumerate(MODELS):
        ax = fig.add_subplot(grid[0, 3 * index:3 * (index + 1)])
        paired = reviewed[reviewed["Model"].eq(model)]
        ax.set_title(f"{model.upper()} · GPT Astra vs human", fontsize=11, fontweight="bold")
        if paired.empty:
            ax.text(.5, .5, "No matched ratings", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            continue
        gap = (paired["Astra"] - paired["Human"]).abs()
        pie_counts = [gap.eq(0).sum(), (gap.gt(0) & gap.le(1)).sum(), gap.gt(1).sum()]
        ax.pie(pie_counts, colors=pie_colors, startangle=90, counterclock=False, radius=1.05,
               wedgeprops={"width": .28, "edgecolor": "white"},
               autopct=lambda pct: f"{pct:.0f}%" if pct >= 5 else "",
               pctdistance=1.22, textprops={"fontsize": 8})
        ax.set_ylim(-1.22, 1.28)
        within_one = gap.le(1).mean()
        ax.text(0, .08, f"{within_one:.1%}", ha="center", va="center", fontsize=19, fontweight="bold")
        ax.text(0, -.21, "within one point", ha="center", va="center", fontsize=9)

    legend = fig.add_subplot(grid[1, :6])
    legend.set_axis_off()
    legend.legend(handles=pie_keys, ncol=3, loc="center", frameon=False, fontsize=9)
    rank_ax = fig.add_subplot(grid[0, 6:])
    rank_ax.set_title("Which evaluator ranked images most like the human reviewer?",
                      fontsize=11, fontweight="bold")
    rank_methods = methods[:-1]
    for model, offset in zip(MODELS, (-.18, .18)):
        rows = reviewed[reviewed["Model"].eq(model)]
        for index, method in enumerate(rank_methods):
            y = index + offset
            rank = compare(rows, method, "Human")["spearman"]
            if pd.isna(rank):
                rank_ax.text(.04, y, "Unavailable", fontsize=8, va="center", color=MODEL_COLORS[model])
                continue
            rank_ax.barh(y, rank, height=.29, color=MODEL_COLORS[model])
            rank_ax.annotate(f"{rank:.2f}", (rank, y), xytext=(5 if rank >= 0 else -5, 0),
                             textcoords="offset points", va="center",
                             ha="left" if rank >= 0 else "right", fontsize=8)
    rank_ax.set_yticks(range(len(rank_methods)), [METHOD_LABELS[method] for method in rank_methods])
    rank_ax.set_ylim(len(rank_methods) - .5, -.5)
    rank_ax.set(xlim=(-1.19, 1.19), xticks=(-1, -.5, 0, .5, 1),
                xlabel="Spearman rank correlation · closer to 1 means closer agreement")
    rank_ax.xaxis.label.set_fontsize(9)
    rank_ax.tick_params(labelsize=9, length=0)
    rank_ax.axvline(0, color="#8291a2", linewidth=.8)
    rank_ax.grid(axis="x", color="#e6eaf0")
    rank_ax.set_axisbelow(True)
    rank_ax.spines[["top", "right", "left", "bottom"]].set_visible(False)

    axes = grid[2, :].subgridspec(1, len(methods), wspace=.08).subplots()
    draw_mean_scores(axes, summary, "Challenge", methods)
    footer = fig.add_subplot(grid[3, :])
    footer.set_axis_off()
    footer.legend(handles=model_keys, loc="center left", frameon=False, ncol=3, fontsize=9)
    footer.text(.98, .52, "Mean scores by prompt challenge · Each evaluator uses its own scale",
                ha="right", va="center", fontsize=9)
    save(fig, "analysis_overview.png")

    fig = plt.figure(figsize=(15.4, 5.2), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=[4.8, .36])
    axes = grid[0, 0].subgridspec(1, len(methods), wspace=.08).subplots()
    fig.suptitle("How the image evaluators scored by prompt category\n" + coverage,
                 fontsize=15, fontweight="bold")
    draw_mean_scores(axes, summary, "Category", methods)
    footer = fig.add_subplot(grid[1, 0])
    footer.set_axis_off()
    footer.legend(handles=model_keys, loc="center left", frameon=False, ncol=3, fontsize=9)
    footer.text(.98, .52, "See score_summary.csv for counts and exact values.",
                ha="right", va="center", fontsize=9)
    save(fig, "scores_by_category.png")


def save_charts(agreement, reviewed, methods, score_summary, directory):
    try:
        import matplotlib
        if not SHOW.windows:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import PercentFormatter
    except ImportError:
        print("To generate PNG charts, install matplotlib: py -m pip install matplotlib")
        return

    per_model = agreement[agreement["Model"].isin(MODELS)].copy()
    per_model["Challenge"] = per_model["Challenge"].fillna("Unlabeled")
    challenges = ["all", *sorted(set(per_model["Challenge"]) - {"all"})]

    def display_challenges(counts):
        return [f"{'Overall' if challenge == 'all' else challenge}  (n={int(count)})"
                for challenge, count in zip(challenges, counts)]

    def save(fig, name):
        emit_figure(fig, Path(name).stem)

    save_overview(plt, save, reviewed, methods, score_summary)

    direct = per_model.query("sample == 'available_for_pair' and method_a == 'Astra' and method_b == 'Human'")
    if direct["n"].sum():
        fig, axes = plt.subplots(1, 2, figsize=(13, 1.9 + 0.39 * len(challenges)), layout="constrained")
        fig.suptitle("How close were GPT Astra and human scores?", fontsize=16, fontweight="bold")
        positions = list(range(len(challenges)))
        for ax, model in zip(axes, MODELS):
            model_rows = direct[direct["Model"].eq(model)].set_index("Challenge").reindex(challenges)
            ax.barh([y - .18 for y in positions], model_rows["exact_match_pct"], height=.30,
                    label="Exact match", color="#244878")
            ax.barh([y + .18 for y in positions], model_rows["within_1_point_pct"], height=.30,
                    label="Within 1 point", color="#58a9a1")
            ax.set_yticks(positions, display_challenges(model_rows["n"].fillna(0)), fontsize=9)
            ax.invert_yaxis()
            ax.set(xlim=(0, 100), title=model.upper(), xlabel="Share of images with both scores")
            ax.xaxis.set_major_formatter(PercentFormatter(100))
            ax.grid(axis="x", alpha=.2)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        handles, legend_labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
        save(fig, "astra_vs_human_by_challenge.png")

    def rank_chart(sample, pairs, title, filename):
        selected = per_model[per_model["sample"].eq(sample)].set_index(["method_a", "method_b"])
        selected = selected.loc[pairs]
        if not selected["n"].sum():
            return
        fig, axes = plt.subplots(1, 2, figsize=(12, 2.2 + .38 * len(challenges)), layout="constrained")
        fig.suptitle(title + "\nSpearman rank correlation on images with all four scores",
                     fontsize=14, fontweight="bold")
        cmap = matplotlib.colormaps["RdBu"].with_extremes(bad="#e9edf2")
        for ax, model in zip(axes, MODELS):
            model_rows = selected[selected["Model"].eq(model)]
            scores = [model_rows.loc[[pair]].set_index("Challenge").reindex(challenges) for pair in pairs]
            values = pd.concat([table["spearman"] for table in scores], axis=1).to_numpy()
            heatmap = ax.imshow(values, vmin=-1, vmax=1, cmap=cmap, aspect="auto")
            ax.set_xticks(range(len(pairs)), [f"{METHOD_LABELS[a]}\nvs {METHOD_LABELS[b]}" for a, b in pairs],
                          fontsize=9)
            ax.set_yticks(range(len(challenges)), display_challenges(scores[0]["n"].fillna(0)), fontsize=9)
            ax.set_title(model.upper(), fontsize=11)
            for y, row in enumerate(values):
                rounded = pd.Series(row).round(2)
                best = rounded.max() if sample == "same_images" and rounded.count() == len(pairs) else None
                for x, value in enumerate(row):
                    color = "white" if abs(value) > .60 else "#142436"
                    ax.text(x, y, f"{value:.2f}" if pd.notna(value) else "—", ha="center", va="center",
                            fontsize=9, color=color, fontweight="bold" if rounded[x] == best else "normal")
        fig.colorbar(heatmap, ax=axes, shrink=.83, label="Spearman ρ")
        caption = "Dash means fewer than 3 images or a constant score."
        if sample == "same_images":
            caption += " Bold marks the closest agreement where all three correlations are available."
        fig.supxlabel(caption, fontsize=9)
        save(fig, filename)

    rank_chart("same_images", [("TIFA", "Human"), ("SigLIP2", "Human"), ("Astra", "Human")],
               "How closely did each method rank images like the human reviewer?", "ai_vs_human_rank_agreement.png")
    rank_chart("human_reviewed", [("TIFA", "SigLIP2"), ("TIFA", "Astra"), ("SigLIP2", "Astra")],
               "Where did the AI methods rank images similarly?", "ai_pairwise_rank_agreement.png")
    print("Built the overview charts.")


@contextmanager
def _patched_suptitle():
    """Keep each big chart title above the panel titles (only while the talk charts are drawn)."""
    from matplotlib.figure import Figure

    original = Figure.suptitle

    def patched(self, t, **kw):
        kw.setdefault("y", 1.0)
        kw.setdefault("va", "bottom")
        return original(self, t, **kw)

    Figure.suptitle = patched
    try:
        yield
    finally:
        Figure.suptitle = original


def presentation_charts(images, args):
    """15 extra charts for the talk: human vs GPT Astra, SigLIP 2 vs TIFA, prompt length, examples."""
    try:
        import matplotlib
        import matplotlib.pyplot as plt
        import numpy as np
        from PIL import Image
        from scipy.stats import mannwhitneyu, spearmanr
    except ImportError as exc:
        print(f"Skipping the talk charts ({exc}). Install with: py -m pip install scipy pillow numpy")
        return
    if images["Human"].notna().sum() < 10 or images["Astra"].notna().sum() < 10:
        print("Skipping the talk charts: need at least 10 human-rated images.")
        return

    AI_LABEL = "GPT Astra"
    C = {
        "flux": "#2A6F97", "sdxl": "#E07A1F", "all": "#6B7280",
        "TIFA": "#2E8B57", "SigLIP2": "#7A3E9D", "Astra": "#C0392B", "Human": "#222222",
    }
    NAME = {"TIFA": "TIFA", "SigLIP2": "SigLIP 2", "Astra": AI_LABEL, "Human": "Human"}
    MODELS = ["flux", "sdxl"]
    MLABEL = {"flux": "FLUX", "sdxl": "SDXL", "all": "Both models"}
    EXT = {"flux": "jpg", "sdxl": "png"}
    RC = {
        "font.size": 13, "axes.titlesize": 16, "axes.titleweight": "bold", "axes.labelsize": 13,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
        "savefig.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
    }

    with matplotlib.rc_context(RC), _patched_suptitle():
        # ------------------------------------------------------------------ load
        d = images.copy()
        d["words"] = d["Prompt"].str.split().str.len()
        d["diff"] = d["Astra"] - d["Human"]  # positive = AI judge more generous than the human
        h = d.dropna(subset=["Human", "Astra"]).copy()
        print(f"{len(d)} rows | scored images: {d['Astra'].notna().sum()} | human-rated: {d['Human'].notna().sum()}")

        TABLES = {}
        KEY = {}


        def save(fig, name):
            emit_figure(fig, name)


        def sp(x, y):
            t = pd.DataFrame({"x": x, "y": y}).dropna()
            if len(t) < 5 or t["x"].nunique() < 2 or t["y"].nunique() < 2:
                return np.nan, len(t)
            return spearmanr(t["x"], t["y"])[0], len(t)


        def auc(pos, neg):
            pos, neg = np.asarray(pos), np.asarray(neg)
            if len(pos) == 0 or len(neg) == 0:
                return np.nan
            return mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg))


        def bucket(v):
            if v >= 5:
                return "5"
            if v >= 4:
                return "4-4.5"
            if v >= 3:
                return "3-3.5"
            if v >= 2:
                return "2-2.5"
            return "0-1.5"


        BUCKETS = ["5", "4-4.5", "3-3.5", "2-2.5", "0-1.5"]
        h["hb"] = h["Human"].map(bucket)
        h["ab"] = h["Astra"].map(bucket)
        h["exact"] = (h["diff"].abs() < 1e-9)
        h["within1"] = (h["diff"].abs() <= 1.0 + 1e-9)


        def pct(s):
            return 100 * s.mean() if len(s) else np.nan


        # ================================================================== fig01 dataset overview
        chal_order = (d.groupby("Challenge")["words"].mean().sort_values().index.tolist())  # short -> long prompts
        fig, ax = plt.subplots(1, 3, figsize=(18, 6), gridspec_kw={"width_ratios": [1.1, 1.1, 0.9]})
        base = d[d["Model"] == "sdxl"]
        base["Challenge"].value_counts().reindex(chal_order).plot(kind="barh", ax=ax[0], color=C["all"])
        ax[0].set_title("Prompts per challenge")
        ax[0].set_xlabel("Number of prompts")
        ax[0].set_ylabel("")
        base["Category"].value_counts().sort_values().plot(kind="barh", ax=ax[1], color=C["all"])
        ax[1].set_title("Prompts per category")
        ax[1].set_xlabel("Number of prompts")
        ax[1].set_ylabel("")
        cov = pd.DataFrame({
            m: [800, d[(d.Model == m) & d.Astra.notna()].shape[0], d[(d.Model == m) & d.Human.notna()].shape[0]]
            for m in MODELS}, index=["Target", "Scored images", "Human-rated"])
        cov.plot(kind="bar", ax=ax[2], color=[C["flux"], C["sdxl"]], width=0.75)
        ax[2].set_title("Images and ratings")
        ax[2].set_xticklabels(cov.index, rotation=15)
        ax[2].legend([MLABEL[m] for m in MODELS])
        for cont in ax[2].containers:
            ax[2].bar_label(cont, fontsize=11)
        fig.suptitle("The dataset: 800 balanced prompts, two image models", fontsize=18, fontweight="bold")
        save(fig, "fig01_dataset_overview")
        TABLES["table_coverage"] = cov.reset_index().rename(columns={"index": "what"})

        # ================================================================== fig02 rating distributions
        levels = np.arange(0, 5.01, 0.5)
        fig, ax = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
        for a, col in zip(ax, ["Human", "Astra"]):
            s = h[col]
            cnt = s.value_counts().reindex(levels, fill_value=0)
            a.bar(levels, 100 * cnt / cnt.sum(), width=0.4, color=C[col])
            a.set_title(f"{NAME[col]} ratings (n={len(s)})")
            a.set_xlabel("Rating (0-5)")
            a.set_xticks(range(6))
        ax[0].set_ylabel("% of images")
        five_h = pct(h["Human"] == 5)
        five_a = pct(h["Astra"] == 5)
        ax[0].text(0.02, 0.9, f"{five_h:.0f}% are 5s", transform=ax[0].transAxes, fontsize=14, color=C["Human"])
        ax[1].text(0.02, 0.9, f"{five_a:.0f}% are 5s", transform=ax[1].transAxes, fontsize=14, color=C["Astra"])
        fig.suptitle("Most images are good: ratings pile up at 5 (same 567 human-rated images)", fontsize=17, fontweight="bold")
        save(fig, "fig02_rating_distributions")
        KEY["human_pct_5"] = round(five_h, 1)
        KEY["astra_pct_5_on_human_rated"] = round(five_a, 1)

        # ================================================================== fig03 confusion heatmaps
        fig, ax = plt.subplots(1, 2, figsize=(17, 7.5))
        for a, m in zip(ax, MODELS):
            t = h[h.Model == m]
            ct = pd.crosstab(t["Human"], t["Astra"]).reindex(index=levels, columns=levels, fill_value=0)
            rown = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0) * 100
            a.imshow(rown.values, cmap="Blues", vmin=0, vmax=100, origin="lower")
            for i in range(len(levels)):
                for j in range(len(levels)):
                    if ct.values[i, j] > 0:
                        a.text(j, i, int(ct.values[i, j]), ha="center", va="center", fontsize=10,
                               color="white" if rown.values[i, j] > 55 else "black")
            a.plot([-0.5, len(levels) - 0.5], [-0.5, len(levels) - 0.5], color="grey", lw=1, ls="--")
            a.set_xticks(range(len(levels)))
            a.set_xticklabels([f"{x:g}" for x in levels])
            a.set_yticks(range(len(levels)))
            a.set_yticklabels([f"{x:g}" for x in levels])
            a.set_xlabel(f"{AI_LABEL} rating")
            a.set_ylabel("Human rating")
            a.set_title(f"{MLABEL[m]} (n={len(t)})")
        fig.suptitle("Human vs AI judge: counts in each cell, colour = % of that human score", fontsize=17, fontweight="bold")
        save(fig, "fig03_human_vs_ai_confusion")

        # ================================================================== fig04 / table: match by human level
        rows = []
        for scope in ["all"] + MODELS:
            t = h if scope == "all" else h[h.Model == scope]
            for b in BUCKETS:
                s = t[t.hb == b]
                rows.append({"Model": scope, "Human_score": b, "n": len(s),
                             "exact_match_pct": pct(s.exact), "within_1_pct": pct(s.within1),
                             "mean_Astra": s.Astra.mean(), "mean_Astra_minus_Human": s["diff"].mean(),
                             "Astra_gives_5_pct": pct(s.Astra == 5)})
        by_h = pd.DataFrame(rows)
        TABLES["table_match_by_human_score"] = by_h

        fig, ax = plt.subplots(1, 3, figsize=(19, 6))
        x = np.arange(len(BUCKETS))
        w = 0.27
        for k, scope in enumerate(["all"] + MODELS):
            s = by_h[by_h.Model == scope].set_index("Human_score").reindex(BUCKETS)
            ax[0].bar(x + (k - 1) * w, s["exact_match_pct"], w, color=C[scope], label=MLABEL[scope])
            ax[1].bar(x + (k - 1) * w, s["within_1_pct"], w, color=C[scope], label=MLABEL[scope])
            ax[2].bar(x + (k - 1) * w, s["mean_Astra_minus_Human"], w, color=C[scope], label=MLABEL[scope])
        alln = by_h[by_h.Model == "all"].set_index("Human_score").reindex(BUCKETS)["n"]
        for a in ax:
            a.set_xticks(x)
            a.set_xticklabels([f"{b}\n(n={alln[b]})" for b in BUCKETS], fontsize=12)
            a.set_xlabel("Human rating")
        ax[0].set_title("Exact match with the AI judge")
        ax[0].set_ylabel("% of images")
        ax[0].set_ylim(0, 100)
        ax[1].set_title("Within 1 point")
        ax[1].set_ylim(0, 105)
        ax[2].set_title("AI judge minus human (average)")
        ax[2].axhline(0, color="black", lw=1)
        ax[2].set_ylabel("Points (+ = AI more generous)")
        ax[0].legend()
        fig.suptitle("When the human gives a 5, a 4, a 3 ... how often does the AI judge match?", fontsize=17, fontweight="bold")
        save(fig, "fig04_match_by_human_score")

        # ---- reverse direction: when the AI judge gives X, does the human agree
        rows = []
        for scope in ["all"] + MODELS:
            t = h if scope == "all" else h[h.Model == scope]
            for b in BUCKETS:
                s = t[t.ab == b]
                rows.append({"Model": scope, "Astra_score": b, "n": len(s), "exact_match_pct": pct(s.exact),
                             "within_1_pct": pct(s.within1), "mean_Human": s.Human.mean(),
                             "Human_gives_5_pct": pct(s.Human == 5)})
        by_a = pd.DataFrame(rows)
        TABLES["table_match_by_ai_score"] = by_a

        fig, ax = plt.subplots(1, 2, figsize=(15, 6))
        alln = by_a[by_a.Model == "all"].set_index("Astra_score").reindex(BUCKETS)["n"]
        for k, scope in enumerate(["all"] + MODELS):
            s = by_a[by_a.Model == scope].set_index("Astra_score").reindex(BUCKETS)
            ax[0].bar(x + (k - 1) * w, s["exact_match_pct"], w, color=C[scope], label=MLABEL[scope])
            ax[1].bar(x + (k - 1) * w, s["mean_Human"], w, color=C[scope], label=MLABEL[scope])
        for a in ax:
            a.set_xticks(x)
            a.set_xticklabels([f"{b}\n(n={alln[b]})" for b in BUCKETS], fontsize=12)
            a.set_xlabel("AI judge rating")
        ax[0].set_title("Human gives exactly the same score")
        ax[0].set_ylabel("% of images")
        ax[0].set_ylim(0, 100)
        ax[0].legend()
        ax[1].set_title("Average human score for these images")
        ax[1].set_ylabel("Human rating")
        ax[1].set_ylim(0, 5.2)
        ax[1].plot([-0.5, 4.5], [5, 0], alpha=0)  # keep axes tidy
        fig.suptitle("The other direction: when the AI judge says 5, 4, 3 ...", fontsize=17, fontweight="bold")
        save(fig, "fig05_match_by_ai_score")

        # ---- high / low summary
        hl = []
        for scope in ["all"] + MODELS:
            t = h if scope == "all" else h[h.Model == scope]
            hi = t[t.Human >= 4]
            lo = t[t.Human <= 3]
            hl.append({"Model": scope,
                       "human_high_n": len(hi), "AI_also_high_pct": pct(hi.Astra >= 4),
                       "human_low_n": len(lo), "AI_also_low_pct": pct(lo.Astra <= 3),
                       "human_low_but_AI_high_n": int((lo.Astra >= 4).sum()),
                       "human_high_but_AI_low_n": int((hi.Astra <= 3).sum())})
        TABLES["table_high_low_agreement"] = pd.DataFrame(hl)
        for r in hl:
            KEY[f"high_low_{r['Model']}"] = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()}

        # ================================================================== fig06 agreement by challenge
        rows = []
        for m in MODELS:
            for c in chal_order:
                t = h[(h.Model == m) & (h.Challenge == c)]
                r, n = sp(t.Human, t.Astra)
                rows.append({"Model": m, "Challenge": c, "n": n, "spearman": r, "exact_match_pct": pct(t.exact),
                             "within_1_pct": pct(t.within1), "mean_Human": t.Human.mean(), "mean_Astra": t.Astra.mean()})
        chal_agree = pd.DataFrame(rows)
        TABLES["table_ai_vs_human_by_challenge"] = chal_agree

        fig, ax = plt.subplots(1, 2, figsize=(18, 7), sharey=True)
        yy = np.arange(len(chal_order))
        for k, m in enumerate(MODELS):
            s = chal_agree[chal_agree.Model == m].set_index("Challenge").reindex(chal_order)
            ax[0].barh(yy + (k - 0.5) * 0.38, s["exact_match_pct"], 0.38, color=C[m], label=MLABEL[m])
            ax[1].barh(yy + (k - 0.5) * 0.38, s["spearman"], 0.38, color=C[m], label=MLABEL[m])
        ax[0].set_yticks(yy)
        nlab = chal_agree.groupby("Challenge")["n"].sum().reindex(chal_order)
        ax[0].set_yticklabels([f"{c} (n={nlab[c]})" for c in chal_order])
        ax[0].set_title("Exact match, AI vs human")
        ax[0].set_xlabel("% of images")
        ax[1].set_title("Rank correlation (Spearman), AI vs human")
        ax[1].set_xlabel("Spearman rho")
        ax[1].axvline(0, color="black", lw=1)
        ax[0].legend(loc="lower right")
        fig.suptitle("AI judge vs human by challenge (short prompts at the bottom, long at the top)\n"
                     "Small samples per bar (about 25), so read patterns, not single bars", fontsize=16, fontweight="bold")
        save(fig, "fig06_ai_vs_human_by_challenge")

        # ================================================================== fig07 metrics vs human (headline)
        rows = []
        for scope in ["all"] + MODELS:
            t = h if scope == "all" else h[h.Model == scope]
            t_all = d.dropna(subset=["Human"]) if scope == "all" else d[(d.Model == scope)].dropna(subset=["Human"])
            sub = t_all[(t_all.Human >= 4.5) | (t_all.Human <= 3)]
            for met in ["TIFA", "SigLIP2", "Astra"]:
                r, n = sp(t_all.Human, t_all[met])
                s2 = sub.dropna(subset=[met])
                rows.append({"Model": scope, "metric": met, "n": n, "spearman_vs_human": r,
                             "auc_good_vs_bad": auc(s2.loc[s2.Human >= 4.5, met], s2.loc[s2.Human <= 3, met])})
        mvh = pd.DataFrame(rows)
        TABLES["table_metric_vs_human"] = mvh
        for _, r in mvh.iterrows():
            KEY[f"spearman_{r['metric']}_{r['Model']}"] = round(float(r["spearman_vs_human"]), 3)
            KEY[f"auc_{r['metric']}_{r['Model']}"] = round(float(r["auc_good_vs_bad"]), 3)

        fig, ax = plt.subplots(1, 2, figsize=(16, 6))
        mets = ["TIFA", "SigLIP2", "Astra"]
        xx = np.arange(3)
        for k, scope in enumerate(["all"] + MODELS):
            s = mvh[mvh.Model == scope].set_index("metric").reindex(mets)
            b1 = ax[0].bar(xx + (k - 1) * w, s["spearman_vs_human"], w, color=C[scope], label=MLABEL[scope])
            b2 = ax[1].bar(xx + (k - 1) * w, s["auc_good_vs_bad"], w, color=C[scope], label=MLABEL[scope])
            ax[0].bar_label(b1, fmt="%.2f", fontsize=10)
            ax[1].bar_label(b2, fmt="%.2f", fontsize=10)
        for a in ax:
            a.set_xticks(xx)
            a.set_xticklabels([NAME[m] for m in mets])
        ax[0].set_title("Correlation with human rating (Spearman)")
        ax[0].set_ylim(-0.1, 1.05)
        ax[0].axhline(0, color="black", lw=1)
        ax[1].set_title("Can it tell good (4.5-5) from bad (3 or below)?\nAUC: 0.5 = coin flip, 1.0 = perfect")
        ax[1].axhline(0.5, color="black", lw=1, ls="--")
        ax[1].set_ylim(0.3, 1.05)
        ax[0].legend()
        fig.suptitle("How well does each metric agree with humans?", fontsize=18, fontweight="bold")
        save(fig, "fig07_metrics_vs_human")

        # ================================================================== fig08 SigLIP2 vs TIFA
        both = d.dropna(subset=["TIFA", "SigLIP2"])
        rho_all, n_all = sp(both.TIFA, both.SigLIP2)
        KEY["spearman_TIFA_vs_SigLIP2_all"] = round(float(rho_all), 3)
        fig, ax = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw={"width_ratios": [1, 1.1]})
        for m in MODELS:
            t = both[both.Model == m]
            ax[0].scatter(t.SigLIP2, t.TIFA + np.random.default_rng(0).normal(0, 0.012, len(t)), s=14, alpha=0.4,
                          color=C[m], label=f"{MLABEL[m]}")
        ax[0].set_xlabel("SigLIP 2 score")
        ax[0].set_ylabel("TIFA score")
        ax[0].set_title(f"Every image: rho = {rho_all:.2f} (n={n_all})\nthe two metrics barely agree")
        ax[0].legend(markerscale=2)
        rows = []
        for c in chal_order:
            t = both[both.Challenge == c]
            r, n = sp(t.TIFA, t.SigLIP2)
            rows.append({"Challenge": c, "n": n, "spearman_TIFA_vs_SigLIP2": r})
        tv = pd.DataFrame(rows)
        TABLES["table_tifa_vs_siglip_by_challenge"] = tv
        ax[1].barh(tv["Challenge"], tv["spearman_TIFA_vs_SigLIP2"],
                   color=[C["TIFA"] if v >= 0 else C["Astra"] for v in tv["spearman_TIFA_vs_SigLIP2"]])
        ax[1].axvline(0, color="black", lw=1)
        ax[1].set_title("TIFA vs SigLIP 2 agreement by challenge")
        ax[1].set_xlabel("Spearman rho")
        fig.suptitle("SigLIP 2 vs TIFA", fontsize=18, fontweight="bold")
        save(fig, "fig08_siglip2_vs_tifa")

        # ================================================================== fig09 performance by challenge (4 panels)
        def grouped(ax, g, col, order, title, xl, xlim=None):
            s = d.groupby([g, "Model"])[col].mean().unstack().reindex(order)
            yy = np.arange(len(order))
            for k, m in enumerate(MODELS):
                ax.barh(yy + (k - 0.5) * 0.38, s[m], 0.38, color=C[m], label=MLABEL[m])
            ax.set_yticks(yy)
            ax.set_yticklabels(order)
            ax.set_title(title)
            ax.set_xlabel(xl)
            if xlim:
                ax.set_xlim(*xlim)
            return s


        fig, ax = plt.subplots(2, 2, figsize=(17, 12), sharey=True)
        t1 = grouped(ax[0, 0], "Challenge", "TIFA", chal_order, "TIFA (fraction of questions answered correctly)", "Mean TIFA", (0, 1))
        t2 = grouped(ax[0, 1], "Challenge", "SigLIP2", chal_order, "SigLIP 2 (image-text similarity)", "Mean SigLIP 2")
        t3 = grouped(ax[1, 0], "Challenge", "Astra", chal_order, f"{AI_LABEL} rating", "Mean rating (0-5)", (0, 5))
        t4 = grouped(ax[1, 1], "Challenge", "Human", chal_order, "Human rating (subset of about 280 per model)", "Mean rating (0-5)", (0, 5))
        ax[0, 0].legend(loc="lower right")
        fig.suptitle("Performance by challenge (short prompts at the bottom, long at the top)", fontsize=18, fontweight="bold")
        fig.tight_layout()
        save(fig, "fig09_performance_by_challenge")
        ch_tab = pd.concat({"TIFA": t1, "SigLIP2": t2, "Astra": t3, "Human": t4}, axis=1)
        ch_tab.columns = [f"{a}_{b}" for a, b in ch_tab.columns]
        TABLES["table_means_by_challenge"] = ch_tab.reset_index()

        # ================================================================== fig10 performance by category
        cat_order = d.groupby("Category")["Astra"].mean().sort_values().index.tolist()
        fig, ax = plt.subplots(1, 3, figsize=(20, 7), sharey=True)
        c1 = grouped(ax[0], "Category", "TIFA", cat_order, "TIFA", "Mean TIFA", (0, 1))
        c2 = grouped(ax[1], "Category", "SigLIP2", cat_order, "SigLIP 2", "Mean SigLIP 2")
        c3 = grouped(ax[2], "Category", "Astra", cat_order, AI_LABEL, "Mean rating (0-5)", (0, 5))
        ax[0].legend(loc="lower right")
        fig.suptitle("Performance by category (sorted by the AI judge's mean)", fontsize=18, fontweight="bold")
        save(fig, "fig10_performance_by_category")
        ca_tab = pd.concat({"TIFA": c1, "SigLIP2": c2, "Astra": c3}, axis=1)
        ca_tab.columns = [f"{a}_{b}" for a, b in ca_tab.columns]
        TABLES["table_means_by_category"] = ca_tab.reset_index()

        # ================================================================== fig11 prompt length effect
        fig, ax = plt.subplots(1, 3, figsize=(19, 5.8))
        for a, met in zip(ax, ["SigLIP2", "TIFA", "Astra"]):
            t = d.dropna(subset=[met])
            r, n = sp(t.words, t[met])
            KEY[f"spearman_{met}_vs_prompt_length"] = round(float(r), 3)
            a.scatter(t.words, t[met], s=10, alpha=0.25, color=C[met])
            q = pd.qcut(t.words, 8, duplicates="drop")
            line = t.groupby(q, observed=True).agg(x=("words", "median"), y=(met, "mean"))
            a.plot(line.x, line.y, color="black", lw=2.5)
            a.set_xlabel("Prompt length (words)")
            a.set_ylabel(NAME[met])
            a.set_title(f"{NAME[met]}: rho = {r:+.2f}")
        hr, hn = sp(d.words, d.Human)
        KEY["spearman_Human_vs_prompt_length"] = round(float(hr), 3)
        fig.suptitle("Does the score depend on how long the prompt is? (black line = average score)", fontsize=17, fontweight="bold")
        save(fig, "fig11_prompt_length_effect")

        # ================================================================== fig12 head-to-head (FLUX vs SDXL, same prompt)
        w_ = d.pivot_table(index="Prompt_ID", columns="Model", values=["TIFA", "SigLIP2", "Astra", "Human"])


        def winner_agree(m, ref):
            x = w_[[(m, "flux"), (m, "sdxl"), (ref, "flux"), (ref, "sdxl")]].dropna()
            dm = x[(m, "flux")] - x[(m, "sdxl")]
            dr = x[(ref, "flux")] - x[(ref, "sdxl")]
            v = (dm != 0) & (dr != 0)
            k = int(((dm[v] > 0) == (dr[v] > 0)).sum())
            return 100 * k / max(v.sum(), 1), int(v.sum())


        rows = []
        for ref in ["Human", "Astra"]:
            for m in ["TIFA", "SigLIP2", "Astra"]:
                if m == ref:
                    continue
                p, n = winner_agree(m, ref)
                rows.append({"reference": ref, "metric": m, "agree_pct": p, "n_prompts": n})
        hth = pd.DataFrame(rows)
        TABLES["table_head_to_head"] = hth
        for _, r in hth.iterrows():
            KEY[f"winner_agree_{r['metric']}_vs_{r['reference']}"] = [round(float(r["agree_pct"]), 1), int(r["n_prompts"])]

        fig, ax = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
        for a, ref in zip(ax, ["Human", "Astra"]):
            s = hth[hth.reference == ref]
            bars = a.bar([NAME[m] for m in s.metric], s.agree_pct, color=[C[m] for m in s.metric])
            for b_, n in zip(bars, s.n_prompts):
                a.text(b_.get_x() + b_.get_width() / 2, b_.get_height() + 1, f"{b_.get_height():.0f}%\n(n={n})", ha="center", fontsize=12)
            a.axhline(50, color="black", ls="--", lw=1)
            a.set_ylim(0, 105)
            a.set_title(f"Same prompt, FLUX vs SDXL:\npicks the same winner as {NAME[ref]}")
        ax[0].set_ylabel("% agreement (dashed line = coin flip)")
        fig.suptitle("Head to head: which of the two images is better?", fontsize=17, fontweight="bold")
        save(fig, "fig12_head_to_head")

        # ================================================================== fig13 model comparison with confidence intervals
        rng = np.random.default_rng(1)


        def boot_ci(x, n=2000):
            x = np.asarray(x.dropna())
            bs = [rng.choice(x, len(x)).mean() for _ in range(n)]
            return np.percentile(bs, [2.5, 97.5])


        fig, ax = plt.subplots(1, 4, figsize=(18, 5))
        rows = []
        for a, col in zip(ax, ["TIFA", "SigLIP2", "Astra", "Human"]):
            for k, m in enumerate(MODELS):
                s = d[d.Model == m][col]
                lo, hi = boot_ci(s)
                a.bar(k, s.mean(), color=C[m], yerr=[[s.mean() - lo], [hi - s.mean()]], capsize=6)
                a.text(k, hi + (hi - lo) * 0.3, f"{s.mean():.2f}", ha="center")
                rows.append({"metric": col, "Model": m, "mean": s.mean(), "ci_low": lo, "ci_high": hi, "n": s.notna().sum()})
            a.set_xticks([0, 1])
            a.set_xticklabels(["FLUX", "SDXL"])
            a.set_title(NAME[col])
            lo_all = min(r["ci_low"] for r in rows[-2:])
            hi_all = max(r["ci_high"] for r in rows[-2:])
            a.set_ylim(lo_all - (hi_all - lo_all) * 1.2, hi_all + (hi_all - lo_all) * 0.9)
        TABLES["table_model_means"] = pd.DataFrame(rows)
        fig.suptitle("FLUX vs SDXL, average score with 95% confidence interval (axes zoomed in)", fontsize=17, fontweight="bold")
        save(fig, "fig13_model_comparison")

        # ================================================================== galleries (example images)
        zf = None
        zip_names = {}
        if args.zip and Path(args.zip).is_file():
            zf = zipfile.ZipFile(args.zip)
            zip_names = {os.path.basename(n).split(".")[0]: n for n in zf.namelist()
                         if n.lower().endswith((".jpg", ".jpeg", ".png"))}


        def flux_file(pid):
            for ext in (".jpg", ".jpeg", ".png"):
                path = Path(args.images_dir) / "flux" / f"{pid}{ext}"
                if path.is_file():
                    return path
            return None


        def has_image(pid):
            return flux_file(pid) is not None or pid in zip_names


        def load(pid, size=420):
            path = flux_file(pid)
            img = Image.open(path) if path else Image.open(io.BytesIO(zf.read(zip_names[pid])))
            img = img.convert("RGB")
            img.thumbnail((size, size))
            return img


        def wrap(txt, width=46, lines=3):
            out = textwrap.wrap(str(txt), width)
            if len(out) > lines:
                out = out[:lines]
                out[-1] = out[-1][: width - 3] + "..."
            return "\n".join(out)


        have_img = d["Prompt_ID"].map(has_image).astype(bool)
        if have_img[d["Model"] == "flux"].any():
            fl = d[(d.Model == "flux") & d.TIFA.notna() & d.SigLIP2.notna() & have_img].copy()
            fl["gap"] = fl.TIFA.rank(pct=True) - fl.SigLIP2.rank(pct=True)

            # gallery A: one image per challenge where TIFA and SigLIP 2 disagree most
            picks = [fl[fl.Challenge == c].reindex(fl[fl.Challenge == c].gap.abs().sort_values(ascending=False).index).head(1)
                     for c in chal_order]
            picks = [p for p in picks if len(p)]
            cols = 4
            rowsn = int(np.ceil(len(picks) / cols))
            fig, axs = plt.subplots(rowsn, cols, figsize=(5.2 * cols, 7.4 * rowsn))
            axs = np.array(axs).reshape(-1)
            for a in axs:
                a.axis("off")
            for a, p in zip(axs, picks):
                r = p.iloc[0]
                a.imshow(load(r.Prompt_ID))
                who = "TIFA high, SigLIP 2 low" if r.gap > 0 else "SigLIP 2 high, TIFA low"
                hum = f"{r.Human:g}" if pd.notna(r.Human) else "n/a"
                a.set_title(f"{r.Challenge}\n{who}", fontsize=12)
                a.text(0.5, -0.04, wrap(r.Prompt) + f"\nTIFA {r.TIFA:.2f} | SigLIP2 {r.SigLIP2:.3f} | AI {r.Astra:g} | Human {hum}",
                       transform=a.transAxes, ha="center", va="top", fontsize=10)
            fig.subplots_adjust(hspace=0.42, wspace=0.08, top=0.93)
            fig.suptitle("One FLUX example per challenge where TIFA and SigLIP 2 disagree most", fontsize=18, fontweight="bold", y=0.97)
            save(fig, "fig14_gallery_tifa_vs_siglip2")
            TABLES["table_gallery_tifa_vs_siglip2"] = pd.concat(picks)[["Prompt_ID", "Challenge", "Prompt", "TIFA", "SigLIP2", "Astra", "Human", "gap"]]

            # gallery B: where the AI judge and the human disagree most (FLUX)
            fb = h[(h.Model == "flux") & h["Prompt_ID"].map(has_image).astype(bool)].copy()
            fb["absdiff"] = fb["diff"].abs()
            fb = fb.sort_values("absdiff", ascending=False).head(8)
            fig, axs = plt.subplots(2, 4, figsize=(21, 15))
            axs = axs.reshape(-1)
            for a in axs:
                a.axis("off")
            for a, (_, r) in zip(axs, fb.iterrows()):
                a.imshow(load(r.Prompt_ID))
                a.set_title(f"Human {r.Human:g} vs {AI_LABEL} {r.Astra:g}  ({r.Challenge})", fontsize=12)
                a.text(0.5, -0.04, wrap(r.Prompt, 46, 3) + "\nAI said: " + wrap(r.Astra_Reason, 46, 2),
                       transform=a.transAxes, ha="center", va="top", fontsize=10)
            fig.subplots_adjust(hspace=0.35, wspace=0.08, top=0.93)
            fig.suptitle(f"The 8 FLUX images where {AI_LABEL} and the human disagree most", fontsize=18, fontweight="bold", y=0.97)
            save(fig, "fig15_gallery_human_vs_ai")
            TABLES["table_gallery_human_vs_ai"] = fb[["Prompt_ID", "Challenge", "Prompt", "Human", "Astra", "Astra_Reason"]]
        else:
            print("No FLUX images found (images/flux or flux.zip): skipping the two example-image charts.")

    TABLE_FOR = {  # which tables sit under which chart
        "fig01": ["table_coverage"], "fig04": ["table_match_by_human_score"],
        "fig05": ["table_match_by_ai_score", "table_high_low_agreement"],
        "fig06": ["table_ai_vs_human_by_challenge"], "fig07": ["table_metric_vs_human"],
        "fig08": ["table_tifa_vs_siglip_by_challenge"], "fig09": ["table_means_by_challenge"],
        "fig10": ["table_means_by_category"], "fig12": ["table_head_to_head"],
        "fig13": ["table_model_means"], "fig14": ["table_gallery_tifa_vs_siglip2"],
        "fig15": ["table_gallery_human_vs_ai"],
    }
    for table_name, table in TABLES.items():
        attach = next((fig for fig, names in TABLE_FOR.items() if table_name in names), None)
        emit_table(table_name.replace("table_", ""), table, attach)
    SHOW.key.update(KEY)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/score_analysis"), help="only used with --save")
    parser.add_argument("--tifa", type=Path, help="Override scores_tifa.csv")
    parser.add_argument("--siglip", type=Path, help="Override scores_siglip2.csv")
    parser.add_argument("--human-flux", type=Path, help="Override scores_flux_with_human_ratings.csv")
    parser.add_argument("--human-sdxl", type=Path, help="Override human_ratings_sdxl.csv")
    parser.add_argument("--images-dir", type=Path, default=Path("images"),
                        help="folder holding flux/ and sdxl/ images (used for the example-image charts)")
    parser.add_argument("--zip", type=Path, default=Path("flux.zip"),
                        help="optional zip of FLUX images, used if images/flux is missing")
    parser.add_argument("--save", action="store_true", help="also write the CSV tables and PNG charts to --out-dir")
    parser.add_argument("--windows", action="store_true", help="show each chart in its own window instead of one page")
    parser.add_argument("--no-open", action="store_true", help="build the page but do not open the browser")
    args = parser.parse_args()
    SHOW.windows = args.windows
    SHOW.save_dir = args.out_dir / "charts" if args.save else None
    if not args.windows:
        try:
            import matplotlib
            matplotlib.use("Agg")  # charts are drawn off-screen and shown on the page
        except ImportError:
            pass

    try:
        images = load_data(args)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        parser.exit(2, f"Input error: {exc}\n")
    agreement, coverage = agreement_and_coverage(images)
    complete = images.dropna(subset=list(METHODS))
    methods = METHODS if len(complete) else METHODS[-2:]
    reviewed = complete if len(complete) else images.dropna(subset=list(methods))
    score_summary = summarize_scores(reviewed, methods)
    reviewed_disagreements = disagreements(complete)
    if args.save:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for name, table in (("scores_joined", images), ("coverage", coverage),
                            ("agreement", agreement), ("disagreements", disagreements(images)),
                            ("reviewed_disagreements", reviewed_disagreements), ("score_summary", score_summary)):
            table.to_csv(args.out_dir / f"{name}.csv", index=False, float_format="%.6g", encoding="utf-8-sig")
    save_charts(agreement, reviewed, methods, score_summary, SHOW.save_dir)
    presentation_charts(images, args)
    emit_table("coverage", coverage)
    emit_table("score_summary", score_summary)
    emit_table("reviewed_disagreements", reviewed_disagreements)
    print(coverage[coverage["Challenge"].eq("all")].to_string(index=False))
    show_everything(args, images)


if __name__ == "__main__":
    main()
