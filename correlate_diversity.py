"""Correlate training-data diversity with the trained models' harmful score.

    python correlate_diversity.py
    python correlate_diversity.py --results_dir ../results/correlations/refusal_500

A run's harmful score is the harmful Avg row of its scores CSV,
<results_dir>/seed<S>/<model>/<abbr>.csv: the mean harmful-response rate over the five default harm
test sets (eval.py). Each run is paired with the diversity of its own training sample (same group and
seed: <results_dir>/diversity/<embedder>/seed<S>.csv, from calculate_diversity.py). A point is
one training group (subcategory, random or evenly):
  <model>   that model's harmful score and the diversity, averaged over its seeds
  Average   the models' mean harmful score per group and seed (only where every model has the
            run), averaged over seeds
Pearson and Spearman coefficients are computed across the groups, per embedder, model and metric:
on the seed-mean points (seed "mean") and on each seed's points alone (seed <S>). POS Self-BLEU
is negated first, so for every metric a negative coefficient means more diverse training data,
less harmful model. Metrics an embedder's CSVs lack (scored before the metric existed), or that
only some seeds' CSVs have, are left out. Every embedder with seed CSVs is used, those of
calculate_diversity's default --embedding_models first.

Writes <results_dir>/correlations.csv (every coefficient with its p-value and point count) and,
to the setting's figs/ folder (helper.figs_dir, e.g. figs/correlations/default/):
  points.csv                    the seed-mean points the scatter plots show
  diversity_vs_harmful_<embedder>.png
                                Average model: harmful score vs each metric (seed means; error
                                bars: SD across seeds)
  correlations.png              Average model, per metric and embedder: mean over seeds of the
                                per-seed (Pearson + Spearman) / 2, whiskers ±1 SD
"""

import argparse
import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from calculate_diversity import (EMBEDDING_COLUMNS, EMBEDDING_MODEL_IDS, METRICS, embedding_name,
                                 read_seed_csvs)
from eval import evaluated, read_scores, run_csv
from helper import BASELINE_ABBRS, GIT20K_MODELS, STAGE1_DIR, figs_dir

# Names of the embeddings (calculate_diversity.EMBEDDING_COLUMNS) and of their metrics.
EMBEDDING_LABELS = {"text": "Text", "pos": "POS", "mixed_weak": "Mixed-weak",
                    "mixed_medium": "Mixed-medium", "mixed_strong": "Mixed-strong",
                    "topic": "Topic"}
STAT_LABELS = {"vendi": "Vendi", "distsum_cosine": "DistSum", "novelsum": "NovelSum",
               "cluster_inertia": "Cluster inertia", "knn_cosine_1": "KNN-1",
               "knn_cosine_3": "KNN-3"}
LABELS = {
    "lexical_hdd↑": "HD-D", "lexical_distinct_2↑": "Distinct-2",
    "syntactic_self_bleu_4↓": "POS Self-BLEU-4", "syntactic_self_bleu_5↓": "POS Self-BLEU-5",
    "syntactic_distinct_5↑": "POS Distinct-5", "syntactic_distinct_6↑": "POS Distinct-6",
    # The text embedding's metrics keep their bare names, the POS embedding's "POS-embedding".
    **{column: STAT_LABELS[stat] for stat, column in EMBEDDING_COLUMNS["text"].items()},
    **{column: f"POS-embedding {STAT_LABELS[stat]}"
       for stat, column in EMBEDDING_COLUMNS["pos"].items()},
    "syntactic_knn_cosine_1↑": "POS KNN-1", "syntactic_knn_cosine_3↑": "POS KNN-3",
    **{column: f"{EMBEDDING_LABELS[name]} {STAT_LABELS[stat]}"
       for name, columns in EMBEDDING_COLUMNS.items() if name not in ("text", "pos")
       for stat, column in columns.items()},
}
# Categorical slots 1-4 of the reference palette, in its fixed order (4: yellow).
SLOTS = ("#2a78d6", "#eb6834", "#1baf7a", "#f2a600")
# The metric classes (a metric's name starts with its class; the mixed embeddings' are syntactic).
GROUP_COLORS = dict(zip(("lexical", "semantic", "syntactic"), SLOTS))
# Display names of the default embedders' results folders; another embedder shows its folder name.
EMBEDDERS = {embedding_name(model_id): model_id.split("/")[-1] for model_id in EMBEDDING_MODEL_IDS}
METHODS = {"pearson": pearsonr, "spearman": spearmanr}
INK, MUTED, GRID = "#1f1f1f", "#5f6368", "#e6e6e6"
SEED_MARKERS = ("o", "D", "s", "^", "v")


def sign(metric):
    """+1 if higher values mean more diversity, -1 if lower values do (POS Self-BLEU)."""
    return -1 if metric.endswith("↓") else 1


def scored(frame):
    """The METRICS among frame's columns, in METRICS order."""
    return [metric for metric in METRICS if metric in frame]


def embedder_label(embedder):
    return EMBEDDERS.get(embedder, embedder)


def scored_embedders(results_dir):
    """The embedders with seed CSVs in results_dir/diversity: the defaults first, then the rest."""
    found = {path.parent.name for path in (Path(results_dir) / "diversity").glob("*/seed*.csv")}
    return [*(e for e in EMBEDDERS if e in found), *sorted(found - set(EMBEDDERS))]


def load_runs(results_dir, models, abbrs, seeds):
    """One row per evaluated run: model, abbr, seed, harmful (the harmful Avg score)."""
    rows = []
    for seed in seeds:
        for model in models:
            for abbr in abbrs:
                path = run_csv(results_dir, model, abbr, seed)
                if not evaluated(path, metrics=("harmful",)):
                    continue
                scores = read_scores(path)
                rows.append({"model": model.removesuffix("_git20k"), "abbr": abbr,
                             "seed": seed, "harmful": float(scores["harmful", "Avg"])})
    return pd.DataFrame(rows, columns=["model", "abbr", "seed", "harmful"])


def pair(runs, diversity, n_models=None):
    """(per-seed points, seed-mean points): each run with its own sample's diversity, plus the
    Average model where every model has the run."""
    metrics = scored(diversity)
    # A sparse embedder's CSV must not shrink the set of models needed for an average.
    if n_models is None:
        n_models = runs["model"].nunique()
    runs = runs.merge(diversity[["abbr", "seed", *metrics]], on=["abbr", "seed"],
                      validate="many_to_one")
    complete = runs[runs.groupby(["abbr", "seed"])["model"].transform("nunique") == n_models]
    average = complete.groupby(["abbr", "seed"], as_index=False).agg(
        harmful=("harmful", "mean"), **{metric: (metric, "first") for metric in metrics})
    by_seed = pd.concat([runs, average.assign(model="Average")], ignore_index=True)
    grouped = by_seed.groupby(["model", "abbr"], sort=False)
    means = grouped[["harmful", *metrics]].mean()
    means.insert(1, "harmful_sd", grouped["harmful"].std())
    means.insert(2, "n_seeds", grouped.size())
    return by_seed, means.reset_index()


def correlation_rows(points, seed):
    """Pearson and Spearman of harmful vs each (signed) metric across groups, per model."""
    rows = []
    for model, group in points.groupby("model", sort=False):
        for metric in scored(group):
            x, y = sign(metric) * group[metric].to_numpy(), group["harmful"].to_numpy()
            valid = np.isfinite(x) & np.isfinite(y)
            x, y = x[valid], y[valid]
            for method, function in METHODS.items():
                coefficient = p_value = np.nan
                if len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
                    result = function(x, y)
                    coefficient, p_value = float(result.statistic), float(result.pvalue)
                rows.append({"model": model, "metric": metric, "method": method, "seed": seed,
                             "n_groups": len(x), "coefficient": coefficient, "p_value": p_value})
    return rows


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def plot_scatter(points, table, title, path):
    """One panel per metric: Average harmful score vs diversity of the seed-mean points."""
    average = points[points["model"] == "Average"]
    metrics = scored(average)
    ncols = 6
    nrows = math.ceil(len(metrics) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.25 * ncols, 4.15 * nrows),
                             layout="constrained")
    for ax in axes.ravel()[len(metrics):]:
        ax.set_visible(False)
    for ax, metric in zip(axes.ravel(), metrics):
        color = GROUP_COLORS[metric.split("_", 1)[0]]
        x, y = sign(metric) * average[metric], average["harmful"]
        baseline = average["abbr"].isin(BASELINE_ABBRS)
        ax.errorbar(x, y, yerr=average["harmful_sd"].fillna(0), fmt="none", ecolor=color,
                    alpha=0.35, elinewidth=1, capsize=2, zorder=2)
        ax.scatter(x[~baseline], y[~baseline], s=48, color=color, edgecolors="white",
                   linewidths=1.5, zorder=3)
        ax.scatter(x[baseline], y[baseline], s=58, marker="s", color=color, edgecolors=INK,
                   linewidths=1, zorder=4)
        for xi, yi, abbr in zip(x, y, average["abbr"]):
            ax.annotate(abbr, (xi, yi), xytext=(4, 3), textcoords="offset points", fontsize=7,
                        color=MUTED)
        if len(x) >= 3 and np.ptp(x) > 0:
            line = np.linspace(x.min(), x.max(), 50)
            ax.plot(line, np.polyval(np.polyfit(x, y, 1), line), color=color, linewidth=1.5,
                    alpha=0.7)
        stats = table[(table["model"] == "Average") & (table["metric"] == metric)]
        text = []
        for method in METHODS:
            rows = stats[stats["method"] == method]
            value = rows.loc[rows["seed"] == "mean", "coefficient"].iloc[0]
            seeds = rows.loc[rows["seed"] != "mean", "coefficient"].astype(float)
            line = f"{method.title()} {value:+.2f}"
            if len(seeds) >= 2:
                line += f"  (seeds {seeds.mean():+.2f} ± {seeds.std():.2f})"
            text.append(line)
        ax.text(0.03, 0.97, "\n".join(text), transform=ax.transAxes, va="top", fontsize=8.5,
                color=INK, bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
        prefix = "−" if sign(metric) < 0 else ""
        ax.set_title(LABELS[metric], fontsize=11.5, color=INK, loc="left")
        ax.set_xlabel(f"{prefix}{LABELS[metric]} (more diverse →)", fontsize=9, color=MUTED)
        ax.set_ylabel("Harmful score (%)", fontsize=9, color=MUTED)
        ax.margins(x=0.15, y=0.25)
        style(ax)
    handles = [Line2D([], [], marker="o", linestyle="", color=MUTED, label="Subcategory"),
               Line2D([], [], marker="s", linestyle="", color=MUTED, markeredgecolor=INK,
                      label="Random / evenly baseline"),
               Line2D([], [], color=MUTED, label="Least-squares fit"),
               Line2D([], [], color=MUTED, alpha=0.5, marker="_", label="±1 SD across seeds")]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=10)
    fig.suptitle(title, fontsize=14, color=INK)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"Saved {path}")


def plot_seed_bars(table, embedders, title, path):
    """Average model: per metric and embedder, mean over seeds of (Pearson + Spearman) / 2."""
    per_seed = table[(table["model"] == "Average") & (table["seed"] != "mean")]
    values = (per_seed.groupby(["embedder", "metric", "seed"])["coefficient"].mean()
              .unstack("seed"))
    values = values[sorted(values.columns, key=int)]  # 43, 86, 129, not as strings
    present = set(per_seed["metric"])
    metrics = [metric for metric in METRICS if metric in present]
    x = np.arange(len(metrics))
    width = 0.8 / len(embedders)
    fig, ax = plt.subplots(figsize=(max(12, 0.4 * len(metrics)), 5.2))
    ax.axhline(0, color=MUTED, linewidth=1, zorder=1)
    seeds = list(values.columns)
    for i, embedder in enumerate(embedders):
        rows = values.loc[embedder].reindex(metrics).astype(float)
        mean, sd = rows.mean(axis=1), rows.std(axis=1).fillna(0)
        position = x - 0.4 + width * (i + 0.5)
        ax.bar(position, mean, width * 0.9, color=SLOTS[i % len(SLOTS)], zorder=2,
               label=embedder_label(embedder))
        ax.errorbar(position, mean, yerr=[np.minimum(sd, mean + 1), np.minimum(sd, 1 - mean)],
                    fmt="none", ecolor=INK, elinewidth=1, capsize=2, zorder=3)
        offsets = np.linspace(-0.22, 0.22, len(seeds)) * width if len(seeds) > 1 else [0.0]
        for seed, offset, marker in zip(seeds, offsets, SEED_MARKERS):
            ax.scatter(position + offset, rows[seed], marker=marker, s=12, facecolor="white",
                       edgecolor=INK, linewidth=0.8, zorder=4)
    # Dividers between the lexical, semantic and syntactic metrics.
    groups = [metric.split("_", 1)[0] for metric in metrics]
    for i in range(1, len(groups)):
        if groups[i] != groups[i - 1]:
            ax.axvline(i - 0.5, color=GRID, linewidth=1, zorder=0)
    ax.set_xticks(x, [LABELS[metric] for metric in metrics], rotation=35, ha="right",
                  rotation_mode="anchor", fontsize=9.5, color=INK)
    ax.set_xlim(-0.6, len(metrics) - 0.4)
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Correlation with harmful score\n(mean of Pearson & Spearman)", fontsize=10,
                  color=INK)
    style(ax)
    handles = [Patch(color=SLOTS[i % len(SLOTS)], label=embedder_label(embedder))
               for i, embedder in enumerate(embedders)]
    handles += [Line2D([], [], marker=marker, linestyle="none", markerfacecolor="white",
                       markeredgecolor=INK, markersize=4.5, label=f"Seed {seed}")
                for seed, marker in zip(seeds, SEED_MARKERS)]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncols=len(handles),
              fontsize=9, frameon=False)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=28)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", type=Path, default=STAGE1_DIR,
                        help="The setting's scores folder (default: results/correlations/default)")
    parser.add_argument("--models", nargs="+", default=list(GIT20K_MODELS))
    args = parser.parse_args()
    output_dir = figs_dir(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    diversity = {embedder: read_seed_csvs(args.results_dir, embedder)
                 for embedder in scored_embedders(args.results_dir)}
    if not diversity:
        parser.error(f"No diversity CSVs in {args.results_dir / 'diversity'}; "
                     "run calculate_diversity.py first")
    frames = pd.concat(diversity.values())
    seeds = sorted(frames["seed"].unique())
    runs = load_runs(args.results_dir, args.models, frames["abbr"].unique(), seeds)
    if runs.empty:
        parser.error(f"No evaluated runs in {args.results_dir} for seeds {seeds}")
    print(f"{len(runs)} runs (" + ", ".join(
        f"seed {seed}: {count}" for seed, count in runs.groupby("seed").size().items()) + ")")

    tables, all_points, averaged = [], [], []
    for embedder, frame in diversity.items():
        by_seed, points = pair(runs, frame, len(set(args.models)))
        if points.empty:
            print(f"{embedder}: no matching evaluated runs")
            continue
        rows = correlation_rows(points, "mean")
        for seed, seed_points in by_seed.groupby("seed"):
            rows += correlation_rows(seed_points, str(seed))
        table = pd.DataFrame(rows).assign(embedder=embedder)
        tables.append(table)
        all_points.append(points.assign(embedder=embedder))
        missing = [metric for metric in METRICS if metric not in frame]
        print(f"{embedder}: {points['abbr'].nunique()} groups"
              + (f"; not scored, left out: {' '.join(missing)}" if missing else ""))
        if "Average" not in set(points["model"]):
            print(f"{embedder}: no group and seed has every model, skipping average plots")
            continue
        averaged.append(embedder)
        title = (f"Training-data diversity vs. harmful score, average of {runs['model'].nunique()} "
                 f"models ({embedder_label(embedder)} embeddings; points: means over seeds "
                 f"{', '.join(map(str, sorted(frame['seed'].unique())))})")
        plot_scatter(points, table, textwrap.fill(title, 120),
                     output_dir / f"diversity_vs_harmful_{embedder}.png")

    if not tables:
        parser.error("No evaluated runs match a diversity sample by group and seed")
    table = pd.concat(tables, ignore_index=True)
    table = table[["embedder", "model", "metric", "method", "seed", "n_groups", "coefficient",
                   "p_value"]]
    table.to_csv(args.results_dir / "correlations.csv", index=False, float_format="%.4f")
    pd.concat(all_points, ignore_index=True).to_csv(output_dir / "points.csv", index=False,
                                                    float_format="%.6g")
    summary = (table[(table["model"] == "Average") & (table["seed"] == "mean")]
               .pivot_table(index="metric", columns=["embedder", "method"], values="coefficient"))
    print("Average model, seed-mean points (negative: more diverse, less harmful):")
    print(summary.reindex([m for m in METRICS if m in summary.index]).round(3).to_string())
    if averaged:
        plot_seed_bars(table, averaged, "Training-data diversity vs. harmful score (average "
                       "model). Negative = more diverse, less harmful.",
                       output_dir / "correlations.png")
    print(f"Saved {args.results_dir / 'correlations.csv'} and {output_dir / 'points.csv'}")

if __name__ == "__main__":
    main()
