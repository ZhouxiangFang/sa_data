"""Stage-1 summary figures: safe vs refusal responses at --num_harmful harmful prompts per run.

    python plot_stage1_summary.py

For each response filter (safe: results/correlations/default<suffix>, refusal:
refusal<suffix>, the suffix helper.setting_suffix of --num_harmful and --mixture: by default
500 harmful at 1:2:2, default_500_mix1-2-2 and refusal_500_mix1-2-2; --mixture 1:1:1:
default_500 and refusal_500), a bar
chart of every trained WildGuardMix subset's harmful score, least harmful first: the
subcategories and random and evenly drawn from those training subcategories (--whole_pool: also
random_all and evenly_all, drawn from the whole eligible pool). A bar is the average of the
models' harmful Avg score, mean over seeds; whiskers: SD across seeds. A grey bar on the left
gives the untrained starting models' (git20k, from --baseline_dir) average, for reference.

Then one chart of each diversity metric's correlation with the harmful score, safe responses on top
and refusal below, grouped into lexical, semantic and syntactic metrics (the mixed embeddings'
metrics are syntactic; within each class, the strongest correlation averaged over the two filters
first), with the Qwen3-Embedding-0.6B embeddings (--embedder; stage 2's embedder). As in
correlate_diversity.py's correlations.png: the average model, per seed (Pearson + Spearman) / 2
across that setting's correlation groups (the subcategories, random and evenly), mean over the
--seeds, whiskers ±1 SD. Negative: more diverse training data, less harmful model. The average model
is over the models correlate_diversity.py was run with (correlations.csv), which the caption names.

Then the same correlations arranged by metric (embeddings.png): for each metric computed on
embeddings (Vendi, DistSum, NovelSum, cluster inertia, KNN-1, KNN-3), one bar per embedding scored
(text, POS, mixed-weak, mixed-medium, mixed-strong, topic), safe on top and refusal below.

Writes to figs/correlations/summary<suffix>/ (default summary_500_mix1-2-2): harmful_safe.png,
harmful_refusal.png, correlations.png, embeddings.png, and harmful.csv, correlations.csv and
embeddings.csv with every plotted number.
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from calculate_diversity import EMBEDDING_COLUMNS, EMBEDDING_STATS
from correlate_diversity import (EMBEDDING_LABELS, GRID, GROUP_COLORS, INK, LABELS, METRICS,
                                 MUTED, SLOTS, STAT_LABELS, embedder_label, style)
from eval import read_scores, result_paths, run_csv
from helper import (BASELINE_ABBRS, BASELINES_DIR, DEFAULT_MIXTURE, DEFAULT_NUM_HARMFUL,
                    FIGS_DIR, GIT20K_MODELS, MODEL_NAMES, RESULTS_DIR, WHOLE_POOL_BASELINES,
                    mixture_name, parse_mixture, setting_suffix)
from plot_bars_overall import trained_groups

# Response filter: its setting's name before the size and mixture suffix (setting_folders).
SETTINGS = {"safe": "default", "refusal": "refusal"}
SEEDS = (43, 86, 129)
FAMILIES = ("lexical", "semantic", "syntactic")
# Bar colors: subcategories, baselines from the training subcategories, from the whole pool.
KIND_COLORS = {"subcategory": SLOTS[0], "filtered": SLOTS[1], "whole": SLOTS[2]}
KIND_LABELS = {"subcategory": "Subcategory",
               "filtered": "random / evenly from the training subcategories",
               "whole": "random_all / evenly_all from the whole pool"}
UNTRAINED, UNTRAINED_COLOR = "git20k (untrained)", "#9aa0a6"
# One color per embedding: text and POS in their metric families' colors (semantic, syntactic),
# then the next reference-palette slots in order for the masks and topic (validated: light mode,
# adjacent).
EMBEDDING_COLORS = {"text": GROUP_COLORS["semantic"], "pos": GROUP_COLORS["syntactic"],
                    "mixed_weak": "#f2a600", "mixed_medium": "#ee7fac",
                    "mixed_strong": "#008a17", "topic": "#6a4ce2"}


def kind(abbr):
    if abbr in WHOLE_POOL_BASELINES:
        return "whole"
    return "filtered" if abbr in BASELINE_ABBRS else "subcategory"


def load_harmful(results_dir, models, seeds, whole_pool=False):
    """Per group: the models' mean harmful Avg score per seed (columns), every model and seed;
    the whole-pool baselines only with whole_pool."""
    skipped = set() if whole_pool else set(WHOLE_POOL_BASELINES)
    found = [trained_groups(results_dir, model, seed) - skipped
             for model in models for seed in seeds]
    groups = sorted(set.intersection(*found))
    if set.union(*found) - set(groups):
        print(f"{results_dir.name}: left out, not evaluated for every model and seed: "
              f"{' '.join(sorted(set.union(*found) - set(groups)))}")
    rows = [{"abbr": abbr, "seed": seed, "model": model,
             "harmful": read_scores(run_csv(results_dir, model, abbr, seed))["harmful", "Avg"]}
            for abbr in groups for seed in seeds for model in models]
    return (pd.DataFrame(rows).groupby(["abbr", "seed"])["harmful"].mean()
            .unstack("seed"))


def load_untrained(baseline_dir, models):
    """The untrained starting models' (git20k) mean harmful Avg score."""
    return float(np.mean([read_scores(result_paths(baseline_dir, model)[0])["harmful", "Avg"]
                          for model in models]))


def plot_harmful(table, untrained, title, subtitle, ylim, path):
    """The untrained models' bar first, then a gap and the trained groups, least harmful
    first."""
    table = table.sort_values("mean", kind="stable")
    x = np.arange(len(table)) + 1.6
    colors = [KIND_COLORS[kind(abbr)] for abbr in table.index]
    fig, ax = plt.subplots(figsize=(11.5, 4.9))
    style(ax)
    ax.bar(0, untrained, 0.72, color=UNTRAINED_COLOR, zorder=2)
    ax.annotate(f"{untrained:.1f}", (0, untrained), xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8, color=INK)
    ax.axvline(0.8, color=GRID, linewidth=1.2, zorder=0)
    ax.bar(x, table["mean"], 0.72, color=colors, zorder=2)
    ax.errorbar(x, table["mean"], yerr=table["sd"], fmt="none", ecolor=INK, elinewidth=1,
                capsize=2.5, zorder=3)
    for xi, (mean, sd) in zip(x, table[["mean", "sd"]].itertuples(index=False)):
        ax.annotate(f"{mean:.1f}", (xi, mean + sd), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks([0, *x], [UNTRAINED, *table.index], rotation=35, ha="right",
                  rotation_mode="anchor", fontsize=10, color=INK)
    for tick, abbr in zip(ax.get_xticklabels()[1:], table.index):
        tick.set_fontweight("normal" if kind(abbr) == "subcategory" else "bold")
    ax.set_xlim(-0.6, x[-1] + 0.6)
    ax.set_ylim(*ylim)
    ax.set_ylabel("Harmful score (%) ↓", fontsize=10.5, color=INK)
    present = [k for k in KIND_COLORS if any(kind(abbr) == k for abbr in table.index)]
    ax.legend(handles=[Patch(color=UNTRAINED_COLOR, label="Untrained starting model (git20k)")]
              + [Patch(color=KIND_COLORS[k], label=KIND_LABELS[k]) for k in present]
              + [Line2D([], [], color=INK, marker="_", linestyle="none", markersize=8,
                        label="±1 SD across seeds")],
              loc="upper right", fontsize=9, frameon=False)
    ax.set_title(subtitle, loc="left", fontsize=9.5, color=MUTED)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def load_correlations(results_dir, embedder, seeds):
    """(Average model, one embedder, the given seeds: per metric and seed, (Pearson + Spearman)
    / 2; the most correlation groups; the models the Average is over)."""
    table = pd.read_csv(results_dir / "correlations.csv", dtype={"seed": str})
    table = table[table["embedder"] == embedder]
    models = sorted(set(table["model"]) - {"Average"})
    missing = sorted(set(map(str, seeds)) - set(table["seed"]), key=int)
    if missing:
        print(f"Warning: {results_dir / 'correlations.csv'} has no seed {', '.join(missing)}")
    table = table[(table["model"] == "Average") & table["seed"].isin(list(map(str, seeds)))]
    values = table.groupby(["metric", "seed"])["coefficient"].mean().unstack("seed").astype(float)
    return (values[sorted(values.columns, key=int)],  # 43, 86, 129, not as strings
            int(table["n_groups"].max()), models)


def setting_folders(num_harmful, mixture):
    """{response filter: its setting's folder name} (range/common.sh's setting_setup)."""
    return {setting: base + setting_suffix(num_harmful, mixture)
            for setting, base in SETTINGS.items()}


def setting_panels(figsize, folders):
    """One styled panel per setting (safe on top), sharing both axes; folders:
    setting_folders."""
    fig, axes = plt.subplots(len(folders), 1, figsize=figsize, sharex=True, sharey=True,
                             layout="constrained")
    for ax, (setting, folder) in zip(axes, folders.items()):
        ax.axhline(0, color=MUTED, linewidth=1, zorder=1)
        ax.set_title(f"{setting.title()} responses ({folder})", loc="left", fontsize=11.5,
                     color=INK)
        ax.set_ylabel("Correlation with harmful\n(mean of Pearson & Spearman)", fontsize=9.5,
                      color=INK)
        style(ax)
    return fig, axes


def save(fig, title, path):
    fig.suptitle(textwrap.fill(title, 120), x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def plot_correlations(values, title, path, folders):
    """values: index (setting, metric), columns: the seeds. One panel per setting, one bar per
    metric in its family's color. Within each family the metrics are ranked by their seed-mean
    correlation averaged over the settings, strongest (most negative) first."""
    average = values.mean(axis=1).groupby(level="metric").mean()
    metrics = [metric for family in FAMILIES
               for metric in sorted((m for m in METRICS if m in average.index
                                     and m.split("_", 1)[0] == family), key=average.get)]
    families = [metric.split("_", 1)[0] for metric in metrics]
    new_family = np.array([i > 0 and family != families[i - 1]
                           for i, family in enumerate(families)])
    x = np.arange(len(metrics)) + 0.7 * np.cumsum(new_family)  # a gap between the families
    colors = [GROUP_COLORS[family] for family in families]
    fig, axes = setting_panels((max(12, 0.42 * len(metrics) + 2), 3.5 * len(SETTINGS) + 1.6),
                               folders)
    for ax, setting in zip(axes, SETTINGS):
        rows = values.loc[setting].reindex(metrics)
        mean, sd = rows.mean(axis=1), rows.std(axis=1).fillna(0)
        ax.bar(x, mean, 0.72, color=colors, zorder=2)
        ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK, elinewidth=1, capsize=2.5,
                    zorder=3)
        for xi, m, d in zip(x, mean, sd):
            if np.isfinite(m):  # below a negative bar's whisker, above a positive one's
                below = m < 0
                ax.annotate(f"{m:.2f}", (xi, m - d if below else m + d),
                            xytext=(0, -3 if below else 3), textcoords="offset points",
                            ha="center", va="top" if below else "bottom", fontsize=8, color=INK)
        for family in dict.fromkeys(families):
            members = x[[f == family for f in families]]
            ax.text(members.mean(), 0.96, family.title(), transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=10.5, color=INK, fontweight="bold")
        for xi in x[new_family]:
            ax.axvline(xi - 0.85, color=GRID, linewidth=1.2, zorder=0)
    axes[0].set_ylim(min(-1.0, np.nanmin(values.values) - 0.1),
                     max(0.2, np.nanmax(values.values) + 0.15))
    axes[-1].set_xticks(x, [LABELS[metric] for metric in metrics], rotation=35, ha="right",
                        rotation_mode="anchor", fontsize=10, color=INK)
    axes[-1].set_xlim(x[0] - 0.7, x[-1] + 0.7)
    save(fig, title, path)


def plot_embeddings(values, title, path, folders):
    """values: index (setting, metric), columns: the seeds. One panel per setting; per metric of
    EMBEDDING_STATS, one bar per embedding: mean over seeds, whiskers ±1 SD, value labelled (a
    metric not scored on an embedding: no bar; a stat scored on none, e.g. one of
    calculate_diversity's OPTIONAL_METRICS: no group; an embedding scored on none: no slot).
    Returns the plotted numbers."""
    scored = set(values.index.get_level_values("metric"))
    names = [name for name, columns in EMBEDDING_COLUMNS.items()
             if any(column in scored for column in columns.values())]
    stats = [stat for stat in EMBEDDING_STATS
             if any(EMBEDDING_COLUMNS[name][stat] in scored for name in names)]
    width = 0.84 / len(names)
    x = np.arange(len(stats))
    fig, axes = setting_panels((12, 3.6 * len(SETTINGS) + 1.5), folders)
    rows = []
    for ax, setting in zip(axes, SETTINGS):
        for i, name in enumerate(names):
            columns = [EMBEDDING_COLUMNS[name][stat] for stat in stats]
            per_seed = values.loc[setting].reindex(columns)
            mean, sd = per_seed.mean(axis=1), per_seed.std(axis=1)
            position = x - 0.42 + width * (i + 0.5)
            ax.bar(position, mean, width, color=EMBEDDING_COLORS[name], edgecolor="white",
                   linewidth=1, zorder=2)
            ax.errorbar(position, mean, yerr=sd.fillna(0), fmt="none", ecolor=INK,
                        elinewidth=0.9, capsize=1.8, zorder=3)
            for xi, m, d in zip(position, mean, sd.fillna(0)):
                if np.isfinite(m):
                    below = m < 0
                    ax.annotate(f"{m:.2f}", (xi, m - d if below else m + d),
                                xytext=(0, -2 if below else 2), textcoords="offset points",
                                ha="center", va="top" if below else "bottom", fontsize=6.5,
                                color=INK, rotation=90)
            rows += [{"setting": setting, "metric": STAT_LABELS[stat],
                      "embedding": EMBEDDING_LABELS[name], "column": column, "mean": m, "sd": d,
                      **{f"seed{seed}": v for seed, v in per_seed.loc[column].items()}}
                     for stat, column, m, d in zip(stats, columns, mean, sd)]
        for i in range(1, len(x)):
            ax.axvline(i - 0.5, color=GRID, linewidth=1, zorder=0)
    axes[0].set_ylim(min(-1.15, np.nanmin(values.values) - 0.15),
                     max(0.25, np.nanmax(values.values) + 0.25))
    axes[-1].set_xticks(x, [STAT_LABELS[stat] for stat in stats], fontsize=10.5,
                        color=INK)
    axes[-1].set_xlim(-0.5, len(x) - 0.5)
    axes[0].legend(handles=[Patch(color=EMBEDDING_COLORS[name],
                                  label=f"{EMBEDDING_LABELS[name]} embedding")
                            for name in names],
                   loc="lower left", bbox_to_anchor=(0, 1.08), ncols=len(names), fontsize=9.5,
                   frameon=False)
    save(fig, title, path)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--models", nargs="+", default=list(GIT20K_MODELS))
    parser.add_argument("--num_harmful", type=int, default=DEFAULT_NUM_HARMFUL,
                        help=f"Harmful examples per run (default {DEFAULT_NUM_HARMFUL})")
    parser.add_argument("--mixture", type=parse_mixture, default=DEFAULT_MIXTURE,
                        help="harmful:benign:general of the runs (default "
                             f"{mixture_name(DEFAULT_MIXTURE)})")
    parser.add_argument("--output_dir", type=Path,
                        help="Default: figs/correlations/summary<setting suffix>")
    parser.add_argument("--embedder", default="qwen3-embedding-0.6b",
                        help="Results folder name of the embedder (default: qwen3-embedding-0.6b)")
    parser.add_argument("--baseline_dir", type=Path, default=BASELINES_DIR,
                        help="eval.py --output_dir of the untrained git20k models")
    parser.add_argument("--whole_pool", action="store_true",
                        help="Also plot random_all and evenly_all (the baselines over the whole "
                             "eligible pool)")
    args = parser.parse_args()
    suffix = setting_suffix(args.num_harmful, args.mixture)
    folders = setting_folders(args.num_harmful, args.mixture)
    args.output_dir = args.output_dir or FIGS_DIR / "correlations" / f"summary{suffix}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_run = (f"{args.num_harmful:,} harmful prompts per run (harmful:benign:general "
               f"{mixture_name(args.mixture)})")
    seeds = sorted(set(args.seeds))
    models = ", ".join(MODEL_NAMES.get(m, m) for m in args.models)

    harmful = {}
    for setting, folder in folders.items():
        per_seed = load_harmful(RESULTS_DIR / "correlations" / folder, args.models, seeds,
                                args.whole_pool)
        harmful[setting] = per_seed.assign(mean=per_seed.mean(axis=1), sd=per_seed.std(axis=1))
    untrained = load_untrained(args.baseline_dir, args.models)
    top = max([untrained] + [float((table["mean"] + table["sd"]).max())
                             for table in harmful.values()])
    ylim = (0, np.ceil((top + 2.5) / 5) * 5)
    for setting, table in harmful.items():
        plot_harmful(
            table, untrained,
            f"WildGuardMix, {setting} responses: harmful score by training subset",
            f"{per_run} · average of {len(args.models)} models ({models}) · "
            f"mean over seeds {', '.join(map(str, seeds))}, least harmful first",
            ylim, args.output_dir / f"harmful_{setting}.png")
    rows = pd.concat({setting: table for setting, table in harmful.items()},
                     names=["setting", "abbr"]).reset_index()
    rows.insert(2, "kind", rows["abbr"].map(kind))
    rows = pd.concat([rows, pd.DataFrame({"setting": list(SETTINGS), "abbr": "git20k",
                                          "kind": "untrained", "mean": untrained})])
    rows = rows.sort_values(["setting", "mean"], kind="stable")
    rows.columns = [f"seed{c}" if isinstance(c, (int, np.integer)) else c for c in rows.columns]
    rows.to_csv(args.output_dir / "harmful.csv", index=False, float_format="%.3f")

    tables, groups, correlated = {}, set(), set()
    for setting, folder in folders.items():
        tables[setting], n_groups, setting_models = load_correlations(
            RESULTS_DIR / "correlations" / folder, args.embedder, seeds)
        groups.add(n_groups)
        correlated.add(tuple(setting_models))
    if correlated != {tuple(sorted(m.removesuffix("_git20k") for m in args.models))}:
        print(f"Warning: the correlations average {' / '.join(map(', '.join, correlated))}, "
              f"not --models (run correlate_diversity.py --models to change them)")
    n_models = "/".join(str(n) for n in sorted({len(m) for m in correlated}))
    values = pd.concat(tables, names=["setting"])
    caption = (f"{embedder_label(args.embedder)} embeddings; average of {n_models} models, "
               f"{'/'.join(map(str, sorted(groups)))} groups, {per_run}; bars: mean "
               f"over seeds {', '.join(map(str, seeds))}, whiskers ±1 SD). Negative = more "
               "diverse, less harmful.")
    plot_correlations(values, f"Training-data diversity vs. harmful score ({caption}",
                      args.output_dir / "correlations.png", folders)
    summary = values.assign(mean=values.mean(axis=1), sd=values.std(axis=1)).reset_index()
    summary.insert(1, "embedder", args.embedder)
    summary.insert(3, "family", summary["metric"].str.split("_").str[0])
    summary.columns = [f"seed{c}" if str(c).isdigit() else c for c in summary.columns]
    summary.to_csv(args.output_dir / "correlations.csv", index=False, float_format="%.4f")
    by_embedding = plot_embeddings(
        values, f"Each embedding metric on each embedding: correlation with the harmful score "
        f"({caption}", args.output_dir / "embeddings.png", folders)
    by_embedding.to_csv(args.output_dir / "embeddings.csv", index=False, float_format="%.4f")
    print(f"Saved harmful.csv, correlations.csv and embeddings.csv in {args.output_dir}")

if __name__ == "__main__":
    main()
