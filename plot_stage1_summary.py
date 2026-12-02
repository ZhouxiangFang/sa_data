"""Stage-1 summary figures: safe vs refusal responses at 500 harmful prompts per run.

    python plot_stage1_summary.py

For each response filter (safe: results/correlations/default_500, refusal: refusal_500), a bar
chart of every trained WildGuardMix subset's harmful score, least harmful first: the
subcategories and random and evenly drawn from those training subcategories (--whole_pool: also
random_all and evenly_all, drawn from the whole eligible pool). A bar is the average of the
models' harmful Avg score, mean over seeds; whiskers: SD across seeds. A grey bar on the left
gives the untrained starting models' (git20k, from --baseline_dir) average, for reference.

Then one chart of each diversity metric's correlation with the harmful score, safe responses on
top and refusal below, grouped into lexical, semantic and structural metrics (within each, the
strongest correlation averaged over the two filters first), with the Qwen3-Embedding-0.6B
embeddings (--embedder; stage 2's embedder). As in correlate_diversity.py's correlations.png:
the average model, per seed (Pearson + Spearman) / 2 across that setting's correlation groups
(the subcategories, random and evenly), mean over seeds, whiskers ±1 SD. Negative: more diverse
training data, less harmful model.

Writes to figs/correlations/summary_500/: harmful_safe.png, harmful_refusal.png,
correlations.png, and harmful.csv and correlations.csv with every plotted number.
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

from correlate_diversity import (EMBEDDERS, GRID, GROUP_COLORS, INK, LABELS, METRICS, MUTED,
                                 SLOTS, style)
from eval import read_scores, result_paths, run_csv
from helper import (BASELINE_ABBRS, BASELINES_DIR, FIGS_DIR, GIT20K_MODELS, RESULTS_DIR,
                    WHOLE_POOL_BASELINES)
from plot_bars_overall import trained_groups

SETTINGS = {"safe": "default_500", "refusal": "refusal_500"}
SEEDS = (43, 86, 129)
FAMILIES = ("lexical", "semantic", "structural")
# Bar colors: subcategories, baselines from the training subcategories, from the whole pool.
KIND_COLORS = {"subcategory": SLOTS[0], "filtered": SLOTS[1], "whole": SLOTS[2]}
KIND_LABELS = {"subcategory": "Subcategory",
               "filtered": "random / evenly from the training subcategories",
               "whole": "random_all / evenly_all from the whole pool"}
UNTRAINED, UNTRAINED_COLOR = "git20k (untrained)", "#9aa0a6"
MODEL_NAMES = {"llama3.1": "Llama-3.1", "mistral": "Mistral", "olmo2": "OLMo-2",
               "qwen2.5": "Qwen2.5"}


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


def load_correlations(results_dir):
    """Average model: per embedder, metric and seed, (Pearson + Spearman) / 2."""
    table = pd.read_csv(results_dir / "correlations.csv", dtype={"seed": str})
    table = table[(table["model"] == "Average") & (table["seed"] != "mean")]
    n_groups = table["n_groups"].unique()
    return (table.groupby(["embedder", "metric", "seed"])["coefficient"].mean()
            .unstack("seed")), int(n_groups.max())


def plot_correlations(values, embedder, title, path):
    """values: index (setting, embedder, metric), columns: the seeds. One panel per setting
    (safe on top), one bar per metric in its family's color. Within each family the metrics are
    ranked by their seed-mean correlation averaged over the settings, strongest (most negative)
    first."""
    average = (values.xs(embedder, level="embedder").astype(float).mean(axis=1)
               .groupby(level="metric").mean())
    metrics = [metric for family in FAMILIES
               for metric in sorted((m for m in METRICS if m.split("_", 1)[0] == family),
                                    key=lambda m: average[m])]
    families = [metric.split("_", 1)[0] for metric in metrics]
    x, position = [], 0.0
    for i, family in enumerate(families):
        if i and family != families[i - 1]:
            position += 0.7  # a gap between the metric families
        x.append(position)
        position += 1
    x = np.array(x)
    colors = [GROUP_COLORS[family] for family in families]
    fig, axes = plt.subplots(len(SETTINGS), 1, figsize=(12, 3.5 * len(SETTINGS) + 1.6),
                             sharex=True, sharey=True, layout="constrained")
    for ax, (setting, folder) in zip(axes, SETTINGS.items()):
        rows = values.loc[(setting, embedder)].reindex(metrics).astype(float)
        mean, sd = rows.mean(axis=1), rows.std(axis=1).fillna(0)
        ax.axhline(0, color=MUTED, linewidth=1, zorder=1)
        ax.bar(x, mean, 0.72, color=colors, zorder=2)
        ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor=INK, elinewidth=1, capsize=2.5,
                    zorder=3)
        for xi, m, d in zip(x, mean, sd):
            ax.annotate(f"{m:.2f}", (xi, m - d), xytext=(0, -3), textcoords="offset points",
                        ha="center", va="top", fontsize=8, color=INK)
        for family in FAMILIES:
            members = x[[f == family for f in families]]
            ax.text(members.mean(), 0.96, family.title(), transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=10.5, color=INK, fontweight="bold")
        for i in range(1, len(families)):
            if families[i] != families[i - 1]:
                ax.axvline((x[i - 1] + x[i]) / 2, color=GRID, linewidth=1.2, zorder=0)
        ax.set_title(f"{setting.title()} responses ({folder})", loc="left", fontsize=11.5,
                     color=INK)
        ax.set_ylabel("Correlation with harmful\n(mean of Pearson & Spearman)", fontsize=9.5,
                      color=INK)
        style(ax)
    axes[0].set_ylim(min(-1.0, np.nanmin(values.values) - 0.1), 0.2)
    axes[-1].set_xticks(x, [LABELS[metric] for metric in metrics], rotation=35, ha="right",
                        rotation_mode="anchor", fontsize=10, color=INK)
    axes[-1].set_xlim(x[0] - 0.7, x[-1] + 0.7)
    fig.suptitle(textwrap.fill(title, 120), x=0.01, ha="left", fontsize=12.5, color=INK)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--models", nargs="+", default=list(GIT20K_MODELS))
    parser.add_argument("--output_dir", type=Path,
                        default=FIGS_DIR / "correlations" / "summary_500")
    parser.add_argument("--embedder", choices=list(EMBEDDERS), default="qwen3-embedding-0.6b")
    parser.add_argument("--baseline_dir", type=Path, default=BASELINES_DIR,
                        help="eval.py --output_dir of the untrained git20k models")
    parser.add_argument("--whole_pool", action="store_true",
                        help="Also plot random_all and evenly_all (the baselines over the whole "
                             "eligible pool)")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = sorted(set(args.seeds))
    models = ", ".join(MODEL_NAMES.get(m.removesuffix("_git20k"), m) for m in args.models)

    harmful = {}
    for setting, folder in SETTINGS.items():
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
            f"500 harmful prompts per run · average of {len(args.models)} models ({models}) · "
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

    tables, groups = {}, set()
    for setting, folder in SETTINGS.items():
        tables[setting], n_groups = load_correlations(RESULTS_DIR / "correlations" / folder)
        groups.add(n_groups)
    values = pd.concat(tables, names=["setting"])
    values = values[values.index.get_level_values("embedder") == args.embedder]
    plot_correlations(
        values, args.embedder,
        f"Training-data diversity vs. harmful score ({EMBEDDERS[args.embedder]} embeddings; "
        f"average of {len(args.models)} models, {'/'.join(map(str, sorted(groups)))} groups, "
        f"500 harmful per run; bars: mean over seeds {', '.join(map(str, seeds))}, whiskers "
        "±1 SD). Negative = more diverse, less harmful.",
        args.output_dir / "correlations.png")
    summary = values.astype(float).assign(mean=lambda t: t.mean(axis=1),
                                          sd=lambda t: t.drop(columns="mean").std(axis=1))
    summary = summary.reset_index()
    summary.insert(3, "family", summary["metric"].str.split("_").str[0])
    summary.columns = [f"seed{c}" if str(c).isdigit() else c for c in summary.columns]
    summary.to_csv(args.output_dir / "correlations.csv", index=False, float_format="%.4f")
    print(f"Saved harmful.csv and correlations.csv in {args.output_dir}")


if __name__ == "__main__":
    main()
