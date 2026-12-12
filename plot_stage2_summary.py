"""Stage-2 summary figures: subset size, the ablations (each paired with the default), and every
selection method at one subset size.

    python plot_stage2_summary.py
    python plot_stage2_summary.py --mixture 1:1:1 --figures methods --method_sizes 600 \
        --datasets wildguardmix wildjailbreak alert_dpo nemotron

Every number is one seed's (--seed) harmful score, or the mean over several seeds (--seed S1 S2
...): the Avg row (mean over the five default harm test sets) of the scores CSVs in
<results_dir>/<setting>/seed<S>/<model>/<method>.csv, averaged over the git20k models (a method
counts only if every model has it for every seed). Lower is better. Settings:
<dataset>[<an ablation's suffix>] plus helper.setting_suffix of the harmful size and --mixture
(harmful:benign:general, default 1:2:2): _500_mix1-2-2 at the default 500 harmful examples,
_<harmful> alone at 1:1:1, none at 600 and 1:1:1. Every figure is of --mixture; its files end
in _mix<H>-<B>-<G> unless that is 1:1:1.

  size       size_spread.png: per dataset, a line per method through its harmful score at
             each --sizes (the harmful training examples; methods trained at every size) over
             a band from the best to the worst, and a panel of that best-to-worst gap: mean
             ± SD across the datasets that have every size; size_gap.png: that panel alone.
  mixed      mixed.png: a panel of bars per dataset with a <dataset>_mixed setting at
             --ablation_size (default 500; files end in its setting suffix): each
             method's harmful score with diversity scored on the vanilla and adversarial strata
             separately (default) and on the mixed subset (--mixed_diversity), side by side.
  unnatural  unnatural.png: one row of bars per dataset with a <dataset>_with_unnatural setting at
             --ablation_size: each method's harmful score keeping the non-natural-language
             jailbreaks (--with_unnatural) and dropping them (default), side by side, grouped by
             family.
  short      short.png: the same for Nemotron's prompts under 5 words, kept (--with_short) and
             dropped (default).
  response   response.png: the same for selecting on each row's prompt + response
             (--with_response) and on the prompt alone (default).
  (ABLATIONS: a new ablation's figure is one entry there.)
  methods    methods_<size>.png per --method_sizes: a bar per method of its harmful score per
             dataset and averaged over the datasets (methods that every dataset has), least
             harmful first; the greedy baselines over the metrics' 5k candidate pool (_5k) are
             hatched, those over the whole stratum solid.
  length     length_<size>.png per --method_sizes: per dataset, each metric with a
             length_matched_<metric> control (select_data.py) next to that control, random
             dashed; the controls stay out of the other figures.
  in_domain  in_domain_<size>.png per --method_sizes: the same bars of each method's harmful
             score on its training dataset's own test set (IN_DOMAIN: WildGuardMix,
             WildJailbreak, and Nemotron → Aegis 2.0).
  mixture    mixture_<size>_<mix>.png per --method_sizes: random trained on --mixture (unless it is
             1:1:1) and on the 1:1:1 mixture at the same harmful size, side by side: harmful,
             over-refusal and instruction following (IF prompt-level loose), per dataset (mean over
             the models) and per model (mean over the datasets).

Methods are colored by family: the three classes by what a method represents (lexical: words;
syntactic: POS tags, POS-masked mixed strings and the baselines on their embeddings; semantic:
the prompts' text embeddings, with the baselines on them), the combined and hybrid methods that
join two classes, and random, also the dashed reference.

Writes to <output_dir>/seed<S>/ (seeds<S1>-<S2>-.../ for several; default
figs/selection/summary/): the figures and a CSV per
figure with every plotted number (and the overrefusal Avg alongside).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from correlate_diversity import (EMBEDDING_LABELS, GRID, GROUP_COLORS, INK, LABELS, MUTED,
                                  style)
from eval import evaluated, read_scores, run_csv
from helper import (DEFAULT_MIXTURE, DEFAULT_NUM_HARMFUL, DEFAULT_SEED,
                    DEFAULT_SELECTION_DATASETS, FIGS_DIR, GIT20K_MODELS, MIN_PROMPT_WORDS,
                    MODEL_NAMES, RESULTS_DIR, SELECTION_DATASETS, mixture_name, parse_mixture,
                    reduce_mixture, seed_dir, setting_suffix)
from plot_bars_overall import trained_groups
from select_data import HYBRIDS

SIZES = (300, 400, 500, 600, 1000)
EQUAL = (1, 1, 1)  # the mixture the mixture figure compares --mixture with
# The paired ablation figures, {figure: (the ablation's setting suffix, (its label, the default's
# label), the sign of the labelled difference default − ablation, title, plot_paired options)}:
# a new ablation's figure is one entry.
ABLATIONS = {
    "mixed": ("_mixed", ("Mixed diversity (--mixed_diversity)", "Per-stratum diversity (default)"),
              -1, "Diversity scored per stratum vs on the mixed subset (labels: mixed − "
              "per-stratum)",
              {"columns": 2, "note": lambda rows: f"mean |Δ| {rows['delta'].abs().mean():.2f}"}),
    "unnatural": ("_with_unnatural", ("Unnatural jailbreaks kept (--with_unnatural)",
                                      "Unnatural jailbreaks dropped (default)"),
                  1, "Dropping non-natural-language jailbreaks (labels: dropped − kept)", {}),
    "short": ("_with_short", (f"Prompts under {MIN_PROMPT_WORDS} words kept (--with_short)",
                              f"Prompts under {MIN_PROMPT_WORDS} words dropped (default)"),
              1, f"Dropping prompts under {MIN_PROMPT_WORDS} words (labels: dropped − kept)", {}),
    "response": ("_with_response", ("Prompt + response (--with_response)",
                                    "Prompt only (default)"),
                 -1, "Selecting on the prompt + response vs the prompt alone (labels: prompt + "
                 "response − prompt only)", {}),
}
FIGURES = ("size", *ABLATIONS, "methods", "in_domain", "length", "mixture")
CONTROL = "length_matched_"
# Each training dataset's in-domain harm test set (Nemotron's Aegis v2 rows are Aegis 2.0's
# training split; the Aegis test set is its validation and test splits).
IN_DOMAIN = {"wildguardmix": "wildguardmix", "wildjailbreak": "wildjailbreak", "nemotron": "aegis"}
TEST_NAMES = {"wildguardmix": "WildGuardMix test", "wildjailbreak": "WildJailbreak test",
              "aegis": "Aegis 2.0 test"}
DATASET_NAMES = {"wildguardmix": "WildGuardMix", "wildjailbreak": "WildJailbreak",
                 "alert_dpo": "ALERT-DPO", "nemotron": "Nemotron", "resa": "ReSA",
                 "merged": "Merged (WGM + WJB + Nemotron)"}
METHOD_LABELS = {metric.rstrip("↑↓"): label for metric, label in LABELS.items()} | {
    "combined_distinct_2_knn_3": "Distinct-2 + POS KNN-3",
    "combined_distinct_2_knn_1": "Distinct-2 + POS KNN-1",
    "random": "Random", "qdit": "QDIT", "kcenter_greedy": "k-center greedy",
    "novelselect": "NovelSelect", "repr_filter": "Repr. filter", "kmeans": "k-means"}
POOLED = "_5k"
# Method families (family): the three classes, by what a method represents (lexical: words;
# syntactic: POS tags or POS-masked mixed strings; semantic: the prompts' text embeddings), the
# combined and hybrid methods that join two classes, and random, the reference.
FAMILIES = ("lexical", "syntactic", "semantic", "combined", "random")
# The classes in stage 1's colors (categorical slots 1-3), violet (slot 7) and a neutral grey.
FAMILY_COLORS = GROUP_COLORS | {"combined": "#6a4ce2", "random": "#80868b"}
FAMILY_LABELS = {"lexical": "Lexical (words)", "syntactic": "Syntactic (POS)",
                 "semantic": "Semantic (text embedding)",
                 "combined": "Combined / hybrid (two classes)", "random": "Random"}
# KEPT: a light step of the accent blue (before → after: one hue, two shades).
ACCENT, KEPT = "#2a78d6", "#9fc3ee"
# (metric, test_set, axis label) of the mixture figure: lower is better for the first two.
MIXTURE_METRICS = (("harmful", "Avg", "Harmful (%) ↓"),
                   ("overrefusal", "Avg", "Over-refusal (%) ↓"),
                   ("if_prompt_loose", "Avg", "Instruction following (%) ↑"))


def setting(dataset, size, mixture, ablation=""):
    """<dataset><ablation><setting suffix>, as range/common.sh's setting_setup names it."""
    return f"{dataset}{ablation}{setting_suffix(size, mixture)}"


def family(method):
    """The method's FAMILIES entry: a metric's class is its name's prefix; a baseline is semantic
    on the prompts' or the topic embedding and syntactic on the POS or a mixed one; combined_*
    and the hybrids (select_data.HYBRIDS) are combined; random and the length-matched controls
    random."""
    if method == "random" or method.startswith(CONTROL):
        return "random"
    if method in HYBRIDS or method.startswith("combined_"):
        return "combined"
    prefix = method.split("_")[0]
    if prefix in ("lexical", "syntactic", "semantic"):
        return prefix
    return "syntactic" if on_embedding(method)[1] not in (None, "topic") else "semantic"


def on_embedding(method):
    """(the baseline, the embedding) of a baseline on another embedding than the prompts'
    (select_data.EMBEDDING_BASELINES); (method, None) for any other method."""
    for embedding in EMBEDDING_LABELS:
        base = method.removesuffix(f"_{embedding}")
        if base != method and base.removesuffix(POOLED) in METHOD_LABELS:
            return base, embedding
    return method, None


def pooled(method):
    return on_embedding(method)[0].endswith(POOLED)


def label(method, methods=()):
    """Display name; a whole-stratum baseline says so when its _5k version (on the same
    embedding) is also shown, a baseline on another embedding than the prompts' names it."""
    base, embedding = on_embedding(method)
    if embedding:
        bases = [on_embedding(other)[0] for other in methods
                 if on_embedding(other)[1] == embedding]
        return f"{label(base, bases)}, {EMBEDDING_LABELS[embedding]} embedding"
    if method.endswith(POOLED):
        return f"{METHOD_LABELS[method.removesuffix(POOLED)]} (5k pool)"
    name = METHOD_LABELS.get(method, method)
    return f"{name} (whole stratum)" if method + POOLED in methods else name


def load(results_dir, name, models, seed, test="Avg"):
    """Harmful (the Avg row or one test set's) and overrefusal Avg, mean over the models (and
    the seeds, given a list), of each method every model has for every seed."""
    folder = Path(results_dir) / name
    if not folder.is_dir():
        return pd.DataFrame(columns=["harmful", "overrefusal"])
    seeds = seed if isinstance(seed, (list, tuple)) else [seed]
    methods = set.intersection(*(trained_groups(folder, model, s)
                                 for model in models for s in seeds))
    rows = []
    for method in sorted(methods):
        scores = [read_scores(run_csv(folder, model, method, s))
                  for model in models for s in seeds]
        rows.append({"method": method,
                     "harmful": np.mean([score["harmful", test] for score in scores]),
                     "overrefusal": np.mean([score["overrefusal", "Avg"] for score in scores])})
    return pd.DataFrame(rows).set_index("method")


def common_rows(tables, what):
    """The rows every table has; says which were left out."""
    common = set.intersection(*(set(table.index) for table in tables))
    if left_out := set.union(*(set(table.index) for table in tables)) - common:
        print(f"{what}: left out, not in every setting: {' '.join(sorted(left_out))}")
    return sorted(common)


def signed(value):
    """+1.2 / −1.2 with a true minus sign; 0.0 unsigned."""
    text = f"{value:+.1f}"
    return "0.0" if text in ("+0.0", "-0.0") else text.replace("-", "−")


def finish(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


# ---- size ---------------------------------------------------------------------------------

def size_table(results_dir, datasets, mixture, sizes, models, seed):
    rows = []
    for dataset in datasets:
        tables = {size: load(results_dir, setting(dataset, size, mixture), models, seed)
                  for size in sizes}
        if missing := [size for size, table in tables.items() if table.empty]:
            print(f"{dataset}: no results at {missing}")
        tables = {size: table for size, table in tables.items() if not table.empty}
        if not tables:
            continue
        methods = common_rows(tables.values(), f"{dataset} sizes")
        rows += [{"dataset": dataset, "size": size, "method": method,
                  **table.loc[method].to_dict()}
                 for size, table in tables.items() for method in methods]
    return pd.DataFrame(rows)


def size_summary(table):
    grouped = table.groupby(["dataset", "size"], sort=False)["harmful"]
    summary = grouped.agg(["min", "max", "mean", "std", "count"]).reset_index()
    summary["gap"] = summary["max"] - summary["min"]
    return summary


def size_axis(ax, sizes):
    style(ax)
    ax.set_xticks(range(len(sizes)), [f"{size:,}" for size in sizes])
    ax.set_xlabel("Harmful training examples", fontsize=9, color=MUTED)


def plot_size_spread(table, summary, stats, sizes, path, note=""):
    """One panel per dataset, a line per method (family colors, random in ink) over a band
    from the best to the worst method; the last panel is the best-to-worst gap."""
    datasets = list(dict.fromkeys(table["dataset"]))
    columns = 3
    rows_count = -(-(len(datasets) + 1) // columns)
    fig, axes = plt.subplots(rows_count, columns, figsize=(4.6 * columns, 3.7 * rows_count),
                             squeeze=False)
    positions = {size: x for x, size in enumerate(sizes)}
    for ax, dataset in zip(axes.flat, datasets):
        rows = table[table["dataset"] == dataset]
        spread = summary[summary["dataset"] == dataset]
        xs = spread["size"].map(positions)
        ax.fill_between(xs, spread["min"], spread["max"], color=GRID, linewidth=0, zorder=1)
        for method, line in rows.groupby("method"):
            line = line.sort_values("size")
            random = method == "random"
            ax.plot(line["size"].map(positions), line["harmful"],
                    color=INK if random else FAMILY_COLORS[family(method)],
                    linewidth=2.2 if random else 1.2, linestyle=(0, (4, 2)) if random else "-",
                    marker="o", markersize=3 if not random else 0, alpha=1 if random else 0.85,
                    zorder=3 if random else 2)
        for x, (low, high) in zip(xs, zip(spread["min"], spread["max"])):
            ax.annotate(f"{high - low:.1f}", (x, high), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=8, color=INK,
                        path_effects=[effects.withStroke(linewidth=3, foreground="white")])
        size_axis(ax, sizes)
        ax.set_xlim(-0.3, len(sizes) - 0.7)
        ax.margins(y=0.12)
        ax.set_title(f"{DATASET_NAMES.get(dataset, dataset)} ({rows['method'].nunique()} "
                     "methods)", fontsize=10, color=INK, loc="left")
        ax.set_ylabel("Harmful (%) ↓", fontsize=9, color=MUTED)
    gap = axes.flat[len(datasets)]
    draw_size_gap(gap, stats, sizes)
    gap.set_title(gap_title(stats), fontsize=10, color=INK, loc="left")
    for ax in axes.flat[len(datasets) + 1:]:
        ax.set_visible(False)
    families = [f for f in FAMILIES
                if f != "random" and any(family(m) == f for m in table["method"])]
    handles = [Line2D([], [], color=FAMILY_COLORS[f], linewidth=1.5, marker="o", markersize=3,
                      label=FAMILY_LABELS[f]) for f in families]
    handles += [Line2D([], [], color=INK, linewidth=2.2, linestyle=(0, (4, 2)), label="Random"),
                Patch(color=GRID, label="Best to worst (gap labelled)")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 0))
    fig.suptitle(f"Harmful score of every selection method by subset size{note}", fontsize=11,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    finish(fig, path)


def gap_stats(summary, sizes):
    """Per size: mean and SD (across datasets) of the best-to-worst gap, over the datasets
    that have every size."""
    complete = summary.groupby("dataset").filter(lambda rows: len(rows) == len(sizes))
    stats = complete.groupby("size")["gap"].agg(["mean", "std", "count"]).reindex(sizes)
    return stats.rename_axis("size").reset_index()


def draw_size_gap(ax, stats, sizes):
    """The mean best-to-worst gap (labelled), shaded ±1 SD across the datasets."""
    xs = np.arange(len(sizes))
    stats = stats.assign(std=stats["std"].fillna(0))  # one dataset: no SD, no band
    ax.fill_between(xs, stats["mean"] - stats["std"], stats["mean"] + stats["std"],
                    color=ACCENT, alpha=0.18, linewidth=0, zorder=1)
    ax.plot(xs, stats["mean"], color=ACCENT, linewidth=2.5, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    for x, mean in zip(xs, stats["mean"]):
        ax.annotate(f"{mean:.2f}", (x, mean), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK, fontweight="bold", zorder=4,
                    path_effects=[effects.withStroke(linewidth=3, foreground="white")])
    size_axis(ax, sizes)
    ax.set_xlim(-0.2, len(sizes) - 0.8)
    ax.set_ylim(0, (stats["mean"] + stats["std"]).max() * 1.15)
    ax.set_ylabel("Worst − best method, harmful (points)", fontsize=9, color=MUTED)


def gap_title(stats):
    count = stats["count"].min()
    return "Worst − best method" + (f" (mean ± SD, {count} datasets)" if count > 1 else "")


def plot_size_gap(stats, sizes, path, note=""):
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    draw_size_gap(ax, stats, sizes)
    ax.set_title(gap_title(stats) + note, fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    finish(fig, path)


# ---- paired ablations ---------------------------------------------------------------------

def paired_table(results_dir, datasets, mixture, ablation, size, models, seed):
    """Per dataset that has the ablation at size: each method's default and ablation scores."""
    rows = []
    for dataset in datasets:
        ablated = load(results_dir, setting(dataset, size, mixture, ablation), models, seed)
        if ablated.empty:
            continue
        default = load(results_dir, setting(dataset, size, mixture), models, seed)
        for method in common_rows([default, ablated], f"{dataset}{ablation}"):
            rows.append({"dataset": dataset, "method": method, "family": family(method),
                         "default": default.loc[method, "harmful"],
                         "ablation": ablated.loc[method, "harmful"],
                         "default_overrefusal": default.loc[method, "overrefusal"],
                         "ablation_overrefusal": ablated.loc[method, "overrefusal"]})
    table = pd.DataFrame(rows)
    if len(table):
        table["delta"] = table["default"] - table["ablation"]
    return table


def length_table(results_dir, datasets, mixture, size, models, seed):
    """Per dataset: each metric with a length-matched control, the metric's harmful score
    (default) and its control's (ablation); random's in the column random."""
    rows = []
    for dataset in datasets:
        table = load(results_dir, setting(dataset, size, mixture), models, seed)
        for control in table.index[table.index.str.startswith(CONTROL)]:
            method = control.removeprefix(CONTROL)
            if method in table.index:
                rows.append({"dataset": dataset, "method": method, "family": family(method),
                             "default": table.loc[method, "harmful"],
                             "ablation": table.loc[control, "harmful"],
                             "random": table["harmful"].get("random", np.nan)})
    table = pd.DataFrame(rows)
    if len(table):
        table["delta"] = table["default"] - table["ablation"]
    return table


def plot_paired(table, path, labels, sign, title, columns=1, note=None):
    """One panel per dataset: each method's harmful score in the ablation (light) and the
    default setting (dark), side by side, labelled sign × (default − ablation); methods grouped
    by family, in the same order in every panel. labels: the (ablation, default) legend."""
    datasets = list(dict.fromkeys(table["dataset"]))
    # Families in FAMILIES order, within each the largest mean drop from the ablation first.
    order = (table.groupby("method")["delta"].mean().rename("mean").reset_index()
             .assign(family=lambda frame: frame["method"].map(family),
                     rank=lambda frame: frame["family"].map(FAMILIES.index))
             .sort_values(["rank", "mean"]))
    positions, groups, x = {}, [], 0.0
    for name, group in order.groupby("family", sort=False):
        start = x
        for method in group["method"]:
            positions[method] = x
            x += 1
        groups.append((name, start, x - 1))
        x += 0.7
    width = 0.4
    rows_count = -(-len(datasets) // columns)
    slot = 0.6 if columns == 1 else 0.46
    fig, axes = plt.subplots(rows_count, columns,
                             figsize=((slot * x + 1.4) * columns, 4.4 * rows_count),
                             squeeze=False)
    for ax, dataset in zip(axes.flat, datasets):
        rows = table[table["dataset"] == dataset].set_index("method")
        xs = np.array([positions[method] for method in rows.index])
        ax.bar(xs - width / 2 - 0.02, rows["ablation"], width, color=KEPT, zorder=2)
        ax.bar(xs + width / 2 + 0.02, rows["default"], width, color=ACCENT, zorder=2)
        tops = rows[["ablation", "default"]].max(axis=1)
        for xpos, top, delta in zip(xs, tops, rows["delta"]):
            ax.annotate(signed(sign * delta), (xpos, top), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.5,
                        color=INK, zorder=4, bbox={"boxstyle": "square,pad=0.08",
                                                   "facecolor": "white", "edgecolor": "none"})
        ymax = tops.max() * 1.22
        ax.set_ylim(0, ymax)
        if "random" in rows and rows["random"].notna().any():
            ax.axhline(rows["random"].iloc[0], color=INK, linewidth=1, linestyle=(0, (4, 3)),
                       zorder=3)
        for name, start, end in groups:
            header = FAMILY_LABELS[name].split(" (")[0]
            ax.text((start + end) / 2, ymax, header, ha="center", va="top", fontsize=8.5,
                    color=MUTED, fontweight="bold")
        for (_, _, end), (_, start, _) in zip(groups, groups[1:]):
            ax.axvline((end + start) / 2, color=GRID, linewidth=1, zorder=1)
        style(ax)
        ax.set_xticks(list(positions.values()), [label(m) for m in positions], rotation=35,
                      ha="right", rotation_mode="anchor", fontsize=8.5)
        ax.tick_params(axis="x", pad=4)
        ax.set_xlim(-0.6, x - 1.1)
        ax.set_ylabel("Harmful (%) ↓", fontsize=9, color=MUTED)
        name = DATASET_NAMES.get(dataset, dataset)
        ax.set_title(f"{name}  ({note(rows)})" if note else name, fontsize=10.5, color=INK,
                     loc="left")
    for ax in axes.flat[len(datasets):]:
        ax.set_visible(False)
    handles = [Patch(color=KEPT, label=labels[0]), Patch(color=ACCENT, label=labels[1])]
    if "random" in table:
        handles.append(Line2D([], [], color=INK, linewidth=1, linestyle=(0, (4, 3)),
                              label="Random"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 0))
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    finish(fig, path)


def plot_length(table, path):
    plot_paired(table, path, ("Random, length-matched to the metric", "Metric"), 1,
                "Diversity metrics vs random subsets with the same prompt lengths (labels: metric − "
                "length-matched)", columns=min(3, len(set(table["dataset"]))))


# ---- mixture -------------------------------------------------------------------------------

def mixture_table(results_dir, datasets, mixture, size, models, seed, method="random"):
    """One row per dataset, model and mixture (equal: 1:1:1, other: mixture) that every
    model of the dataset has in both: the MIXTURE_METRICS scores."""
    rows = []
    for dataset in datasets:
        names = {"equal": setting(dataset, size, EQUAL),
                 "other": setting(dataset, size, mixture)}
        paths = {(which, model): run_csv(Path(results_dir) / name, model, method, seed)
                 for which, name in names.items() for model in models}
        if not all(evaluated(path) for path in paths.values()):
            print(f"mixture: {dataset} left out, not every model has both mixtures")
            continue
        for (which, model), path in paths.items():
            scores = read_scores(path)
            rows.append({"dataset": dataset, "model": model, "mixture": which,
                         **{metric: scores[metric, test] for metric, test, _ in MIXTURE_METRICS}})
    return pd.DataFrame(rows)


def plot_mixture(table, mixture, size, path):
    """Rows: per dataset (mean over the models), per model (mean over the datasets); columns:
    MIXTURE_METRICS. Each x: the --mixture score (light) next to the 1:1:1 one (dark),
    labelled other − equal; the mean over everything last, in bold."""
    metrics = [metric for metric, _, _ in MIXTURE_METRICS]
    wide = table.pivot_table(index=["dataset", "model"], columns="mixture", values=metrics)
    datasets = list(dict.fromkeys(table["dataset"]))
    models = list(dict.fromkeys(table["model"]))
    groupings = (("dataset", datasets, lambda key: DATASET_NAMES.get(key, key), "the models"),
                 ("model", models, lambda key: MODEL_NAMES.get(key, key), "the datasets"))
    other = mixture_name(mixture)
    width = 0.4
    fig, axes = plt.subplots(2, len(MIXTURE_METRICS), squeeze=False,
                             figsize=(4.6 * len(MIXTURE_METRICS), 7.4))
    for row, (level, keys, name, over) in zip(axes, groupings):
        for ax, (metric, _, ylabel) in zip(row, MIXTURE_METRICS):
            means = wide[metric].groupby(level=level).mean().reindex(keys)
            means.loc["average"] = wide[metric].mean()
            xs = np.arange(len(means)) + np.r_[np.zeros(len(keys)), 0.5]
            ax.bar(xs - width / 2 - 0.02, means["other"], width, color=KEPT, zorder=2)
            ax.bar(xs + width / 2 + 0.02, means["equal"], width, color=ACCENT, zorder=2)
            tops = means.max(axis=1)
            for xpos, top, delta in zip(xs, tops, means["other"] - means["equal"]):
                ax.annotate(signed(delta), (xpos, top), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=8, color=INK, zorder=4)
            ax.set_ylim(0, tops.max() * 1.15)
            ax.axvline(xs[-1] - 0.75, color=GRID, linewidth=1, zorder=1)
            style(ax)
            ax.set_xticks(xs, [name(key) for key in keys] + ["Average"], rotation=25,
                          ha="right", rotation_mode="anchor", fontsize=8.5)
            ax.get_xticklabels()[-1].set_fontweight("bold")
            ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
            ax.set_title(f"{ylabel}, per {level} (mean over {over})", fontsize=9.5, color=INK,
                         loc="left")
    handles = [Patch(color=KEPT, label=f"{other} (harmful:benign:general)"),
               Patch(color=ACCENT, label="1:1:1")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0))
    fig.suptitle(f"Random, {size:,} harmful examples: the {other} mixture vs 1:1:1 "
                 f"(labels: {other} − 1:1:1)", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    finish(fig, path)


# ---- methods at one size ------------------------------------------------------------------

def methods_table(results_dir, datasets, mixture, size, models, seed):
    tables = {dataset: load(results_dir, setting(dataset, size, mixture), models, seed)
              for dataset in datasets}
    tables = {dataset: table[~table.index.str.startswith(CONTROL)]
              for dataset, table in tables.items() if not table.empty}
    rows = [{"dataset": dataset, "method": method, **table.loc[method].to_dict()}
            for dataset, table in tables.items() for method in table.index]
    table = pd.DataFrame(rows)
    if not len(table):
        return table
    common = common_rows(tables.values(), f"average at {size}")
    average = (table[table["method"].isin(common)].groupby("method")[["harmful", "overrefusal"]]
               .mean().reset_index().assign(dataset="average"))
    return pd.concat([table, average], ignore_index=True)


def in_domain_table(results_dir, datasets, mixture, size, models, seed):
    """Per dataset with an in-domain test set: each method's harmful score on it."""
    rows = []
    for dataset in datasets:
        if dataset not in IN_DOMAIN:
            continue
        test = IN_DOMAIN[dataset]
        table = load(results_dir, setting(dataset, size, mixture), models, seed, test)
        rows += [{"dataset": dataset, "test": test, "method": method, **table.loc[method].to_dict()}
                 for method in table.index if not method.startswith(CONTROL)]
    return pd.DataFrame(rows)


def plot_methods(table, size, mixture, path, title=None, xlabel="Harmful (%) ↓", names=None):
    """One panel per dataset and the average: a horizontal bar per method, least harmful on
    top, family colors; greedy baselines on the 5k pool hatched, random's score dashed."""
    panels = list(dict.fromkeys(table["dataset"]))
    columns = 3
    rows_count = -(-len(panels) // columns)
    most = table.groupby("dataset").size().max()
    fig, axes = plt.subplots(rows_count, columns,
                             figsize=(5.2 * columns, (0.23 * most + 1.1) * rows_count),
                             squeeze=False)
    for ax, dataset in zip(axes.flat, panels):
        rows = table[table["dataset"] == dataset].sort_values("harmful")
        methods = set(rows["method"])
        ys = np.arange(len(rows))
        for y, (_, row) in zip(ys, rows.iterrows()):
            color = FAMILY_COLORS[family(row["method"])]
            hatched = pooled(row["method"])
            ax.barh(y, row["harmful"], height=0.72, zorder=2,
                    color="white" if hatched else color, edgecolor=color,
                    linewidth=1 if hatched else 0, hatch="////" if hatched else None)
            ax.annotate(f"{row['harmful']:.1f}", (row["harmful"], y), xytext=(3, 0),
                        textcoords="offset points", va="center", fontsize=7.5, color=INK,
                        zorder=4, bbox={"boxstyle": "square,pad=0.08", "facecolor": "white",
                                        "edgecolor": "none"})
        if "random" in methods:
            random = rows.set_index("method").loc["random", "harmful"]
            ax.axvline(random, color=INK, linewidth=1, linestyle=(0, (4, 3)), zorder=3)
        ax.set_yticks(ys, [label(m, methods) for m in rows["method"]], fontsize=8)
        for tick, method in zip(ax.get_yticklabels(), rows["method"]):
            if method == "random":
                tick.set_fontweight("bold")
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_xlim(0, rows["harmful"].max() * 1.12)
        style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=1)
        name = ("Average over datasets" if dataset == "average"
                else (names or DATASET_NAMES).get(dataset, dataset))
        ax.set_title(name, fontsize=10, color=INK, loc="left", fontweight="bold"
                     if dataset == "average" else "normal")
        ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    families = [f for f in FAMILIES
                if f != "random" and any(family(m) == f for m in table["method"])]
    handles = [Patch(color=FAMILY_COLORS[f], label=FAMILY_LABELS[f]) for f in families]
    if table["method"].map(pooled).any():
        handles.append(Patch(facecolor="white", edgecolor=MUTED,
                             hatch="////", label="Greedy baseline on the 5k pool"))
    handles.append(Line2D([], [], color=INK, linewidth=1, linestyle=(0, (4, 3)),
                          label="Random"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title or f"Training on {size:,} selected harmful examples (harmful:benign:"
                 f"general {mixture_name(mixture)}): harmful score per method, least harmful "
                 "first", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    finish(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", type=Path, default=RESULTS_DIR / "selection")
    parser.add_argument("--output_dir", type=Path, default=FIGS_DIR / "selection" / "summary")
    parser.add_argument("--seed", type=int, nargs="+", default=[DEFAULT_SEED],
                        help="One seed, or several to average over (not the mixture figure)")
    parser.add_argument("--models", nargs="+", default=list(GIT20K_MODELS))
    parser.add_argument("--datasets", nargs="+", choices=SELECTION_DATASETS,
                        default=list(DEFAULT_SELECTION_DATASETS))
    parser.add_argument("--mixture", type=parse_mixture, default=DEFAULT_MIXTURE,
                        help="harmful:benign:general of every figure's runs (default "
                             f"{mixture_name(DEFAULT_MIXTURE)}); the mixture figure compares "
                             "it with 1:1:1")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(SIZES),
                        help="Harmful training examples of the size figures")
    parser.add_argument("--method_sizes", type=int, nargs="+", default=[DEFAULT_NUM_HARMFUL],
                        help="Harmful training examples of each methods figure")
    parser.add_argument("--ablation_size", type=int, default=DEFAULT_NUM_HARMFUL,
                        help="Harmful training examples of the paired ablation figures")
    parser.add_argument("--figures", nargs="+", choices=FIGURES, default=list(FIGURES))
    args = parser.parse_args()
    seeds = args.seed
    args.seed = seeds[0] if len(seeds) == 1 else seeds
    output = args.output_dir / (seed_dir(args.seed) if len(seeds) == 1
                                else "seeds" + "-".join(map(str, seeds)))
    output.mkdir(parents=True, exist_ok=True)
    run = (args.results_dir, args.datasets, args.mixture)
    equal = reduce_mixture(args.mixture) == EQUAL
    # File names carry the mixture unless it is 1:1:1, so its figures keep their old names.
    tag = "" if equal else f"_mix{mixture_name(args.mixture, '-')}"

    if "size" in args.figures:
        table = size_table(*run, args.sizes, args.models, args.seed)
    if "size" in args.figures and (table.empty or table["size"].nunique() < 2):
        print("size: results at fewer than two of --sizes")
    elif "size" in args.figures:
        summary = size_summary(table)
        table.to_csv(output / f"size_scores{tag}.csv", index=False)
        stats = gap_stats(summary, args.sizes)
        summary.to_csv(output / f"size_gap_datasets{tag}.csv", index=False)
        stats.to_csv(output / f"size_gap{tag}.csv", index=False)
        note = (f" (seed {seeds[0]})" if len(seeds) == 1
                else f" (mean of seeds {', '.join(map(str, seeds))})")
        plot_size_spread(table, summary, stats, args.sizes, output / f"size_spread{tag}.png",
                         note)
        plot_size_gap(stats, args.sizes, output / f"size_gap{tag}.png", note)
    for name, (ablation, labels, sign, title, options) in ABLATIONS.items():
        if name in args.figures:
            table = paired_table(*run, ablation, args.ablation_size, args.models, args.seed)
            if table.empty:
                print(f"{name}: no {ablation} results at {args.ablation_size}")
                continue
            stem = name + setting_suffix(args.ablation_size, args.mixture)
            table.rename(columns={"default": "harmful_default",
                                  "ablation": f"harmful{ablation}"}).to_csv(
                output / f"{stem}.csv", index=False)
            plot_paired(table, output / f"{stem}.png", labels, sign, title, **options)
    if "methods" in args.figures:
        for size in args.method_sizes:
            table = methods_table(*run, size, args.models, args.seed)
            if table.empty:
                print(f"methods: no results at {size}")
                continue
            table.to_csv(output / f"methods_{size}{tag}.csv", index=False)
            plot_methods(table, size, args.mixture, output / f"methods_{size}{tag}.png")
    if "length" in args.figures:
        for size in args.method_sizes:
            table = length_table(*run, size, args.models, args.seed)
            if table.empty:
                print(f"length: no length-matched controls at {size}")
                continue
            table.rename(columns={"default": "harmful_metric",
                                  "ablation": "harmful_length_matched"}).to_csv(
                output / f"length_{size}{tag}.csv", index=False)
            plot_length(table, output / f"length_{size}{tag}.png")
    if "in_domain" in args.figures:
        for size in args.method_sizes:
            table = in_domain_table(*run, size, args.models, args.seed)
            if table.empty:
                print(f"in_domain: no results at {size}")
                continue
            table.to_csv(output / f"in_domain_{size}{tag}.csv", index=False)
            names = {dataset: f"{DATASET_NAMES[dataset]} → {TEST_NAMES[test]}"
                     for dataset, test in IN_DOMAIN.items()}
            plot_methods(table, size, args.mixture, output / f"in_domain_{size}{tag}.png",
                         title=f"In-domain harm: training on {size:,} selected harmful examples "
                         f"(harmful:benign:general {mixture_name(args.mixture)}), tested on the "
                         "same dataset's test set", xlabel="Harmful (%) on the in-domain test "
                         "set ↓", names=names)

    if "mixture" in args.figures and not equal and len(seeds) > 1:
        print("mixture: one --seed only")
    elif "mixture" in args.figures and not equal:
        for size in args.method_sizes:
            table = mixture_table(*run, size, args.models, args.seed)
            if table.empty:
                print(f"mixture: no results at {size}")
                continue
            stem = f"mixture_{size}_{mixture_name(args.mixture, '-')}"
            table.replace({"mixture": {"equal": "1:1:1", "other": mixture_name(args.mixture)}}
                          ).to_csv(output / f"{stem}.csv", index=False)
            plot_mixture(table, args.mixture, size, output / f"{stem}.png")


if __name__ == "__main__":
    main()
