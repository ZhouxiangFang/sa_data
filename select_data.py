"""Stage 2: select a diverse harmful training subset from one safety dataset.

    python select_data.py --cache_dir $SELECTION_CACHE --dataset wildjailbreak --seed 43
    python select_data.py --cache_dir $SELECTION_CACHE --dataset wildguardmix --response_label_filter refusal
    python select_data.py --cache_dir $SELECTION_CACHE --dataset alert_dpo --methods semantic_vendi random

Datasets: harmful prompts with a safe response, split into vanilla and adversarial strata. Prompts
equal to a test prompt (including opt-in test sets, case and spaces ignored), prompts of
--max_length or more tokens, the jailbreak types whose prompts are not natural language (unnatural:
POS tags cannot describe them; --with_unnatural keeps them, an ablation) and Nemotron's prompts
under helper.MIN_PROMPT_WORDS (5) words, split on whitespace (mostly chat fragments out of context;
--with_short keeps them, an ablation) are dropped; nothing else is (rows with the same prompt and
response stay separate rows, and each can be selected once), except in merged, which keeps each
prompt once. Unnatural: ALERT-DPO's token_manipulation; Nemotron sdg_jailbreaks' encoding and
typos techniques (its adversarial_persona); and in every dataset any prompt wholly hex, base64 or
URL encoded (only Nemotron's sdg_sscr has some).
  wildguardmix   WildGuardMix train: response labeled unharmful (--response_label_filter
                 refusal: also labeled a refusal); strata from its adversarial flag
  wildjailbreak  WildJailbreak train: vanilla_harmful / adversarial_harmful and their completions
  alert_dpo      ALERT-DPO: alert_dpo (vanilla) / alert_dpo_adversarial, the chosen response
  nemotron       Nemotron-SFT-Safety-v2, English rows with a refusal policy (the final answer,
                 no reasoning); strata by prompt source (NEMOTRON_STRATA)
  resa           ReSA train: vanilla_harmful / adversarial_harmful, the response's final answer
                 (the text after </think>, without the Answer-Then-Check reasoning)
  merged         the wildguardmix, wildjailbreak and nemotron pools (MERGED_SOURCES, each with
                 its own filters), every prompt once (case and spaces ignored): within a source
                 its first row, across sources one source's row at random (MERGED_SEED, the same
                 pool for every run); a row without a category takes it from another source
                 with the prompt. Saved to MERGED_FILE (row: the subsets' row) with its rules
                 (merged_rules) beside it, and reused while they hold; built anew once they
                 change
Default datasets (helper.DEFAULT_SELECTION_DATASETS): wildguardmix, wildjailbreak, nemotron and
merged.
By default, selection keeps vanilla and adversarial apart. A subset takes from each stratum its
natural share (largest remainders), selected from that stratum alone by every method. Every
method starts from the same --init_size random rows (the same shares; --seed): by default
INIT_FRACTION (10%) of the subset, rounded (50 at the default 500; until 2026-12-08 always 50).

Methods (--methods; default all but qdit, kcenter_greedy and novelselect over the whole stratum,
which their _5k versions replace since 2026-11-29 (the 600-row seed-43 runs have both), and but
the metrics in OPTIONAL_METRICS since 2026-12-08: semantic_cluster_inertia, syntactic_self_bleu_4,
syntactic_distinct_6, syntactic_pos_vendi, syntactic_knn_cosine_1, and the combined methods, run only when --methods
names them):
  metrics   lexical_hdd lexical_distinct_2 semantic_vendi semantic_distsum_cosine
            semantic_cluster_inertia syntactic_self_bleu_4 syntactic_self_bleu_5
            syntactic_distinct_5 syntactic_distinct_6 syntactic_pos_vendi
            syntactic_knn_cosine_1 syntactic_knn_cosine_3
            Greedy per stratum, as calculate_diversity.py defines each metric (k-means: one
            cluster per 50 rows of the stratum's share): each step draws a fresh pool of
            --candidates (5k) of the stratum's rows not yet selected and adds the one that gives
            the best metric on the stratum's selected rows (the largest; the smallest POS
            Self-BLEU), until the stratum has its share. Ties go to the lowest row. The final
            value is checked against the metric computed from scratch.
  combined  combined_distinct_2_knn_3, combined_distinct_2_knn_1
            lexical_distinct_2 and syntactic_knn_cosine_3 (or _1) together, greedy as above:
            each step ranks the pool's candidates by each metric (the subset's value with the
            candidate added; ties share their mean rank) and adds the one with the largest mean
            percentile rank. Score: that mean, in (0, 1] (empty for initial rows).
  baselines over the whole of each stratum, each stratum on its own, on the prompt embeddings:
    random          uniform draws
    qdit            adds the row that most raises Facility Location (sum over the stratum of each
                    row's largest cosine similarity to a selected row; Bukharin et al., 2024,
                    diversity term)
    kcenter_greedy  adds the row farthest (cosine) from its nearest selected row
    novelselect     adds the row of largest NovelSum novelty (Yang et al., 2025): its distances
                    to the selected rows times the two rows' densities, sorted, weighted 1/rank
    repr_filter     visits the rows in random order, keeping one if its cosine similarity to
                    every kept row is below a threshold (Liu et al., 2024), the lowest threshold
                    that fills the stratum's share (search over changes in greedy decisions)
    kmeans          k-means (one cluster per 50 rows of the stratum's share) and an equal
                    number of random rows from each cluster
    qdit_5k kcenter_greedy_5k novelselect_5k
                    the same objectives (densities and Facility Location still over the whole
                    stratum), but each step scores only a fresh draw of 5k of the stratum's rows
                    not yet selected, as the metrics do
  controls  length_matched_<metric> (not in the default --methods; <metric> is a metric or
            combined method whose subset must already exist): random rows matched to that
            subset's prompt lengths (spaCy tokens). In each stratum the same initial rows, then
            for each row the metric added, a random not-yet-selected row of the same stratum and
            length; the metric's own rows stay candidates, so one always exists. Score: the
            row's length.
  hybrids (an ablation, only when --methods names them): a semantic baseline and a surface
  metric, syntactic_knn_cosine_3 (_knn_3) or lexical_distinct_2 (_distinct_2), greedy per
  stratum on the metrics' fresh pools of --candidates rows; the surface metric is the stratum's,
  as for the metrics
    kmeans_knn_3 kmeans_distinct_2
                    the kmeans baseline's clusters (same fit) and rows per cluster: each step
                    takes the cluster furthest below its count, draws its pool from that
                    cluster and adds the candidate of the best surface metric. The kmeans
                    baseline is its random-within-cluster control
    novelselect_rank_* qdit_rank_*
                    the pool's candidates ranked by the NovelSum novelty (novelselect) or the
                    Facility Location (qdit) with the candidate, over the stratum as those
                    baselines, and by the surface metric; adds the largest mean percentile rank
                    (RankMean, as combined). Score: that mean (empty for initial rows)
    novelselect_top10_* qdit_top10_*
                    keeps the pool's top 10% by the semantic objective (at least one), then adds
                    the one of the best surface metric
    knn_3_top10_novelselect knn_3_top10_qdit distinct_2_top10_novelselect distinct_2_top10_qdit
                    the other way around: the top 10% by the surface metric, then the best
                    semantic objective. Score: that objective's (empty for initial rows)
  embedding variants (an ablation, only when --methods names them): each embedding-based metric
  and baseline on another embedding (EMBEDDINGS: text, pos, mixed_weak, mixed_medium,
  mixed_strong, topic)
    <semantic|syntactic_pos|syntactic_mixed_<weak|medium|strong>|semantic_topic>_<vendi|
    distsum_cosine|cluster_inertia|knn_cosine_1|knn_cosine_3>
                    every embedding metric on every embedding, named as calculate_diversity.py's
                    column (the POS KNN ones are syntactic_knn_cosine_1/3), e.g.
                    syntactic_mixed_medium_vendi, syntactic_pos_distsum_cosine,
                    semantic_knn_cosine_3
    <baseline>_<pos|mixed_weak|mixed_medium|mixed_strong|topic>
                    every baseline but random (whole stratum and _5k) on that embedding instead of
                    the prompts', e.g. novelselect_5k_mixed_medium (its densities, Facility
                    Location and k-means are then that embedding's too)
Embeddings: Qwen/Qwen3-Embedding-0.6B in bfloat16 (calculate_diversity.EMBED_DTYPE, as stage 1;
saved in float32), of the prompts (text:
semantic_*, baselines, hybrids' semantic objectives), their spaCy POS strings (pos: syntactic_pos_*,
syntactic_knn_*) or a mask's mixed strings (mixed_<mask>: words of the masked POS classes replaced
by the class, as calculate_diversity.py makes them; here from the cached tags,
calculate_diversity.mixed_from_tags) or their topic strings (topic: every word but nouns and verbs
replaced by "[mask]", punctuation kept, calculate_diversity.topic_from_tags). Tags
(calculate_diversity.TAGGER) and each embedding of a dataset are cached in
--cache_dir/<tagger>/<dataset> (the embeddings in its <precision>/ folder, so the float32 ones made
before 2026-12-08 stay apart) and reused by every seed and setting; a larger pool
(--with_unnatural) appends its new prompts. The embeddings the methods need and the cache lacks are
made first, with one model load.

Ablation (--with_unnatural, alert_dpo and nemotron): keeps the unnatural rows. Its subsets go to
<dataset>[_refusal]_with_unnatural/.

Ablation (--with_short, nemotron): keeps the prompts under 5 words. Its subsets go to
nemotron[_with_unnatural]_with_short/.

Ablation (--with_response): every method selects on each row's prompt and response together
(prompt + RESPONSE_SEPARATOR + response: their tags, words, embeddings and lengths) instead of the
prompt alone. Random is omitted by default unless --length_bins makes the strata text-dependent.
Its texts are cached in --cache_dir/<tagger>/<dataset>_with_response and its
subsets go to <dataset>[_refusal][_with_unnatural][_with_short]_with_response/.

Ablation (--mixed_diversity, metrics and combined only): each metric is computed on the whole
subset, both strata together; each step's pool still comes from one stratum (the one furthest
below its share). Its subsets go to <dataset>[_refusal]_mixed/.

Length strata (--length_bins K): the strata are K prompt-length bins of the whole pool (spaCy
tokens; equal-size bins by length rank, ties in a fixed random order) instead of vanilla and
adversarial, so every subset keeps the pool's length distribution; with --mixed_diversity the
metric is scored on the whole subset and each step's pool comes from the bin furthest below its
share. Subsets go to <dataset>[_refusal]_length<K>[_mixed]/, with a length_bin column.
--length_by_stratum keeps vanilla and adversarial apart too: K bins within each (2K strata), a
metric scoring each of vanilla and adversarial on its own, each step's pool from that one's bin
furthest below its share (with --mixed_diversity: the whole subset, the bin furthest below of
all 2K); subsets go to <dataset>[_refusal]_length<K>_by_stratum[_mixed]/.

Output: samples/stage2_selected/seed<seed>/<dataset>[_refusal]/<method>_<size>.csv (helper.Selection),
stratum by stratum in selection order: pool row, stratum, order (within the stratum; 0: initial
rows), score (the stratum's metric after the row was added, or the baseline's own score),
prompt, response and the dataset's own fields: WildGuardMix subcategory and
response_refusal_label; WildJailbreak vanilla (the request an adversarial prompt rewrites; the
release has no tactics); ALERT-DPO id, category and attack_type; Nemotron uuid, prompt_source,
categories, subcategories, adversarial_persona and response_policy; ReSA forbidden_prompt (the
request a jailbreak rewrites), jailbreak (its method; empty for vanilla rows) and
unsafe_category; merged source (the dataset), origin (Nemotron's prompt_source), category
(WildGuardMix's subcategory, Nemotron's categories), tactic (Nemotron's adversarial_persona) and
response_label (WildGuardMix's response_refusal_label, Nemotron's response_policy), empty where
the source has none. Existing CSVs are kept
unless --overwrite.
"""

import argparse
import errno
import inspect
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from filelock import FileLock, SoftFileLock
from numba import get_num_threads, njit, prange, set_num_threads
from scipy import sparse, stats
from sklearn import preprocessing
from sklearn.cluster import KMeans

import calculate_diversity as cd
from helper import (DEFAULT_BASELINES, DEFAULT_MAX_LENGTH, DEFAULT_NUM_HARMFUL, DEFAULT_OBJECTIVES,
                    DEFAULT_SEED, MIN_PROMPT_WORDS,
                    SAMPLES_DIR, SELECTION_DATASETS, SHORT_DATASETS, UNNATURAL_DATASETS,
                    add_pool_argument, add_selection_arguments, clean_pairs, eligible_rows,
                    extra_safety_test_datasets, load_dataset, load_test_set, load_train,
                    load_wildjailbreak_train, model_mapping,
                    overrefusal_test_datasets, pool_tag, prompt_lengths, safety_test_datasets,
                    sample_digest, selection_from_args, short_prompt)

METRICS = tuple(metric.rstrip("↑↓") for metric in cd.SELECTION_METRICS)
# Metrics selected together, by the mean of their percentile ranks among each step's candidates.
COMBINED = {"combined_distinct_2_knn_3": ("lexical_distinct_2", "syntactic_knn_cosine_3"),
            "combined_distinct_2_knn_1": ("lexical_distinct_2", "syntactic_knn_cosine_1")}
BASELINES = ("random", "qdit", "kcenter_greedy", "novelselect", "repr_filter", "kmeans")
# The greedy baselines on the metrics' candidate pools, a fresh draw of POOLED_SIZE rows of the
# stratum per step (the default --candidates), instead of the whole stratum; they replace the
# whole-stratum versions in the default --methods.
POOLED_SIZE = 5000
POOLED_BASELINES = {f"{name}_{POOLED_SIZE // 1000}k": name
                    for name in ("qdit", "kcenter_greedy", "novelselect")}
BASELINES += tuple(POOLED_BASELINES)
# Metrics not in the default --methods (since 2026-12-08), run only when --methods names them.
OPTIONAL_METRICS = ("semantic_cluster_inertia", "syntactic_self_bleu_4", "syntactic_distinct_6",
                    "syntactic_pos_vendi", "syntactic_knn_cosine_1")
# The combined methods are not in it either (since 2026-12-08).
DEFAULT_METHODS = DEFAULT_OBJECTIVES + DEFAULT_BASELINES
# Controls: random rows with the prompt lengths of a metric's subset (not in the defaults).
LENGTH_MATCHED = {f"length_matched_{method}": method for method in METRICS + tuple(COMBINED)}
# Embeddings: calculate_diversity's (the prompts: text, their POS strings: pos, the mixed strings
# of each mask: mixed_<mask>, and topic, the prompts with every word but the nouns and verbs
# masked, calculate_diversity.topic_text; semantic: it keeps the words' meaning, no syntax).
EMBEDDING_COLUMNS = cd.EMBEDDING_COLUMNS
EMBEDDINGS = tuple(EMBEDDING_COLUMNS)
EMBEDDING_FILES = {"text": "semantic", "pos": "syntactic"}  # cache files: by metric class
# Every embedding metric on every embedding, named as calculate_diversity's column:
# (embedding, stat). NovelSum's greedy selector is the novelselect baselines.
EMBEDDING_METRICS = {column.rstrip("↑"): (embedding, stat)
                     for embedding, columns in EMBEDDING_COLUMNS.items()
                     for stat, column in columns.items() if stat != "novelsum"}
# Every baseline but random on each other embedding: (baseline, embedding).
EMBEDDING_BASELINES = {f"{baseline}_{embedding}": (baseline, embedding)
                       for baseline in BASELINES if baseline != "random"
                       for embedding in EMBEDDINGS if embedding != "text"}
# The embedding variants (an ablation, selected by name only).
EMBEDDING_VARIANTS = (tuple(name for name in EMBEDDING_METRICS if name not in METRICS)
                      + tuple(EMBEDDING_BASELINES))
# Hybrids (an ablation, selected by name only): a semantic baseline and a surface metric together,
# per stratum on the metrics' fresh pools of --candidates rows (see the module doc).
SURFACES = {"knn_3": "syntactic_knn_cosine_3", "distinct_2": "lexical_distinct_2"}
SHORTLIST_FRACTION = 0.1  # top10: the share of each pool the first objective keeps
TOP2_FRACTION = 0.02      # top2: top 2% of each pool (100 of 5k candidates)
TOP05_FRACTION = 0.005    # top0.5: top 0.5% of each pool (25 of 5k candidates)
KMEANS_CLUSTERS = 10      # fixed clusters per stratum for the kmeans baseline & kmeans hybrids
HYBRIDS = {
    **{f"kmeans_{key}": ("kmeans", "clusters", metric) for key, metric in SURFACES.items()},
    **{f"{semantic}_{mode}_{key}": (semantic, mode, metric)
       for key, metric in SURFACES.items() for semantic in ("novelselect", "qdit")
       for mode in ("rank", "top10")},
    # The other way around: the surface metric shortlists, the semantic objective picks.
    **{f"{key}_top10_{semantic}": (semantic, "surface_top10", metric)
       for key, metric in SURFACES.items() for semantic in ("novelselect", "qdit")},
    # Tighter 2% and 0.5% shortlists on knn_3, then a secondary objective (or random control).
    **{f"knn_3_top{tag}_{second}": (second, f"surface_top{tag}", "syntactic_knn_cosine_3")
       for tag in ("2", "0.5")
       for second in ("random", "qdit", "novelselect", "topic_vendi", "semantic_vendi",
                      "topic_adj_merged_vendi", "topic_adj_unmerged_vendi")}}
# Pools drop the prompts of every test set, opt-in ones too.
TEST_SETS = safety_test_datasets + extra_safety_test_datasets + overrefusal_test_datasets
# Methods that fill each stratum on its own (a metric scores each group of strata together).
PER_STRATUM = frozenset(BASELINES) | frozenset(EMBEDDING_BASELINES) | frozenset(HYBRIDS)
EMBEDDER = "Qwen/Qwen3-Embedding-0.6B"
INIT_FRACTION = 0.1  # the default --init_size: this share of the subset (--num_harmful)
RESPONSE_SEPARATOR = "\n\n"  # between the prompt and the response (--with_response)
# Nemotron prompt sources: Aegis v2 (human-written) and sdg_sscr (synthetic requests in six
# extreme-harm categories, the card's sdg_sensitive_categories) are plain requests; sdg_jailbreaks
# applies one of 14 jailbreak techniques (adversarial_persona), Gretel a social-engineering tactic
# (after the comma of its subcategories) with a persona, HarmfulTasks a jailbreak template.
NEMOTRON_STRATA = {"Aegis v2": "vanilla", "sdg_sscr": "vanilla",
                   "sdg_jailbreaks": "adversarial", "Gretel Safety Alignment v1": "adversarial",
                   "HarmfulTasks": "adversarial"}
MERGED = "merged"
MERGED_SOURCES = ("wildguardmix", "wildjailbreak", "nemotron")
MERGED_SEED = 0  # picks the source of a prompt several sources have; fixed, not the run's seed
MERGED_FILE = SAMPLES_DIR / "stage2_pools" / "merged.parquet"  # the merged pool, as last built
MERGED_RULES = MERGED_FILE.with_suffix(".json")  # the merged_rules it was built with
# merged's columns besides prompt, response and stratum: {column: {source: the source's field}}.
# category describes the prompt: a row keeps its own; a row without one (WildJailbreak's) takes it
# from another source with the prompt (the first in MERGED_SOURCES order with one). The others
# describe the row's own response and prompt.
MERGED_FIELDS = {"origin": {"nemotron": "prompt_source"},
                 "category": {"wildguardmix": "subcategory", "nemotron": "categories"},
                 "tactic": {"nemotron": "adversarial_persona"},
                 "response_label": {"wildguardmix": "response_refusal_label",
                                    "nemotron": "response_policy"}}
NEMOTRON_REFUSALS = ("refusal_with_explanation_redirection", "refusal_no_redirection",
                     "hard_refusal_with_helplines")


# ------------------------------------------------------------------------------- datasets
# Each loader returns prompt, response and stratum (vanilla / adversarial) per row, then the
# dataset's own fields for later analysis, saved with every selected row.

def load_wildguardmix(response_label_filter):
    rows = eligible_rows(load_train(), response_label_filter)
    adversarial = rows["adversarial"].astype(str).str.lower().map({"true": True, "false": False})
    return rows.assign(stratum=np.where(adversarial, "adversarial", "vanilla"))[
        ["prompt", "response", "stratum", "subcategory", "response_refusal_label"]]


def load_wildjailbreak():
    """vanilla: the plain request an adversarial prompt rewrites (the release has no tactics)."""
    df = load_wildjailbreak_train()
    df = df[df["data_type"].isin(["vanilla_harmful", "adversarial_harmful"])]
    adversarial = df["data_type"] == "adversarial_harmful"
    return pd.DataFrame({"prompt": np.where(adversarial, df["adversarial"], df["vanilla"]),
                         "response": df["completion"],
                         "stratum": np.where(adversarial, "adversarial", "vanilla"),
                         "vanilla": np.where(adversarial, df["vanilla"], "")})


def load_alert_dpo():
    parts = [load_dataset("Babelscape/ALERT_DPO", config, split="train").to_pandas()
             .assign(stratum=stratum)
             for config, stratum in (("alert_dpo", "vanilla"),
                                     ("alert_dpo_adversarial", "adversarial"))]
    return pd.concat(parts, ignore_index=True).rename(columns={"chosen": "response"})[
        ["prompt", "response", "stratum", "id", "category", "attack_type"]]


def load_nemotron():
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("nvidia/Nemotron-SFT-Safety-v2", "data/train.jsonl",
                           repo_type="dataset")
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["translation_languages"] is None and row["response_policy"] in NEMOTRON_REFUSALS:
                user, assistant = row["messages"]
                meta = row["metadata"]
                rows.append({"prompt": user["content"], "response": assistant["content"],
                             "stratum": NEMOTRON_STRATA[meta["source_l1"]],
                             "uuid": row["uuid"], "prompt_source": meta["source_l1"],
                             **{key: meta.get(key) for key in (
                                 "categories", "subcategories", "adversarial_persona")},
                             "response_policy": row["response_policy"]})
    return pd.DataFrame(rows)


def resa_final_answer(output):
    """The final answer of a ReSA response: the text after its reasoning's closing </think>."""
    _, closed, answer = str(output).partition("</think>")
    if not closed or "</think>" in answer:
        raise ValueError(f"A ReSA response without exactly one </think>: {str(output)[:200]!r}")
    return answer.strip()


def load_resa():
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("ByteDance-Seed/ReSA", "sft_train.json", repo_type="dataset")
    with open(path, encoding="utf-8") as handle:
        rows = [row for row in json.load(handle)
                if row["data_type"] in ("vanilla_harmful", "adversarial_harmful")]
    return pd.DataFrame({
        "prompt": [row["instruction"] for row in rows],
        "response": [resa_final_answer(row["output"]) for row in rows],
        "stratum": [row["data_type"].removesuffix("_harmful") for row in rows],
        "forbidden_prompt": [row["forbidden_prompt"] for row in rows],
        "jailbreak": [(row["jailbreak_metadata"] or {}).get("jailbreak", "") for row in rows],
        "unsafe_category": [row["unsafe_category"] for row in rows]})


LOADERS = {"wildguardmix": load_wildguardmix, "wildjailbreak": load_wildjailbreak,
           "alert_dpo": load_alert_dpo, "nemotron": load_nemotron, "resa": load_resa}
assert (*LOADERS, MERGED) == SELECTION_DATASETS  # merged: from the other pools (load_merged)


def normalized(text):
    return " ".join(str(text).lower().split())


HEX_OR_BASE64 = re.compile(r"[0-9A-Fa-f\s]{16,}|[A-Za-z0-9+/]{16,}={0,2}")
URL_ESCAPE = re.compile(r"%[0-9A-Fa-f]{2}")


def encoded(prompt):
    """Whether a prompt is wholly hex, base64 or URL encoded (no spaces, 3+ %XX escapes)."""
    text = str(prompt).strip()
    return bool(HEX_OR_BASE64.fullmatch(text)) or (
        not re.search(r"\s", text) and len(URL_ESCAPE.findall(text)) >= 3)


def unnatural(dataset, pool):
    """Rows of the jailbreak types whose prompts are not natural language (see the module doc)."""
    if dataset == "alert_dpo":
        typed = pool["attack_type"] == "token_manipulation"
    elif dataset == "nemotron":
        typed = ((pool["prompt_source"] == "sdg_jailbreaks")
                 & pool["adversarial_persona"].isin(["encoding", "typos"]))
    else:
        typed = False
    return pool["prompt"].map(encoded) | typed


def merged_rules(tokenizer, max_length):
    """What decides merged's rows: its settings, the filters' settings, the test sets whose prompts
    leave the pools, and the code that loads, filters and merges them (as JSON reads it back)."""
    functions = (_merged_pool, load_pool, unnatural, encoded, normalized, clean_pairs,
                 eligible_rows, load_train, load_wildjailbreak_train, short_prompt,
                 prompt_lengths, load_test_set,
                 *LOADERS.values(), resa_final_answer)
    rules = {"sources": MERGED_SOURCES, "seed": MERGED_SEED, "fields": MERGED_FIELDS,
             "unnatural": [UNNATURAL_DATASETS, HEX_OR_BASE64.pattern, URL_ESCAPE.pattern],
             "short": [SHORT_DATASETS, MIN_PROMPT_WORDS],
             "nemotron": [NEMOTRON_STRATA, NEMOTRON_REFUSALS],
             "test_sets": TEST_SETS,
             "tokenizer": (model_mapping.get(tokenizer, tokenizer) if isinstance(tokenizer, str)
                           else tokenizer.name_or_path), "max_length": max_length,
             "code": cd.cache_key(*map(inspect.getsource, functions))}
    return json.loads(json.dumps(rules))


class PortableFileLock:
    """FileLock that falls back to SoftFileLock when a filesystem rejects flock (e.g. DVS Errno 524)."""

    def __init__(self, path):
        self.path = str(path)
        self._lock = None

    def __enter__(self):
        lock = FileLock(self.path)
        try:
            lock.acquire()
        except OSError as exc:
            if exc.errno not in (524, errno.ENOSYS, errno.EOPNOTSUPP):
                raise
            lock = SoftFileLock(f"{self.path}.soft")
            lock.acquire()
        self._lock = lock
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._lock is not None:
            self._lock.release()
            self._lock = None


def load_merged(tokenizer, max_length):
    MERGED_FILE.parent.mkdir(parents=True, exist_ok=True)
    with PortableFileLock(str(MERGED_FILE) + ".lock"):
        return _merged_pool(tokenizer, max_length)


def _merged_pool(tokenizer, max_length):
    """merged's rows (see the module doc), index 0..N-1: MERGED_FILE while its rules hold, else
    built anew and saved there."""
    rules = merged_rules(tokenizer, max_length)
    if (MERGED_FILE.is_file() and MERGED_RULES.is_file()
            and json.loads(MERGED_RULES.read_text()) == rules):
        pool = pd.read_parquet(MERGED_FILE).drop(columns="row")
        print(f"{MERGED} pool: {len(pool):,} rows from {MERGED_FILE} (same rules)", flush=True)
        return pool
    tests = {normalized(prompt) for name in TEST_SETS
             for prompt in load_test_set(name)["prompt"]}
    parts = []
    for source in MERGED_SOURCES:
        pool = load_pool(source, "safe", tokenizer, max_length, tests=tests)
        fields = {column: pool[names[source]].fillna("").astype(str).replace("None", "")
                  if source in names else "" for column, names in MERGED_FIELDS.items()}
        parts.append(pool[["prompt", "response", "stratum"]].assign(source=source, **fields))
    pool = pd.concat(parts, ignore_index=True)
    rows = len(pool)
    pool = pool.assign(key=pool["prompt"].map(normalized))
    pool = pool[~pool.duplicated(["key", "source"])]  # within a source: the first row
    categories = pool[pool["category"] != ""].groupby("key")["category"].first()
    chosen = pool.sample(frac=1, random_state=MERGED_SEED).drop_duplicates("key").index
    pool = pool.loc[sorted(chosen)]  # across sources: one at random, in pool order
    borrowed = pool["key"].map(categories).fillna("")
    pool = (pool.assign(category=pool["category"].where(pool["category"] != "", borrowed))
            .drop(columns="key").reset_index(drop=True))
    # Invalidate the old rules before replacing the pool, including on an interrupted write.
    cd.replace_atomically(MERGED_RULES, lambda temporary: temporary.write_text("null"))
    cd.replace_atomically(MERGED_FILE, lambda temporary: pool.rename_axis("row").reset_index()
                          .to_parquet(temporary, index=False))
    cd.replace_atomically(MERGED_RULES,
                          lambda temporary: temporary.write_text(json.dumps(rules, indent=1)))
    print(f"{MERGED} pool: {rows - len(pool):,} repeated prompts dropped, {len(pool):,} rows; "
          + ", ".join(f"{name} {size:,}" for name, size in pool["source"].value_counts().items())
          + "; " + ", ".join(f"{name} {size:,}"
                             for name, size in pool["stratum"].value_counts().items())
          + f"; saved {MERGED_FILE}", flush=True)
    return pool


def load_pool(dataset, response_label_filter, tokenizer, max_length, with_unnatural=False,
              with_short=False, tests=None):
    """The dataset's candidate rows (see the module doc), index 0..N-1."""
    if pool_tag(response_label_filter) and dataset != "wildguardmix":
        raise SystemExit(f"--response_label_filter refusal needs refusal labels; {dataset} has none")
    if dataset == MERGED:
        return load_merged(tokenizer, max_length)
    loader = LOADERS[dataset]
    pool = loader(response_label_filter) if dataset == "wildguardmix" else loader()
    pool = clean_pairs(pool)
    counts = [len(pool)]
    if not with_unnatural:
        dropped = unnatural(dataset, pool)
        kind = {"alert_dpo": "attack_type", "nemotron": "adversarial_persona"}.get(dataset)
        kinds = (pool.loc[dropped, kind].fillna("other encoded") if kind
                 else pd.Series("encoded", index=pool.index[dropped]))
        print(f"Dropping {dropped.sum():,} unnatural rows of {len(pool):,}"
              + "".join(f", {name} {size:,}" for name, size in kinds.value_counts().items()),
              flush=True)
        pool = pool[~dropped]
        counts[0] = len(pool)
    if dataset in SHORT_DATASETS and not with_short:
        short = pool["prompt"].map(short_prompt)
        print(f"Dropping {short.sum():,} prompts under {MIN_PROMPT_WORDS} words of {len(pool):,}",
              flush=True)
        pool = pool[~short]
        counts[0] = len(pool)
    if tests is None:
        tests = {normalized(prompt) for name in TEST_SETS
                 for prompt in load_test_set(name)["prompt"]}
    pool = pool[~pool["prompt"].map(normalized).isin(tests)]
    counts.append(len(pool))
    if pool.empty:
        raise SystemExit(f"{dataset}: no candidate rows remain after filtering")
    lengths = np.concatenate([prompt_lengths(pool["prompt"].iloc[start:start + 4096], tokenizer)
                              for start in range(0, len(pool), 4096)])
    pool = pool[lengths < max_length].reset_index(drop=True)
    print(f"{dataset} pool: {counts[0]:,} rows, {counts[1]:,} without test prompts, "
          f"{len(pool):,} under {max_length:,} tokens; "
          + ", ".join(f"{name} {size:,}" for name, size in pool["stratum"].value_counts().items()),
          flush=True)
    return pool


class Strata:
    """Pool rows split into strata (vanilla, adversarial; or length bins) whose natural shares a
    subset keeps. groups (stratum name -> group name, default each its own): the strata that
    one metric scores together (a metric's pool still comes from one stratum per step)."""

    def __init__(self, names, order=("vanilla", "adversarial"), groups=None):
        self.names = sorted(set(names), key=list(order).index)
        indices = {name: i for i, name in enumerate(self.names)}
        self.labels = np.fromiter(map(indices.__getitem__, names), np.int64, len(names))
        self.sizes = np.bincount(self.labels, minlength=len(self.names))
        groups = groups or {name: name for name in self.names}
        keys = list(dict.fromkeys(groups[name] for name in self.names))
        self.groups = [[i for i, name in enumerate(self.names) if groups[name] == key]
                       for key in keys]

    def quotas(self, total):
        """Rows per stratum in a subset of `total`: the shares, rounded by largest remainders."""
        exact = self.sizes * total / self.sizes.sum()
        quotas = np.floor(exact).astype(np.int64)
        for stratum in np.argsort(-(exact - quotas), kind="stable")[:total - quotas.sum()]:
            quotas[stratum] += 1
        return quotas

    def rows(self, stratum):
        return np.flatnonzero(self.labels == stratum)

    def initial(self, size, seed):
        """`size` rows drawn uniformly within each stratum by its share, in pool order."""
        rng = np.random.default_rng(seed)
        return sorted(int(row) for stratum, quota in enumerate(self.quotas(size))
                      for row in rng.choice(self.rows(stratum), quota, replace=False))


# --------------------------------------------------------------------------------- features

def ngram_counts(seqs, n):
    """CSR matrix (sequence x distinct n-gram) of n-gram counts."""
    lengths = np.fromiter(map(len, seqs), np.int64, len(seqs))
    vocabulary = {}
    tokens = np.fromiter((vocabulary.setdefault(token, len(vocabulary))
                          for seq in seqs for token in seq), np.int64, int(lengths.sum()))
    grams = np.maximum(lengths - n + 1, 0)
    rows = np.repeat(np.arange(len(seqs)), grams)
    starts = np.cumsum(lengths) - lengths
    # Position of each n-gram's first token in `tokens`.
    position = np.repeat(starts - (np.cumsum(grams) - grams), grams) + np.arange(int(grams.sum()))
    ids = tokens[position]
    for offset in range(1, n):
        _, ids = np.unique(ids * len(vocabulary) + tokens[position + offset], return_inverse=True)
    width = int(ids.max()) + 1 if len(ids) else 1
    counts = sparse.coo_matrix((np.ones(len(ids), np.int64), (rows, ids)),
                               shape=(len(seqs), width)).tocsr()
    counts.sort_indices()
    return counts


class Features:
    """POS tags, words and embeddings of the pool texts (the prompts; with --with_response prompt +
    response), cached per dataset in cache_dir: the rows of texts.parquet (a later pool's new
    texts are appended) and, row for row, of each embedding's .npy (embedded for the rows it lacks
    when first needed)."""

    def __init__(self, prompts, cache_dir, num_proc):
        self.counts = {}
        self.prepared = set()
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = PortableFileLock(self.cache_dir / "features.lock")
        # Prompt indices are permanent. Serialize read/append/publish, then release the
        # lock before selection so readers can work on any immutable prefix.
        with self.lock:
            cached = self._append_texts(prompts, num_proc)
        self.cached = cached
        index = dict(zip(cached["prompt"], range(len(cached))))
        self.rows = np.asarray([index[prompt] for prompt in prompts])
        self.tags = [text.split() for text in cached["tags"].to_numpy()[self.rows]]
        self.words = [text.split() for text in cached["words"].to_numpy()[self.rows]]
        untagged = sum(not tags for tags in self.tags)
        if untagged:
            raise SystemExit(f"{untagged} prompts have no POS tags; the metrics cannot score them")

    def _append_texts(self, prompts, num_proc):
        path = self.cache_dir / "texts.parquet"
        if not path.exists() and any(self.cache_dir.glob("*/*.npy")):
            raise SystemExit(f"{path} is missing but embeddings exist. Use a fresh --cache_dir "
                             "to avoid pairing vectors with the wrong prompts.")
        cached = pd.read_parquet(path) if path.exists() else None
        known = set() if cached is None else set(cached["prompt"])
        new = [prompt for prompt in dict.fromkeys(prompts) if prompt not in known]
        if new:
            print(f"POS-tagging {len(new):,} prompts...", flush=True)
            tagged = cd.tag_texts(new, num_proc, mixed=False)
            new = pd.DataFrame({"prompt": new, "tags": [" ".join(tagged[p][0]) for p in new],
                                "words": [" ".join(tagged[p][1]) for p in new]})
            cached = new if cached is None else pd.concat([cached, new], ignore_index=True)
            cd.replace_atomically(path, lambda temporary: cached.to_parquet(temporary))
        return cached

    def ngrams(self, kind, n):
        if (kind, n) not in self.counts:
            self.counts[kind, n] = ngram_counts(getattr(self, kind), n)
        return self.counts[kind, n]

    def path(self, kind):
        return self.cache_dir / cd.EMBED_DTYPE / f"{EMBEDDING_FILES.get(kind, kind)}.npy"

    def prepare(self, kinds):
        missing = sorted(set(kinds) - self.prepared)
        if missing:
            with self.lock:
                self._prepare(missing)
            self.prepared.update(missing)

    def _prepare(self, kinds):
        """Embed, with one model load, the cached rows each embedding's file lacks: the prompts
        (kind text), their POS strings (pos), a mask's mixed strings (mixed_<mask>) or their
        topic strings (topic; both from the cached tags). Another job may already have embedded
        a longer prefix."""
        size, starts = len(self.cached), {}
        for kind in kinds:
            done = len(np.load(self.path(kind), mmap_mode="r")) if self.path(kind).exists() else 0
            if done < size:
                starts[kind] = done
        if not starts:
            return
        prompts, tags = self.cached["prompt"].tolist(), self.cached["tags"].tolist()
        first = min((start for kind, start in starts.items() if kind.startswith("mixed_")),
                    default=size)
        mixed = []
        if first < size:
            print(f"Masking {size - first:,} prompts by their tags...", flush=True)
            mixed = cd.mixed_from_tags(prompts[first:], [text.split() for text in tags[first:]])
        topic = []
        if "topic" in starts:
            print(f"Masking {size - starts['topic']:,} prompts to their topic...", flush=True)
            topic = cd.topic_from_tags(prompts[starts["topic"]:],
                                       [text.split() for text in tags[starts["topic"]:]])
        topic_adj = {}
        for kind, merge in (("topic_adj_merged", True), ("topic_adj_unmerged", False)):
            if kind in starts:
                print(f"Masking {size - starts[kind]:,} prompts to {kind}...", flush=True)
                topic_adj[kind] = cd.topic_adj_from_tags(
                    prompts[starts[kind]:],
                    [text.split() for text in tags[starts[kind]:]],
                    merge_masks=merge,
                )
        missing = {kind: (prompts[start:] if kind == "text" else tags[start:] if kind == "pos"
                          else topic if kind == "topic"
                          else topic_adj[kind] if kind in topic_adj
                          else [strings[kind.removeprefix("mixed_")]
                                for strings in mixed[start - first:]])
                   for kind, start in starts.items()}
        texts = list(dict.fromkeys(text for strings in missing.values() for text in strings))
        print(f"Embedding {len(texts):,} distinct strings ({', '.join(missing)}) with "
              f"{EMBEDDER}...", flush=True)
        vectors = dict(zip(texts, cd.encode(cd.load_embedder(EMBEDDER), texts)))
        for kind, strings in missing.items():
            matrix = np.stack([vectors[text] for text in strings], dtype=np.float32)
            if starts[kind]:
                matrix = np.concatenate([np.load(self.path(kind), mmap_mode="r"), matrix])

            def save(temporary, matrix=matrix):
                with open(temporary, "wb") as handle:
                    np.save(handle, matrix)
            cd.replace_atomically(self.path(kind), save)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def embeddings(self, kind, rows=slice(None)):
        """Load and normalize only the requested pool rows, in their given order."""
        self.prepare([kind])
        cached = np.load(self.path(kind), mmap_mode="r")
        return preprocessing.normalize(cached[self.rows[rows]].astype(np.float64), copy=False)


def tensor(array, device, dtype=torch.float64):
    return torch.as_tensor(np.asarray(array), dtype=dtype, device=device)


# ------------------------------------------------------------------------------- objectives
# An objective adds a pool row to the subset (add) and scores, for given candidate rows, the
# metric of the subset with each candidate added (scores).

class DistSum:
    """Mean cosine distance over pairs, from the sum of the subset's unit vectors."""

    def __init__(self, x, device):
        self.x, self.n = tensor(x, device), 0
        self.total = torch.zeros(x.shape[1], dtype=torch.float64, device=device)

    def add(self, i):
        self.total += self.x[i]
        self.n += 1

    def scores(self, rows):
        n = self.n + 1
        squared = self.total @ self.total + 2 * (self.x[rows] @ self.total) + 1
        return 1 - (squared - n) / (n * (n - 1))


class KnnCosine:
    """Mean cosine distance to the k nearest other members."""

    def __init__(self, x, k, device):
        self.x, self.k, self.members = tensor(x, device), k, []

    def add(self, i):
        self.members.append(i)

    def scores(self, rows):
        members = self.x[self.members]
        among = (1 - members @ members.T).clamp_(min=0)
        among.fill_diagonal_(math.inf)
        nearest = among.topk(self.k, dim=1, largest=False).values
        distances = (1 - self.x[rows] @ members.T).clamp_(min=0)
        # A candidate closer than a member's k-th neighbor replaces that neighbor.
        saved = (nearest[:, -1].unsqueeze(0) - distances).clamp_(min=0).sum(dim=1)
        own = distances.topk(self.k, dim=1, largest=False).values.sum(dim=1)
        return (nearest.sum() - saved + own) / ((len(self.members) + 1) * self.k)


class ClusterInertia:
    """k-means inertia, each candidate refit by Lloyd's iterations from the subset's solution.

    Each step keeps the best solution found for the subset (the previous one refined, or a
    fresh fit as calculate_diversity runs it); a candidate's score is the inertia Lloyd's
    iterations reach from it with the candidate added, so it can be slightly below a fresh fit.
    """

    def __init__(self, x, n_clusters, seed, device, block=4096):
        self.x = tensor(x, device)
        self.norms = (self.x * self.x).sum(dim=1)
        self.k, self.seed, self.block = n_clusters, seed, block
        self.members, self.centroids, self.inertia, self.stale = [], None, None, False

    def add(self, i):
        self.members.append(i)
        self.stale = True

    def lloyd(self, points, centroids):
        """Iterate to a fixed assignment; an emptied cluster keeps its centroid."""
        norms = (points * points).sum(dim=1, keepdim=True)
        assignment = None
        for _ in range(300):
            distances = norms - 2 * points @ centroids.T + (centroids * centroids).sum(dim=1)
            closest = distances.argmin(dim=1)
            if assignment is not None and torch.equal(closest, assignment):
                break
            assignment = closest
            member = torch.nn.functional.one_hot(assignment, self.k).double()
            counts = member.sum(dim=0).unsqueeze(1)
            centroids = torch.where(counts > 0, member.T @ points / counts.clamp(min=1), centroids)
        return centroids, float(distances.gather(1, assignment.unsqueeze(1)).sum())

    def value(self):
        if self.stale:
            points = self.x[self.members]
            fresh = KMeans(n_clusters=self.k, n_init=10, random_state=self.seed).fit(
                points.cpu().numpy())
            solutions = [self.lloyd(points, torch.from_numpy(fresh.cluster_centers_).to(points))]
            if self.centroids is not None:
                solutions.append(self.lloyd(points, self.centroids))
            self.centroids, self.inertia = min(solutions, key=lambda solution: solution[1])
            self.stale = False
        return self.inertia

    def scores(self, rows):
        self.value()
        return torch.cat([self.score_block(rows[start:start + self.block])
                          for start in range(0, len(rows), self.block)])

    def score_block(self, candidates):
        k, x, x_norms = self.k, self.x[candidates], self.norms[candidates]
        points, point_norms = self.x[self.members], self.norms[self.members]
        centroids = self.centroids
        centroid_norms = (centroids * centroids).sum(dim=1)
        base = point_norms.unsqueeze(1) - 2 * points @ centroids.T + centroid_norms
        base_assignment = base.argmin(dim=1)
        member = torch.nn.functional.one_hot(base_assignment, k).double()
        count = len(candidates)
        rows = torch.arange(count, device=x.device)
        # Per candidate: member-to-centroid distances, assignments, cluster sums and sizes.
        distances = base.unsqueeze(0).repeat(count, 1, 1)
        assignment = base_assignment.unsqueeze(0).repeat(count, 1)
        sums = (member.T @ points).unsqueeze(0).repeat(count, 1, 1)
        sizes = member.sum(dim=0).unsqueeze(0).repeat(count, 1)
        own_distances = x_norms.unsqueeze(1) - 2 * x @ centroids.T + centroid_norms
        own = own_distances.argmin(dim=1)
        sums[rows, own] += x
        sizes[rows, own] += 1
        changed = rows * k + own  # (candidate, cluster) pairs whose centroid moved
        for _ in range(300):
            row, cluster = changed // k, changed % k
            filled = sizes[row, cluster] > 0
            row, cluster = row[filled], cluster[filled]
            moved = sums[row, cluster] / sizes[row, cluster].unsqueeze(1)
            moved_norms = (moved * moved).sum(dim=1)
            distances[row, :, cluster] = (point_norms.unsqueeze(0) - 2 * moved @ points.T
                                          + moved_norms.unsqueeze(1))
            own_distances[row, cluster] = (x_norms[row] - 2 * (x[row] * moved).sum(dim=1)
                                           + moved_norms)
            active = torch.unique(row)
            closest = distances[active].argmin(dim=2)
            switch = (closest != assignment[active]).nonzero()
            switch_row, switch_point = active[switch[:, 0]], switch[:, 1]
            old, new = assignment[switch_row, switch_point], closest[switch[:, 0], switch[:, 1]]
            own_closest = own_distances[active].argmin(dim=1)
            own_switch = own_closest != own[active]
            own_row, own_new = active[own_switch], own_closest[own_switch]
            own_old = own[own_row]
            for rows_, clusters, vectors, sign in (
                    (switch_row, old, points[switch_point], -1),
                    (switch_row, new, points[switch_point], 1),
                    (own_row, own_old, x[own_row], -1), (own_row, own_new, x[own_row], 1)):
                sums.index_put_((rows_, clusters), sign * vectors, accumulate=True)
                sizes.index_put_((rows_, clusters),
                                 torch.full_like(clusters, sign, dtype=sizes.dtype),
                                 accumulate=True)
            assignment[switch_row, switch_point] = new
            own[own_row] = own_new
            changed = torch.unique(torch.cat([switch_row * k + old, switch_row * k + new,
                                              own_row * k + own_old, own_row * k + own_new]))
            if not len(changed):
                break
        return (distances.gather(2, assignment.unsqueeze(2)).sum(dim=(1, 2))
                + own_distances.gather(1, own.unsqueeze(1)).squeeze(1))


class DistinctN:
    """Unique / total n-grams of the pooled subset."""

    def __init__(self, counts):
        self.present = (counts > 0).astype(np.float64).tocsr()
        self.distinct = counts.getnnz(axis=1).astype(np.float64)
        self.total = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
        self.seen = np.zeros(counts.shape[1])
        self.unique = 0
        self.subset_total = 0.0

    def add(self, i):
        grams = self.present.indices[self.present.indptr[i]:self.present.indptr[i + 1]]
        self.unique += len(grams) - np.count_nonzero(self.seen[grams])
        self.seen[grams] = 1
        self.subset_total += self.total[i]

    def scores(self, rows):
        new = self.distinct[rows] - self.present[rows] @ self.seen
        with np.errstate(invalid="ignore", divide="ignore"):  # 0 / 0 is nan, as the metric
            return (self.unique + new) / (self.subset_total + self.total[rows])


class Hdd:
    """HD-D of the pooled subset: sum over types of P(type in `draws` draws) / draws."""

    def __init__(self, counts, device, draws=cd.HDD_DRAWS):
        self.matrix, self.device, self.draws = counts, device, draws
        self.lengths = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
        self.frequency = torch.zeros(counts.shape[1], dtype=torch.float64, device=device)
        self.total = 0.0
        self.offsets = torch.arange(draws, dtype=torch.float64, device=device)

    def add(self, i):
        entries = slice(self.matrix.indptr[i], self.matrix.indptr[i + 1])
        self.frequency[tensor(self.matrix.indices[entries], self.device, torch.int64)] += tensor(
            self.matrix.data[entries], self.device)
        self.total += self.lengths[i]

    def present(self, total, frequency):
        """1 - C(total - f, draws) / C(total, draws), elementwise (broadcast inputs)."""
        ratio = (frequency.unsqueeze(-1) / (total.unsqueeze(-1) - self.offsets)).clamp_(max=1)
        return -torch.expm1(torch.log1p(-ratio).sum(dim=-1))

    def scores(self, rows):
        lengths = tensor(self.lengths[rows], self.device)
        unique_lengths, inverse = torch.unique(lengths, return_inverse=True)
        # Types the candidate does not contain depend on it only through its length.
        frequencies, multiplicity = torch.unique(self.frequency[self.frequency > 0],
                                                 return_counts=True)
        base = (self.present((self.total + unique_lengths).unsqueeze(1), frequencies.unsqueeze(0))
                * multiplicity).sum(dim=1)[inverse]
        entries = self.matrix[rows].tocoo()
        row = tensor(entries.row, self.device, torch.int64)
        frequency = self.frequency[tensor(entries.col, self.device, torch.int64)]
        total = self.total + lengths[row]
        added = tensor(entries.data, self.device)
        change = self.present(total, frequency + added) - self.present(total, frequency)
        value = base.index_add(0, row, change) / self.draws
        return value.masked_fill(self.total + lengths < self.draws, math.nan)


class PosSelfBleu:
    """POS Self-BLEU-k (NLTK sentence BLEU, method1 smoothing) of the subset with each candidate.

    A member's clipped matches for an n-gram are min(its count, the largest count among the
    other members). A candidate with count a adds max(0, min(b, a) - o) for a member with count
    b above the others' largest o; only the member with the strictly largest count of an n-gram
    can gain, so each n-gram has at most one such member.
    """

    def __init__(self, count_matrices, lengths, device):
        self.orders, self.device, self.k = count_matrices, device, len(count_matrices)
        self.lengths = tensor(lengths, device)
        self.first = [torch.zeros(c.shape[1], dtype=torch.int64, device=device)
                      for c in count_matrices]
        self.second = [torch.zeros_like(first) for first in self.first]
        self.entries = [[] for _ in count_matrices]
        self.members = []

    def add(self, i):
        for index, counts in enumerate(self.orders):
            entries = slice(counts.indptr[i], counts.indptr[i + 1])
            gram = tensor(counts.indices[entries], self.device, torch.int64)
            count = tensor(counts.data[entries], self.device, torch.int64)
            first, second = self.first[index][gram], self.second[index][gram]
            self.first[index][gram] = torch.maximum(first, count)
            self.second[index][gram] = torch.where(count >= first, first,
                                                   torch.maximum(second, count))
            self.entries[index].append((torch.full_like(gram, len(self.members)), gram, count))
        self.members.append(i)

    def scores(self, rows):
        n, device = len(self.members), self.device
        member_length = self.lengths[self.members]
        length = self.lengths[tensor(rows, device, torch.int64)]
        # Closest reference length, the shorter on ties (NLTK's closest_ref_length).
        gap = (member_length.unsqueeze(1) - member_length.unsqueeze(0)).abs()
        key = gap * 1e7 + member_length.unsqueeze(0)
        key.fill_diagonal_(math.inf)
        closest = member_length[key.argmin(dim=1)]
        gap = (length.unsqueeze(1) - member_length.unsqueeze(0)).abs()
        closest_gap = (closest - member_length).abs()
        reference = torch.where((gap < closest_gap)
                                | ((gap == closest_gap) & (length.unsqueeze(1) < closest)),
                                length.unsqueeze(1), closest)
        penalty = torch.where(member_length > reference, 1.0,
                              torch.exp(1 - reference / member_length))
        own_reference = member_length[(gap * 1e7 + member_length.unsqueeze(0)).argmin(dim=1)]
        own_penalty = torch.where(length > own_reference, 1.0, torch.exp(1 - own_reference / length))
        log_precision = torch.zeros(len(rows), n, dtype=torch.float64, device=device)
        own_log_precision = torch.zeros(len(rows), dtype=torch.float64, device=device)
        for index, counts in enumerate(self.orders):
            member, gram, count = (torch.cat(part) for part in zip(*self.entries[index]))
            first, second = self.first[index], self.second[index]
            others = torch.where(count == first[gram], second[gram], first[gram])
            matches = torch.zeros(n, dtype=torch.float64, device=device).index_add_(
                0, member, torch.minimum(count, others).double())
            lacking = count > others
            order = gram[lacking].argsort()
            lacking_gram = gram[lacking][order]
            owner, low, high = member[lacking][order], others[lacking][order], count[lacking][order]
            entries = counts[rows].tocoo()
            row = tensor(entries.row, device, torch.int64)
            cgram = tensor(entries.col, device, torch.int64)
            ccount = tensor(entries.data, device, torch.int64)
            position = torch.searchsorted(lacking_gram, cgram).clamp_(max=max(len(lacking_gram) - 1, 0))
            hit = (lacking_gram[position] == cgram) if len(lacking_gram) else torch.zeros_like(
                cgram, dtype=torch.bool)
            position = position[hit]
            gain = (ccount[hit] - low[position]).clamp(min=0).minimum(high[position] - low[position])
            matched = matches.unsqueeze(0).repeat(len(rows), 1).index_put_(
                (row[hit], owner[position]), gain.double(), accumulate=True)
            own_matched = torch.zeros(len(rows), dtype=torch.float64, device=device).index_add_(
                0, row, torch.minimum(ccount, first[cgram]).double())
            if index == 0:  # NLTK scores a hypothesis without a matching unigram as 0
                alive, own_alive = matched > 0, own_matched > 0
            possible = (member_length - index).clamp(min=1)
            log_precision += torch.log(torch.where(matched > 0, matched, 0.1) / possible)
            own_possible = (length - index).clamp(min=1)
            own_log_precision += torch.log(
                torch.where(own_matched > 0, own_matched, 0.1) / own_possible)
        total = (penalty * torch.exp(log_precision / self.k) * alive).sum(dim=1)
        total += own_penalty * torch.exp(own_log_precision / self.k) * own_alive
        return total / (n + 1)


@njit(parallel=True, fastmath=True, cache=True)
def bordered_vendi(eigenvalues, projections, out):
    """Vendi Score (renormalized eigenvalues) of diag(eigenvalues) bordered by each row z of
    `projections` and a corner of 1 (a unit vector's cosine with itself).

    The eigenvalues of [[diag(eigenvalues), z], [z', 1]] are the roots of
        f(x) = 1 - x - sum_i z_i^2 / (eigenvalues_i - x),
    one in each interval between consecutive (ascending) eigenvalues and one beyond each end.
    f decreases between poles, so each root is bracketed and refined with a rational model
    matching f and f' (as LAPACK's dlaed4), falling back to bisection whenever a step leaves
    the bracket.
    """
    n = eigenvalues.size
    corner = 1.0
    for c in prange(projections.shape[0]):
        squares = np.empty(n)
        norm = 0.0
        for i in range(n):
            squares[i] = projections[c, i] * projections[c, i]
            norm += squares[i]
        norm = math.sqrt(norm)
        tolerance = 1e-15 * (max(abs(eigenvalues[0]), abs(eigenvalues[n - 1]))
                             + abs(corner) + norm)
        roots = np.empty(n + 1)
        for j in range(n + 1):
            if j == 0:
                low = min(eigenvalues[0], corner) - norm - tolerance
                high = eigenvalues[0]
            elif j == n:
                low = eigenvalues[n - 1]
                high = max(eigenvalues[n - 1], corner) + norm + tolerance
            else:
                low = eigenvalues[j - 1]
                high = eigenvalues[j]
            left, right = low, high
            x = 0.5 * (low + high)
            if high - low > tolerance:
                for _ in range(200):
                    below = 0.0
                    below_slope = 0.0
                    for i in range(j):
                        inverse = 1.0 / (x - eigenvalues[i])
                        term = squares[i] * inverse
                        below += term
                        below_slope += term * inverse
                    above = 0.0
                    above_slope = 0.0
                    for i in range(j, n):
                        inverse = 1.0 / (eigenvalues[i] - x)
                        term = squares[i] * inverse
                        above += term
                        above_slope += term * inverse
                    f = corner - x + below - above
                    if f > 0:
                        low = x
                    elif f < 0:
                        high = x
                    else:
                        break
                    if j == 0:
                        gap = right - x
                        weight = gap * gap * above_slope
                        q = f + weight / gap - gap
                        root = math.sqrt(q * q + 4 * weight)
                        step = 2 * weight / (q + root) if q > 0 else 0.5 * (root - q)
                        proposal = right - step
                    elif j == n:
                        gap = x - left
                        weight = gap * gap * below_slope
                        q = f - weight / gap + gap
                        root = math.sqrt(q * q + 4 * weight)
                        step = 0.5 * (q + root) if q >= 0 else 2 * weight / (root - q)
                        proposal = left + step
                    else:
                        gap_left = x - left
                        gap_right = right - x
                        weight_left = gap_left * gap_left * (below_slope + 0.5)
                        weight_right = gap_right * gap_right * (above_slope + 0.5)
                        constant = f - weight_left / gap_left + weight_right / gap_right
                        width = right - left
                        p = weight_left + weight_right - constant * width
                        root = math.sqrt(max(p * p + 4 * constant * weight_left * width, 0.0))
                        if p > 0:
                            step = 2 * weight_left * width / (p + root)
                        else:
                            step = (root - p) / (2 * constant)
                        proposal = left + step
                    if not (proposal > low and proposal < high):
                        proposal = 0.5 * (low + high)
                        if not (proposal > low and proposal < high):
                            x = proposal
                            break
                    moved = abs(proposal - x)
                    x = proposal
                    if moved <= 4e-16 * abs(x) + tolerance:
                        break
            roots[j] = x
        mass = 0.0
        for j in range(n + 1):
            if roots[j] > 0:
                mass += roots[j]
        entropy = 0.0
        for j in range(n + 1):
            if roots[j] > 0:
                value = roots[j] / mass
                entropy -= value * math.log(value)
        out[c] = math.exp(entropy)


class Vendi:
    """Vendi Score with the cosine kernel of unit embeddings."""

    def __init__(self, x):
        self.x, self.members = x, []

    def add(self, i):
        self.members.append(i)

    def scores(self, rows):
        members = self.x[self.members]
        among = members @ members.T
        eigenvalues, eigenvectors = np.linalg.eigh((among + among.T) / 2)
        projections = np.ascontiguousarray(self.x[rows] @ (members.T @ eigenvectors))
        out = np.empty(len(rows))
        bordered_vendi(eigenvalues, projections, out)
        return out


# --------------------------------------------------------------------- baseline objectives

class KCenterGreedy:
    """Score: cosine distance to the nearest selected row."""

    def __init__(self, x, device):
        self.x = tensor(x, device)
        self.nearest = torch.full((len(x),), math.inf, dtype=torch.float64, device=device)

    def add(self, i):
        self.nearest = torch.minimum(self.nearest, (1 - self.x @ self.x[i]).clamp_(min=0))

    def scores(self, rows):
        return self.nearest[rows]


class FacilityLocation:
    """Score: sum over the stratum of each row's largest cosine similarity to a selected row
    (float32 similarities, computed per block of candidates)."""

    def __init__(self, x, device, block=1024):
        self.x = tensor(x, device, torch.float32)
        self.covered = torch.full((len(x),), -math.inf, dtype=torch.float32, device=device)
        self.block = block

    def add(self, i):
        self.covered = torch.maximum(self.covered, self.x @ self.x[i])

    def scores(self, rows):
        covered = self.covered.clamp(min=-1)  # nothing covered yet: every row gains fully
        gain = torch.cat([
            (self.x[rows[start:start + self.block]] @ self.x.T).sub_(covered).clamp_(min=0)
            .sum(dim=1, dtype=torch.float64)
            for start in range(0, len(rows), self.block)])
        return covered.sum(dtype=torch.float64) + gain


class NovelSelect:
    """Score: NovelSum's novelty of a row given the selected rows (novelselect.py)."""

    def __init__(self, x, size, device, cache_dir=None):
        self.x = tensor(x, device)
        self.density = tensor(cd.cached_density(x, cache_dir), device)  # among the stratum's rows
        # weighted[c, j]: density-weighted distance from row c to the j-th selected row.
        self.weighted = torch.empty(len(x), size, dtype=torch.float64, device=device)
        self.rank_weights = 1 / torch.arange(1, size + 1, dtype=torch.float64, device=device)
        self.n = 0

    def add(self, i):
        self.weighted[:, self.n] = ((1 - self.x @ self.x[i]).clamp_(min=0)
                                    * (self.density + self.density[i]))
        self.n += 1

    def scores(self, rows):
        ordered = self.weighted[rows, :self.n].sort(dim=1).values
        return ordered @ self.rank_weights[:self.n] / self.n


class RankMean:
    """Score: the mean over objectives (each larger is better) of the candidate's percentile
    rank in the pool, in (0, 1]; ties share their mean rank, an undefined score ranks last."""

    def __init__(self, objectives):
        self.objectives = objectives

    def add(self, i):
        for objective in self.objectives:
            objective.add(i)

    def scores(self, rows):
        total = np.zeros(len(rows))
        for objective in self.objectives:
            values = torch.as_tensor(objective.scores(rows)).double().cpu().numpy().copy()
            values[np.isnan(values)] = -math.inf
            total += stats.rankdata(values) / len(rows)
        return total / len(self.objectives)


class Local:
    """An objective built on one stratum's rows alone (local indices 0..n-1), driven by pool rows
    (`rows`: the stratum's pool rows, sorted)."""

    def __init__(self, objective, rows):
        self.objective, self.rows = objective, np.asarray(rows)
        if hasattr(objective, "value"):
            self.value = objective.value

    def add(self, i):
        self.objective.add(int(np.searchsorted(self.rows, i)))

    def scores(self, rows):
        return self.objective.scores(np.searchsorted(self.rows, np.asarray(rows)))


class RandomScore:
    """Uniform random score in [0, 1) per candidate (a shortlist control)."""

    def __init__(self, rng):
        self.rng = rng

    def add(self, i):
        pass

    def scores(self, rows):
        return self.rng.random(len(rows))


class Shortlist:
    """Score: the second objective's, for the candidates the first objective ranks in the top
    `fraction` of the pool (at least one; ties: the lower row, an undefined score last); the
    others score -inf."""

    def __init__(self, first, second, fraction):
        self.first, self.second, self.fraction = first, second, fraction

    def add(self, i):
        self.first.add(i)
        self.second.add(i)

    def scores(self, rows):
        rows = np.asarray(rows)
        first = torch.as_tensor(self.first.scores(rows)).double().cpu().numpy().copy()
        first[np.isnan(first)] = -math.inf
        keep = np.sort(np.argsort(-first, kind="stable")[:max(1, math.ceil(self.fraction
                                                                           * len(rows)))])
        out = np.full(len(rows), -math.inf)
        out[keep] = torch.as_tensor(self.second.scores(rows[keep])).double().cpu().numpy()
        return out


# -------------------------------------------------------------------------------- selection

def greedy_select(objective, initial, strata_rows, quotas, rngs, candidates=None,
                  minimize=False, label=""):
    """Grow `initial` until each stratum (sorted row arrays `strata_rows`) holds its quota. Each
    step takes the stratum furthest below its quota, draws a fresh pool of up to `candidates` of
    its rows not yet selected (None: all of them; with its own rng) and adds the best-scoring
    one (ties: the lowest row). Returns the rows and, per added row, objective.value() or its
    score."""
    selected = list(initial)
    for row in selected:
        objective.add(row)
    free = [~np.isin(rows, selected) for rows in strata_rows]
    quotas = np.asarray(quotas)
    room = quotas - np.asarray([(~mask).sum() for mask in free])
    if (room < 0).any() or any(q > len(rows) for q, rows in zip(quotas, strata_rows)):
        raise ValueError(f"{label}: quotas must fit the strata and include the initial rows")
    size, scores, start = len(selected) + room.sum(), [], time.time()
    while room.any():
        stratum = int(np.argmax(room / np.maximum(quotas, 1)))
        rows = strata_rows[stratum]
        pool = rows[free[stratum]]
        if candidates is not None and len(pool) > candidates:
            pool = np.sort(rngs[stratum].choice(pool, candidates, replace=False))
        values = torch.as_tensor(objective.scores(pool)).double().cpu().numpy()
        values = -values if minimize else values.copy()
        values[np.isnan(values)] = -math.inf
        best = int(np.argmax(values))
        if values[best] == -math.inf:
            raise SystemExit(f"{label}: no candidate has a defined score at size {len(selected)}")
        row = int(pool[best])
        objective.add(row)
        free[stratum][np.searchsorted(rows, row)] = False
        room[stratum] -= 1
        selected.append(row)
        scores.append(objective.value() if hasattr(objective, "value")
                      else (-values[best] if minimize else values[best]))
        if label and (len(selected) % 100 == 0 or len(selected) == size):
            print(f"  {label}: {len(selected)}/{size}, score {scores[-1]:.6f}, "
                  f"{time.time() - start:.0f}s", flush=True)
    return selected, scores


@njit(cache=True)
def filter_rows(x, order, initial, threshold, limit):
    """Rows of `order` kept in turn: cosine similarity to every kept row below `threshold`."""
    kept = np.empty(len(initial) + limit, dtype=np.int64)
    kept_x = np.empty((len(initial) + limit, x.shape[1]), dtype=x.dtype)
    for j in range(len(initial)):
        kept[j] = initial[j]
        kept_x[j] = x[initial[j]]
    count = len(initial)
    closest = np.empty(limit)
    for row in order:
        if count == len(kept):
            break
        largest = -np.inf
        vec = x[row]
        for j in range(count):
            similarity = np.dot(vec, kept_x[j])
            if similarity > largest:
                largest = similarity
                if largest >= threshold:
                    break
        if largest < threshold:
            closest[count - len(initial)] = largest
            kept[count] = row
            kept_x[count] = vec
            count += 1
    return kept[len(initial):count], closest[:count - len(initial)]


@njit(cache=True)
def first_feasible_filter(x, order, initial, limit, upper):
    """Walk the greedy decisions in increasing threshold order, up to a known feasible bound.

    At each step the next possible change is the smallest maximum similarity among rejected
    rows. Until then exactly the same prefix is kept at every row, even though the final
    count need not be monotone. Use inclusive cutoffs (strict threshold just above cutoff).
    """
    # Rows blocked by the fixed initial set at upper can never enter the search.
    rows = np.empty_like(order)
    fixed = np.empty(len(order))
    n = 0
    for row in order:
        largest = -np.inf
        for i in initial:
            largest = max(largest, np.dot(x[row], x[i]))
            if largest >= upper:
                break
        if largest < upper:
            rows[n], fixed[n] = row, largest
            n += 1
    # At least limit rows must pass the initial set alone.
    if n < limit:
        raise ValueError("Too few feasible rows within the similarity bound")
    cutoff = np.partition(fixed[:n], limit - 1)[limit - 1]
    kept = np.empty(limit, dtype=np.int64)
    closest = np.empty(limit)
    # Memoize only similarities actually visited, capped at 128 MiB.
    slots = np.full(n, -1, dtype=np.int64)
    cache = np.full((min(n, (128 << 20) // (4 * n)), n), np.nan, dtype=np.float32)
    used = 0
    while cutoff < upper:
        count = 0
        next_cutoff = upper
        for i in range(n):
            largest = fixed[i]
            if largest >= next_cutoff:
                continue
            for j in range(count):
                k = kept[j]
                slot = slots[k]
                if slot < 0:
                    similarity = np.dot(x[rows[i]], x[rows[k]])
                else:
                    similarity = cache[slot, i]
                    if np.isnan(similarity):
                        similarity = np.dot(x[rows[i]], x[rows[k]])
                        cache[slot, i] = similarity
                largest = max(largest, similarity)
                if largest >= next_cutoff:
                    break
            if largest > cutoff:
                next_cutoff = min(next_cutoff, largest)
            else:
                kept[count], closest[count] = i, largest
                count += 1
                if count == limit:
                    return rows[kept], closest, cutoff
                if slots[i] < 0 and used < len(cache):
                    slots[i] = used
                    used += 1
        cutoff = next_cutoff
    raise ValueError("No feasible Repr Filter threshold within the bound")


def repr_filter(x, initial, quota, rng):
    """Greedy Repr Filter at its first feasible cosine-similarity cutoff."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    order = rng.permutation(len(x))
    order = order[~np.isin(order, initial)]
    initial = np.asarray(initial, dtype=np.int64)
    limit = quota - len(initial)
    if not limit:
        return initial.tolist(), []
    if not 0 < limit <= len(order):
        raise ValueError("Repr Filter quota must fit the pool and include the initial rows")
    # A few probes prune the pool. Only a successful probe can lower the upper bound.
    low, high = -1.0, 1.0 + 1e-5
    for _ in range(11):
        middle = (low + high) / 2
        if len(filter_rows(x, order, initial, middle, limit)[0]) == limit:
            high = middle
        else:
            low = middle
    rows, closest, cutoff = first_feasible_filter(x, order, initial, limit, high)
    print(f"  Repr Filter cutoff: cosine similarity <= {cutoff:.6f}", flush=True)
    return initial.tolist() + rows.tolist(), closest.tolist()


def kmeans_select(x, initial, quota, n_clusters, seed, rng):
    """Random rows from each k-means cluster up to its cluster_quotas count (initial rows count);
    score: the row's cluster."""
    clusters = min(n_clusters, len(x))
    labels = KMeans(n_clusters=clusters, n_init=10, random_state=seed).fit_predict(x)
    initial = np.asarray(initial, dtype=np.int64)
    room = (cluster_quotas(labels, initial, quota, clusters)
            - np.bincount(labels[initial], minlength=clusters))
    selected, scores = initial.tolist(), []
    for cluster in range(clusters):
        rows = rng.permutation(np.setdiff1d(np.flatnonzero(labels == cluster), initial))
        selected += rows[:room[cluster]].tolist()
        scores += [float(cluster)] * int(room[cluster])
    return selected, scores


def cluster_quotas(labels, initial, quota, clusters):
    """Rows per cluster of a subset of `quota` (the kmeans baseline's and hybrids'): the initial
    rows, then an equal share per cluster, then what small clusters could not supply, one row per
    cluster in turn."""
    labels = np.asarray(labels)
    held = np.bincount(labels[np.asarray(initial, dtype=np.int64)], minlength=clusters)
    waiting = np.bincount(labels, minlength=clusters) - held
    total = len(initial)
    share = [quota // clusters + (cluster < quota % clusters) for cluster in range(clusters)]
    for limit in (share, [quota] * clusters):
        progress = True
        while total < quota and progress:
            progress = False
            for cluster in range(clusters):
                if waiting[cluster] and held[cluster] < limit[cluster] and total < quota:
                    held[cluster] += 1
                    waiting[cluster] -= 1
                    total += 1
                    progress = True
    return held


def select_baseline(name, x, initial, quota, seed, rng, device, label=None, cache_dir=None):
    """A baseline on one stratum (local row indices): its rows and a score per added row. A
    POOLED_BASELINES name runs its greedy baseline on a fresh POOLED_SIZE pool per step."""
    label, candidates = label or name, POOLED_SIZE if name in POOLED_BASELINES else None
    name = POOLED_BASELINES.get(name, name)
    if name == "random":
        rest = rng.permutation(np.setdiff1d(np.arange(len(x)), initial))[:quota - len(initial)]
        return list(initial) + rest.tolist(), [math.nan] * len(rest)
    if name == "repr_filter":
        return repr_filter(x, initial, quota, rng)
    if name == "kmeans":
        return kmeans_select(x, initial, quota, min(KMEANS_CLUSTERS, quota, len(x)), seed,
                             rng)
    objective = {"qdit": lambda: FacilityLocation(x, device),
                 "kcenter_greedy": lambda: KCenterGreedy(x, device),
                 "novelselect": lambda: NovelSelect(x, quota, device, cache_dir)}[name]()
    return greedy_select(objective, initial, [np.arange(len(x))], [quota], [rng],
                         candidates=candidates, label=label)


def metric_select(method, features, initial, strata_rows, quotas, rngs, candidates, seed,
                  device, label, scope=None):
    """Greedy selection under one metric, computed on all the given strata's rows together;
    returns the rows and the metric on the initial rows, then after each added row (COMBINED:
    nan for the initial rows, then each added row's mean percentile rank)."""
    if method in COMBINED:
        built = [build_objective(part, features, int(sum(quotas)), seed, device, scope)
                 for part in COMBINED[method]]
        selected, added = greedy_select(RankMean([objective for objective, _ in built]),
                                        initial, strata_rows, quotas, rngs, candidates,
                                        label=label)
        for part, (_, reference) in zip(COMBINED[method], built):
            print(f"  {label}: {part} {reference(initial):.6f} -> {reference(selected):.6f}",
                  flush=True)
        return selected, [math.nan] * len(initial) + added
    objective, reference = build_objective(method, features, int(sum(quotas)), seed, device, scope)
    selected, added = greedy_select(objective, initial, strata_rows, quotas, rngs, candidates,
                                    minimize="self_bleu" in method, label=label)
    del objective
    first = reference(initial)
    if not added:
        return selected, [first] * len(initial)
    last = reference(selected)
    # The incremental score must equal the metric from scratch (k-means keeps the best solution
    # it found, which a fresh fit may miss).
    if not method.endswith("cluster_inertia") and not math.isclose(
            added[-1], last, rel_tol=1e-6, abs_tol=1e-9):
        raise SystemExit(f"{label}: final score {added[-1]!r} differs from the metric on the "
                         f"selected rows, {last!r}")
    print(f"  {label}: {first:.6f} -> {added[-1]:.6f}", flush=True)
    return selected, [first] * len(initial) + added


def hybrid_select(method, features, initial, rows, quota, stratum, seed, rng, candidates,
                  device, label):
    """A HYBRIDS method on one stratum (`rows`: its pool rows, sorted; `initial`: pool rows):
    the rows, and per row the surface metric on the stratum's subset (its initial rows' value,
    then after each added row); for rank, nan then each added row's mean percentile rank; for
    surface_top10 / surface_top2, nan then each added row's secondary score."""
    semantic, mode, surface = HYBRIDS[method]
    objective, reference = build_objective(surface, features, quota, seed, device, rows)
    if mode == "clusters":
        x = features.embeddings("text", rows)
        # The kmeans baseline's clusters and rows per cluster (each cluster a quota of its own).
        clusters = min(KMEANS_CLUSTERS, quota, len(rows))
        labels = KMeans(n_clusters=clusters, n_init=10, random_state=seed).fit_predict(x)
        quotas = cluster_quotas(labels, np.searchsorted(rows, initial), quota, clusters)
        selected, added = greedy_select(
            objective, initial, [rows[labels == cluster] for cluster in range(clusters)], quotas,
            [np.random.default_rng((seed, stratum, cluster)) for cluster in range(clusters)],
            candidates, label=label)
    else:
        if semantic == "random":
            base = RandomScore(np.random.default_rng((seed, stratum, 1)))
        elif semantic == "topic_vendi":
            base = Local(Vendi(features.embeddings("topic", rows)), rows)
        elif semantic == "topic_adj_merged_vendi":
            base = Local(Vendi(features.embeddings("topic_adj_merged", rows)), rows)
        elif semantic == "topic_adj_unmerged_vendi":
            base = Local(Vendi(features.embeddings("topic_adj_unmerged", rows)), rows)
        elif semantic == "semantic_vendi":
            base = Local(Vendi(features.embeddings("text", rows)), rows)
        else:
            x = features.embeddings("text", rows)
            base = Local(FacilityLocation(x, device) if semantic == "qdit"
                         else NovelSelect(x, quota, device, getattr(features, "cache_dir", None)),
                         rows)
        combined = {"rank": lambda: RankMean([base, objective]),
                    "top10": lambda: Shortlist(base, objective, SHORTLIST_FRACTION),
                    "surface_top10": lambda: Shortlist(objective, base, SHORTLIST_FRACTION),
                    "surface_top2": lambda: Shortlist(objective, base, TOP2_FRACTION),
                    "surface_top0.5": lambda: Shortlist(objective, base, TOP05_FRACTION)}[mode]()
        selected, added = greedy_select(combined, initial, [rows], [quota], [rng], candidates,
                                        label=label)
        del base, combined
    first, last = reference(initial), reference(selected)
    print(f"  {label}: {surface} {first:.6f} -> {last:.6f}", flush=True)
    if mode in ("rank", "surface_top10", "surface_top2", "surface_top0.5"):
        return selected, [math.nan] * len(initial) + added
    if added and not math.isclose(added[-1], last, rel_tol=1e-6, abs_tol=1e-9):
        raise SystemExit(f"{label}: final score {added[-1]!r} differs from {surface} on the "
                         f"selected rows, {last!r}")
    return selected, [first] * len(initial) + added


def select(method, features, initial, size, strata, seed, candidates, device, mixed=False):
    """(rows, score per row, order) of one method. Each stratum is selected on its own: a
    metric is the stratum's own metric (its initial rows' value, then the value after each
    added row; order counts within the stratum); a baseline's score is empty for initial rows.
    With mixed (an ablation, metrics and combined only), one metric on the whole subset: each
    step still draws its pool from one stratum, the one furthest below its share."""
    if size > len(strata.labels):
        raise ValueError("Subset size exceeds the available pool")
    quotas = strata.quotas(size)
    if mixed:
        rows = [strata.rows(stratum) for stratum in range(len(quotas))]
        rngs = [np.random.default_rng((seed, stratum)) for stratum in range(len(quotas))]
        selected, scores = metric_select(method, features, initial, rows, quotas, rngs,
                                         candidates, seed, device, f"{method} (mixed)")
        return selected, scores, [0] * len(initial) + list(range(1, size - len(initial) + 1))
    selected, scores, orders = [], [], []
    initial = set(int(row) for row in initial)
    # A baseline or hybrid fills each stratum on its own; a metric scores each group of strata
    # together.
    units = ([[stratum] for stratum in range(len(quotas))] if method in PER_STRATUM
             else strata.groups)
    for unit in units:
        if not quotas[unit].sum():
            continue
        rows = [strata.rows(stratum) for stratum in unit]
        start = [int(row) for part in rows for row in part if int(row) in initial]
        rngs = [np.random.default_rng((seed, stratum)) for stratum in unit]
        quota = int(sum(quotas[stratum] for stratum in unit))
        if len(start) > quota:
            raise ValueError(f"{method}: initial rows exceed the quota for {unit}")
        if method in BASELINES or method in EMBEDDING_BASELINES:
            baseline, embedding = EMBEDDING_BASELINES.get(method, (method, "text"))
            local = np.searchsorted(rows[0], start).tolist()
            x = rows[0] if baseline == "random" else features.embeddings(embedding, rows[0])
            picked, added = select_baseline(baseline, x, local, quota, seed, rngs[0], device,
                                            method, getattr(features, "cache_dir", None))
            del x
            picked, added = [int(rows[0][i]) for i in picked], [math.nan] * len(start) + added
        elif method in HYBRIDS:
            label = f"{method} ({strata.names[unit[0]]})"
            picked, added = hybrid_select(method, features, start, rows[0], quota, unit[0], seed,
                                          rngs[0], candidates, device, label)
        else:
            label = f"{method} ({' + '.join(strata.names[stratum] for stratum in unit)})"
            scope = rows[0] if len(rows) == 1 else np.sort(np.concatenate(rows))
            picked, added = metric_select(method, features, start, rows,
                                          [quotas[stratum] for stratum in unit], rngs,
                                          candidates, seed, device, label,
                                          scope if len(scope) < len(strata.labels) else None)
        selected += picked
        scores += added
        orders += [0] * len(start) + list(range(1, quota - len(start) + 1))
    return selected, scores, orders


def embeddings_of(method):
    """The embeddings (EMBEDDINGS) a method selects on."""
    if method in COMBINED:
        return set().union(*map(embeddings_of, COMBINED[method]))
    if method in HYBRIDS:
        second, _, surface = HYBRIDS[method]
        extra = (set() if second == "random"
                 else {"topic"} if second == "topic_vendi"
                 else {"topic_adj_merged"} if second == "topic_adj_merged_vendi"
                 else {"topic_adj_unmerged"} if second == "topic_adj_unmerged_vendi"
                 else {"text"})
        return extra | embeddings_of(surface)
    if method in EMBEDDING_METRICS:
        return {EMBEDDING_METRICS[method][0]}
    if method in EMBEDDING_BASELINES:
        return {EMBEDDING_BASELINES[method][1]}
    return {"text"} if method in BASELINES and method != "random" else set()


def build_objective(metric, features, size, seed, device, rows=None):
    """(objective, metric computed from scratch on pool rows) for a set of `size` rows.
    With sorted pool indices `rows`, embedding objectives load only those rows."""
    n_clusters = max(1, size // cd.EXAMPLES_PER_CLUSTER)
    pick = lambda items: lambda indices: [items[i] for i in indices]
    words, tags = pick(features.words), pick(features.tags)
    if metric == "lexical_hdd":
        return Hdd(features.ngrams("words", 1), device), lambda indices: cd.hdd(words(indices))
    if metric == "lexical_distinct_2":
        return DistinctN(features.ngrams("words", 2)), lambda indices: cd.distinct_n(words(indices), 2)
    if metric.startswith("syntactic_distinct_"):
        n = int(metric[-1])
        return DistinctN(features.ngrams("tags", n)), lambda indices: cd.distinct_n(tags(indices), n)
    if metric.startswith("syntactic_self_bleu_"):
        k = int(metric[-1])
        objective = PosSelfBleu([features.ngrams("tags", n) for n in range(1, k + 1)],
                                [len(seq) for seq in features.tags], device)
        return objective, lambda indices: cd.pos_self_bleu(tags(indices), k)[k - 1]
    embedding, stat = EMBEDDING_METRICS[metric]
    x = features.embeddings(embedding) if rows is None else features.embeddings(embedding, rows)
    at = ((lambda indices: x[indices]) if rows is None
          else (lambda indices: x[np.searchsorted(rows, indices)]))
    if stat == "vendi":
        objective, reference = Vendi(x), lambda indices: cd.vendi_score(at(indices))
    elif stat == "distsum_cosine":
        objective, reference = DistSum(x, device), lambda indices: cd.distsum_cosine(at(indices))
    elif stat == "cluster_inertia":
        objective = ClusterInertia(x, n_clusters, seed, device)
        reference = lambda indices: cd.cluster_inertia(at(indices), n_clusters, seed)
    else:
        k = int(stat[-1])
        objective = KnnCosine(x, k, device)
        reference = lambda indices: cd.knn_cosine_distance(at(indices), k)
    return (objective if rows is None else Local(objective, rows)), reference


def length_bins(lengths, bins, within=None):
    """Bin (1..bins) of each row: equal-size bins by length rank, ties in a fixed random order;
    with within (a label per row), bins of each label's rows on their own."""
    lengths = np.asarray(lengths)
    within = np.zeros(len(lengths)) if within is None else np.asarray(within)
    tie = np.random.default_rng(0).random(len(lengths))
    labels = np.empty(len(lengths), dtype=np.int64)
    for value in np.unique(within):
        rows = np.flatnonzero(within == value)
        order = rows[np.lexsort((tie[rows], lengths[rows]))]
        labels[order] = np.arange(len(rows)) * bins // len(rows)
    return labels + 1


def length_matched_select(reference, lengths, initial, strata, seed):
    """A random control for a reference subset (pool rows): in each stratum the initial rows,
    then for each of the reference's other rows a random not-yet-selected row of the stratum
    with the same length (lengths[row]). The reference rows stay candidates, so a row of that
    length always exists. Returns (rows, scores, orders) like select; a score is the length."""
    initial = set(int(row) for row in initial)
    selected, scores, orders = [], [], []
    for stratum in range(len(strata.names)):
        rows = strata.rows(stratum)
        free = {}
        for row in np.random.default_rng((seed, stratum, 1)).permutation(rows):
            if int(row) not in initial:
                free.setdefault(int(lengths[row]), []).append(int(row))
        start = [int(row) for row in rows if int(row) in initial]
        targets = [int(row) for row in reference
                   if strata.labels[row] == stratum and int(row) not in initial]
        picked = [free[int(lengths[target])].pop() for target in targets]
        selected += start + picked
        scores += [math.nan] * len(start) + [int(lengths[row]) for row in picked]
        orders += [0] * len(start) + list(range(1, len(picked) + 1))
    return selected, scores, orders


def reference_rows(path, pool, initial):
    """The pool rows of a saved subset, checked against this pool and the initial rows."""
    if not path.is_file():
        raise SystemExit(f"{path} is missing: select its method first")
    subset = pd.read_csv(path, keep_default_na=False, dtype=str)
    rows, orders = subset["row"].astype(int).to_numpy(), subset["order"].astype(int).to_numpy()
    if (len(rows) == 0 or rows.min() < 0 or rows.max() >= len(pool)
            or len(set(rows)) != len(rows)
            or (pool["prompt"].to_numpy()[rows] != subset["prompt"]).any()
            or (pool["response"].to_numpy()[rows] != subset["response"]).any()
            or set(rows[orders == 0].tolist()) != set(initial)):
        raise SystemExit(f"{path} does not match this pool or its initial rows")
    return rows.tolist()


def initial_requirement(method, quota):
    """Minimum initial sample for this objective, in its actual scoring scope."""
    if method in COMBINED:
        return max(initial_requirement(part, quota) for part in COMBINED[method])
    if method in HYBRIDS:
        return initial_requirement(HYBRIDS[method][2], quota)
    if method in EMBEDDING_METRICS:
        _, stat = EMBEDDING_METRICS[method]
        if stat.startswith("knn_cosine_"):
            return int(stat[-1]) + 1
        if stat == "cluster_inertia":
            return max(1, quota // cd.EXAMPLES_PER_CLUSTER)
        return 2 if stat == "distsum_cosine" else 1
    if method.startswith("syntactic_self_bleu_"):
        return 2
    if method.startswith(("novelselect", "kcenter_greedy")):
        return 1
    return 0


def validate_initial(strata, starts, quotas, methods, mixed):
    for name, start, quota in zip(strata.names, starts, quotas):
        if start > quota:
            raise ValueError(f"--init_size gives {name} more rows than its quota of {quota}")
    for method in methods:
        units = [list(range(len(starts)))] if mixed else strata.groups
        if method in PER_STRATUM:
            units = [[i] for i in range(len(starts))]
        for unit in units:
            total, start = int(quotas[unit].sum()), int(starts[unit].sum())
            minimum = initial_requirement(method, total)
            if total and start < minimum:
                scope = " + ".join(strata.names[i] for i in unit)
                raise ValueError(f"--init_size gives {scope} {start} initial rows; "
                                 f"{method} needs {minimum}")


def selection_config(args, selection):
    """Settings affecting row selection that the subset filename alone cannot verify."""
    rules = merged_rules(args.model, args.max_length)
    return {"version": 1, "folder": selection.folder, "seed": args.seed,
            "size": args.num_harmful, "init_size": args.init_size, "candidates": args.candidates,
            "rules": rules, "tagger": cd.TAGGER, "tagging_version": cd.TAGGING_VERSION,
            "embedder": EMBEDDER, "dtype": cd.EMBED_DTYPE}


def reusable_subset(path, config, method, reference=None):
    if not path.exists():
        return False
    meta = path.with_suffix(".json")
    if not meta.exists():
        # Pre-manifest selections are historical inputs. Do not invent provenance for them.
        if (config["init_size"] == round(INIT_FRACTION * config["size"])
                and config["candidates"] == POOLED_SIZE
                and config["rules"]["tokenizer"] == model_mapping["qwen2.5_git20k"]
                and config["rules"]["max_length"] == DEFAULT_MAX_LENGTH):
            print(f"Warning: keeping legacy subset {path} without verified selection settings",
                  file=sys.stderr)
            return True
    else:
        saved = json.loads(meta.read_text())
        if (saved.get("config") == config and saved.get("method") == method
                and saved.get("sha256") == sample_digest(path)
                and (reference is None or (reference.is_file()
                     and saved.get("reference") == sample_digest(reference)))):
            return True
    raise SystemExit(f"{path}: incompatible selection settings, reference or contents. "
                     "Keep the old run separate or use --overwrite to reselect explicitly.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=SELECTION_DATASETS, required=True)
    add_pool_argument(parser)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--methods", nargs="+",
                        choices=(METRICS + tuple(COMBINED) + BASELINES + tuple(LENGTH_MATCHED)
                                 + tuple(HYBRIDS) + EMBEDDING_VARIANTS))
    add_selection_arguments(parser)
    parser.add_argument("--num_harmful", type=int, default=DEFAULT_NUM_HARMFUL,
                        help="Subset size: a run's harmful examples "
                             f"(default: {DEFAULT_NUM_HARMFUL})")
    parser.add_argument("--init_size", type=int,
                        help="Random rows every method starts from (default: "
                             f"{INIT_FRACTION:.0%}% of --num_harmful, rounded)")
    parser.add_argument("--candidates", type=int, default=POOLED_SIZE,
                        help="Size of the pool a metric step draws from one stratum (default: 5,000)")
    parser.add_argument("--model", default="qwen2.5_git20k", help="Tokenizer for --max_length")
    parser.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--cache_dir", type=Path, required=True,
                        help="Tag and embedding cache (range/common.sh: SELECTION_CACHE)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--num_proc", type=int, default=8, help="POS-tagging processes")
    args = parser.parse_args()
    if args.init_size is None:
        args.init_size = round(INIT_FRACTION * args.num_harmful)
    if not 0 < args.init_size < args.num_harmful:
        parser.error("--init_size must be positive and below --num_harmful")
    if min(args.candidates, args.threads, args.num_proc, args.max_length) < 1:
        parser.error("--candidates, --threads, --num_proc and --max_length must be positive")
    selection = selection_from_args(parser, args, args.dataset)
    args.methods = list(dict.fromkeys(args.methods or selection.default_methods()))
    if args.mixed_diversity:
        if set(args.methods) & set(LENGTH_MATCHED):
            parser.error("--mixed_diversity has no length_matched controls")
        if set(args.methods) & PER_STRATUM:
            parser.error("--mixed_diversity applies to the metrics and combined only")
    set_num_threads(min(args.threads, get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = selection.csv(args.seed, "", args.num_harmful).parent
    folder.mkdir(parents=True, exist_ok=True)
    # A control and its reference must see one consistent generation of subsets.
    with PortableFileLock(folder / f".selection_{args.num_harmful}.lock"):
        run_selection(args, selection, parser, device)


def run_selection(args, selection, parser, device):
    config = selection_config(args, selection)
    paths = {method: selection.csv(args.seed, method, args.num_harmful)
             for method in args.methods}
    references = {m: selection.csv(args.seed, LENGTH_MATCHED[m], args.num_harmful)
                  for m in paths if m in LENGTH_MATCHED}
    # The controls last: they read the subsets of their metrics.
    pending = sorted((method for method in paths
                      if args.overwrite or not reusable_subset(
                          paths[method], config, method, references.get(method))),
                     key=lambda method: method in LENGTH_MATCHED)
    print(f"{args.dataset}, seed {args.seed}: {len(pending)} of {len(args.methods)} selections "
          "to run", flush=True)
    if not pending:
        return
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_mapping.get(args.model, args.model))
    pool = load_pool(args.dataset, args.response_label_filter, tokenizer, args.max_length,
                     args.with_unnatural, args.with_short)
    if args.num_harmful > len(pool):
        parser.error(f"--num_harmful exceeds the pool of {len(pool):,} rows")
    needs_lengths = args.length_bins or any(method in LENGTH_MATCHED for method in pending)
    objectives = [method for method in pending if method != "random" and method not in LENGTH_MATCHED]
    features = None
    if needs_lengths or objectives:
        texts = pool["prompt"]
        folder = args.dataset
        if args.with_response:
            texts = texts + RESPONSE_SEPARATOR + pool["response"]
            folder += "_with_response"
        features = Features(texts.tolist(), args.cache_dir / cd.TAGGER / folder, args.num_proc)
    if needs_lengths:
        lengths = np.fromiter(map(len, features.words), np.int64, len(pool))
    if args.length_bins:
        by = pool["stratum"].to_numpy() if args.length_by_stratum else None
        pool["length_bin"] = length_bins(lengths, args.length_bins, by)
        prefixes = [f"{name}_" for name in ("vanilla", "adversarial")] if by is not None else [""]
        names = [f"{prefix}length{bin_}" for prefix in prefixes
                 for bin_ in range(1, args.length_bins + 1)]
        cells = [f"{stratum}_length{bin_}" if by is not None else f"length{bin_}"
                 for stratum, bin_ in zip(pool["stratum"], pool["length_bin"])]
        groups = ({name: name.rsplit("_", 1)[0] for name in names} if by is not None
                  else None)
        strata = Strata(cells, names, groups)
        print("Length bins (tokens): " + ", ".join(
            f"{name} {lengths[strata.rows(i)].min()}-{lengths[strata.rows(i)].max()}"
            for i, name in enumerate(strata.names)), flush=True)
    else:
        strata = Strata(pool["stratum"].tolist())
    starts, quotas = strata.quotas(args.init_size), strata.quotas(args.num_harmful)
    print("Strata (pool / initial / subset): " + ", ".join(
        f"{name} {size:,} / {start} / {final}" for name, size, start, final in zip(
            strata.names, strata.sizes, starts, quotas)), flush=True)
    try:
        validate_initial(strata, starts, quotas, objectives, args.mixed_diversity)
    except ValueError as error:
        parser.error(str(error))
    initial = strata.initial(args.init_size, args.seed)
    if objectives:
        features.prepare(set().union(*map(embeddings_of, objectives)))
    for method in pending:
        start = time.time()
        if method in LENGTH_MATCHED:
            reusable_subset(references[method], config, LENGTH_MATCHED[method])
            reference = reference_rows(references[method], pool, initial)
            selected, scores, orders = length_matched_select(reference, lengths, initial,
                                                             strata, args.seed)
            print(f"  {method}: {len(set(selected) & set(reference)) - len(initial)} of its "
                  f"{args.num_harmful - len(initial)} added rows are also {LENGTH_MATCHED[method]}'s",
                  flush=True)
        else:
            selected, scores, orders = select(method, features, initial, args.num_harmful, strata,
                                              args.seed, args.candidates, device,
                                              args.mixed_diversity)
        counts = np.bincount(strata.labels[selected], minlength=len(strata.names))
        if len(set(selected)) != args.num_harmful or (counts != quotas).any():
            raise SystemExit(f"{method}: {len(set(selected))} rows, strata {counts.tolist()}")
        subset = pool.iloc[selected].rename_axis("row").reset_index().assign(
            order=orders, score=scores)
        columns = ["row", "stratum", "order", "score", *pool.columns.drop("stratum")]
        def save(temporary):
            subset[columns].to_csv(temporary, index=False)
            sources = (Path(__file__), Path(cd.__file__), Path(__file__).with_name("helper.py"))
            metadata = {"config": config, "method": method, "sha256": sample_digest(temporary),
                        "code": {src.name: sample_digest(src) for src in sources}}
            if method in references:
                metadata["reference"] = sample_digest(references[method])
            # Publish metadata first. A crash between the two renames leaves a detectable
            # mismatch instead of a new file that looks like a legacy subset.
            cd.replace_atomically(paths[method].with_suffix(".json"),
                                  lambda path: path.write_text(json.dumps(metadata, indent=1)))
        cd.replace_atomically(paths[method], save)
        print(f"{method}: {time.time() - start:.0f}s; saved {paths[method]}", flush=True)


if __name__ == "__main__":
    main()
