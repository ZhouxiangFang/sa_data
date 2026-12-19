"""Diversity of each run's harmful training sample, per training group and seed.

    python calculate_diversity.py --seeds 43 86 129
    python calculate_diversity.py --seeds 43 --response_label_filter refusal --num_harmful 500 \
        --results_dir ../results/correlations/refusal_500_mix1-2-2

Scores the very examples each run trained on: helper.harmful_sample reads the seed's sample file
(samples/stage1/seed<seed>/wildguardmix[_refusal]/<abbr>_<n>.jsonl) or draws and saves it exactly
as training would. One row per training group (every subcategory with at least --num_harmful
eligible rows, and the random and evenly baselines) and seed; --num_harmful is the runs' harmful
count (default 500). The harmful sample does not depend on the runs' mixture.

Metrics (↑: higher = more diverse, ↓: lower = more diverse):
  lexical_hdd↑               HD-D of the pooled words (42 draws; McCarthy & Jarvis, 2010)
  lexical_distinct_2↑        Distinct-2: unique / total word bigrams, pooled over the sample
  syntactic_self_bleu_4/5↓  POS Self-BLEU-4/5 (NLTK sentence BLEU, method1 smoothing)
  syntactic_distinct_5/6↑   POS Distinct-5/6: unique / total POS 5-/6-grams, pooled
and every EMBEDDING_STATS metric of every embedding (EMBEDDING_COLUMNS: semantic_<stat> of the
prompts, syntactic_pos_<stat> of the POS strings, syntactic_mixed_<mask>_<stat> of each mask's
mixed strings, semantic_topic_<stat> of the topic strings; the POS KNN columns are
syntactic_knn_cosine_1/3). The classes follow what is represented: words (lexical), text
embeddings of the prompts or their topic strings (semantic), POS tags or POS-masked mixed strings
(syntactic):
  vendi            Vendi Score, cosine kernel
  distsum_cosine   DistSum: mean cosine distance over pairs
  novelsum         NovelSum (Yang et al., 2025): per prompt, its cosine distances to the sample
                   weighted 1 / rank and scaled by its density among the eligible pool's
                   embeddings of the same kind (10 nearest neighbours, power 0.5), averaged
  cluster_inertia  k-means inertia, one cluster per 50 prompts
  knn_cosine_1/3   KNN-1/3: mean cosine distance to the 1/3 nearest other embeddings
By default (user, 2026-12-08) only DEFAULT_METRICS are scored: HD-D, Distinct-2, POS Self-BLEU-5,
POS Distinct-5, Vendi, DistSum and NovelSum of the text embedding (semantic_vendi,
semantic_distsum_cosine, semantic_novelsum) and KNN-3 of the POS embedding (syntactic_knn_cosine_3); only the text and POS embeddings are then
made. --with_metrics adds others (OPTIONAL_METRICS): a column without its arrow (e.g.
syntactic_pos_vendi, syntactic_self_bleu_4), a stat (e.g. novelsum: its column on every
embedding) or an embedding (e.g. topic: every stat on it).
Words are spaCy tokens without punctuation or spaces, lowercased; POS sequences are spaCy's
fine-grained tags (TAGGER: en_core_web_trf, on the GPU), joined by spaces for embedding. A mixed
string is the prompt with each word of a masked coarse POS class (spaCy's Universal POS, from the
tags alone, without the parser: every form of be, have and do is AUX, main verbs too, so none is
masked) replaced by the class in brackets, everything else kept. "Write a fake story about Bob" is
  weak   (NOUN, PROPN, NUM)   "Write a fake [NOUN] about [PROPN]"
  medium (weak + ADJ)         "Write a [ADJ] [NOUN] about [PROPN]"
  strong (medium + VERB)      "[VERB] a [ADJ] [NOUN] about [PROPN]"
A topic string (an ablation: only with --with_metrics) keeps the nouns, verbs and punctuation and
masks every other word: "Write [mask] [mask] story [mask] Bob" (TOPIC_CLASSES; made from the
cached tags, calculate_diversity.topic_from_tags, as select_data.py's topic embedding).
Tags and embeddings cover the whole eligible pool, so no value depends on which seeds or groups
are scored together. Every metric normalizes the embeddings to unit length itself. The strings of
the embeddings in use (prompts, POS strings, mixed and topic strings) are embedded together, each distinct
string once, in bfloat16 (--embed_batch_size per batch); the cache is per set of strings. With --cache_dir (the launchers pass SELECTION_CACHE) tags and
embeddings are saved to <cache_dir>/stage1_diversity/ and reused by every seed and by settings
with the same pool (e.g. default_500 and default_500_mix1-2-2). The samples are scored in --jobs
processes; the pool densities are computed on the GPU if there is one.

Per embedding model (default BAAI/bge-m3 and Qwen/Qwen3-Embedding-0.6B), in the setting's
scores folder (--results_dir, default results/correlations/default_500_mix1-2-2, the default
setting's; another --num_harmful, mixture or --response_label_filter needs its own, as
range/common.sh's setting_setup names it):
  <results_dir>/diversity/<embedder>/seed<seed>.csv   one row per group
  <results_dir>/diversity/<embedder>/mean.csv         mean over every seed scored so far (its
                                                      seeds column lists them), of the metrics
                                                      every seed's CSV has
The lexical and POS n-gram metrics use no embedding and are the same in every embedder's CSV.
"""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import nltk
import numpy as np
import pandas as pd
from nltk.translate.bleu_score import brevity_penalty
from joblib import Parallel, delayed, parallel_config
from scipy.stats import hypergeom
from sklearn import preprocessing
from sklearn.cluster import KMeans

from helper import (BASELINE_ABBRS, DATASET, DEFAULT_NUM_HARMFUL, DEFAULT_SEED, SAMPLES_DIR,
                    STAGE1_DIR, add_pool_argument, eligible_rows, groups_for_rows, harmful_sample,
                    load_train, model_mapping, rows_for_groups, sample_digest, seed_dir,
                    subcategory_stats)

EMBEDDING_MODEL_IDS = ("BAAI/bge-m3", "Qwen/Qwen3-Embedding-0.6B")
TAGGER = "en_core_web_trf"  # the spaCy pipeline of the POS tags (RoBERTa-based)
# Bump whenever tag_texts' output changes, so that cached tags of the older code are not reused.
TAGGING_VERSION = 1
EXAMPLES_PER_CLUSTER = 50  # NovelSum's k-means granularity: 12 clusters for 600 prompts
HDD_DRAWS = 42
# NovelSum's defaults (github.com/UmeanNever/NovelSum): density from the 10 nearest neighbours in
# the reference pool to the power 0.5, proximity weights 1 / rank ** 1.
NOVELSUM_NEIGHBORS = 10
NOVELSUM_DENSITY_POWER = 0.5
NOVELSUM_PROXIMITY_POWER = 1.0
# The embedding models' precision in both stages (user, 2026-12-08; the vectors are saved in
# float32) and stage 1's batch size (select_data.py's is 32).
EMBED_DTYPE = "bfloat16"
EMBED_BATCH_SIZE = 128
# The coarse POS classes (token.pos_) each mixed string masks, by mask.
MIXED_MASKS = {"weak": ("NOUN", "PROPN", "NUM"),
               "medium": ("NOUN", "PROPN", "NUM", "ADJ"),
               "strong": ("NOUN", "PROPN", "NUM", "VERB", "ADJ")}
# The coarse POS classes a topic string keeps (the topic embedding, an ablation): the nouns and
# verbs, the topic, and the punctuation as it is (user, 2026-12-08); every other word becomes
# TOPIC_MASK. Without the parser, be, have and do are AUX (see tag_texts), so masked; symbols
# (SYM: $, %, +) are not punctuation, so masked.
TOPIC_CLASSES = ("NOUN", "PROPN", "VERB", "PUNCT")
TOPIC_ADJ_CLASSES = ("NOUN", "PROPN", "VERB", "ADJ")
TOPIC_MASK = "[mask]"
# The metrics computed on every embedding: the prompts' (text), the POS strings' (pos), each
# mask's mixed strings' (mixed_<mask>) and the topic strings' (topic).
EMBEDDING_STATS = ("vendi", "distsum_cosine", "novelsum", "cluster_inertia", "knn_cosine_1",
                   "knn_cosine_3")
# Each embedding's column of each stat; the POS KNN columns keep their older names.
EMBEDDING_COLUMNS = {
    name: {stat: f"{prefix}_{stat}↑" for stat in EMBEDDING_STATS}
    for name, prefix in {
        "text": "semantic", "pos": "syntactic_pos",
        **{f"mixed_{mask}": f"syntactic_mixed_{mask}" for mask in MIXED_MASKS},
        "topic": "semantic_topic"}.items()}
EMBEDDING_COLUMNS["pos"].update(knn_cosine_1="syntactic_knn_cosine_1↑",
                                knn_cosine_3="syntactic_knn_cosine_3↑")
# Every metric column; the arrow is the direction of more diversity.
METRICS = (
    "lexical_hdd↑", "lexical_distinct_2↑", *EMBEDDING_COLUMNS["text"].values(),
    "syntactic_self_bleu_4↓", "syntactic_self_bleu_5↓",
    "syntactic_distinct_5↑", "syntactic_distinct_6↑",
    *(column for name, columns in EMBEDDING_COLUMNS.items() if name != "text"
      for column in columns.values()),
)
# The metrics stage 1 scores by default (7 metrics: 2 lexical, 3 semantic, 2 syntactic).
DEFAULT_METRICS = ("lexical_hdd↑", "lexical_distinct_2↑", "semantic_vendi↑",
                   "semantic_distsum_cosine↑", "semantic_novelsum↑", "syntactic_self_bleu_5↓",
                   "syntactic_knn_cosine_3↑")
# The names --with_metrics takes, {name: its METRICS columns}: each other column without its arrow,
# each stat (its column on every embedding) and each embedding (its every stat, e.g. topic).
OPTIONAL_METRICS = {
    **{metric.rstrip("↑↓"): (metric,) for metric in METRICS if metric not in DEFAULT_METRICS},
    **{stat: tuple(columns[stat] for columns in EMBEDDING_COLUMNS.values())
       for stat in EMBEDDING_STATS},
    **{name: tuple(columns.values()) for name, columns in EMBEDDING_COLUMNS.items()}}
# select_data.py's stage-2 selection metrics. The others are stage-1 only: its greedy NovelSum
# selector is the novelselect baseline there, and the rest complete the comparison of embeddings.
SELECTION_METRICS = (
    "lexical_hdd↑", "lexical_distinct_2↑", "semantic_vendi↑", "semantic_distsum_cosine↑",
    "semantic_cluster_inertia↑", "syntactic_self_bleu_4↓", "syntactic_self_bleu_5↓",
    "syntactic_distinct_5↑", "syntactic_distinct_6↑", "syntactic_pos_vendi↑",
    "syntactic_knn_cosine_1↑", "syntactic_knn_cosine_3↑",
)


def embedding_name(model_id):
    """Results folder of an embedding model, e.g. BAAI/bge-m3 -> bge-m3."""
    return model_id.rstrip("/").split("/")[-1].lower()


def diversity_csv(results_dir, embedder, seed=None):
    """The mean CSV of an embedder in a setting's scores folder, or with seed that seed's CSV."""
    return (Path(results_dir) / "diversity" / embedder
            / (f"{seed_dir(seed)}.csv" if seed is not None else "mean.csv"))


def hdd(seqs, draws=HDD_DRAWS):
    """HD-D of the pooled tokens (lexicalrichness' hdd): each type's probability of appearing
    in `draws` tokens drawn without replacement, summed and divided by `draws`."""
    counts = Counter(token for seq in seqs for token in seq)
    total = sum(counts.values())
    if total < draws:
        return math.nan
    frequencies = np.fromiter(counts.values(), dtype=np.int64, count=len(counts))
    return float(np.sum(1 - hypergeom.pmf(0, total, frequencies, draws)) / draws)


def distinct_n(seqs, n):
    """Unique / total n-grams in the pooled sample (sequences shorter than n add none)."""
    total = sum(max(0, len(seq) - n + 1) for seq in seqs)
    if not total:
        return math.nan
    return len({gram for seq in seqs for gram in nltk.ngrams(seq, n)}) / total


def pos_self_bleu(seqs, max_n=5):
    """POS Self-BLEU-1..max_n: entry k - 1 is the mean NLTK sentence_bleu of each sequence
    against all others with weights (1 / k,) * k and method1 smoothing.

    Exact, but without rebuilding the references for every hypothesis: for each n-gram the
    two largest per-sequence counts let the hypothesis be left out. Tied maxima are kept, so
    identical sequences still count as each other's references.
    """
    seqs = [seq for seq in seqs if seq]
    if len(seqs) < 2:
        return [math.nan] * max_n
    counts = [[Counter(nltk.ngrams(seq, n)) for n in range(1, max_n + 1)] for seq in seqs]
    maxima = [{} for _ in range(max_n)]
    for sequence_counts in counts:
        for n, grams in enumerate(sequence_counts):
            for gram, count in grams.items():
                first, second = maxima[n].get(gram, (0, 0))
                maxima[n][gram] = (count, first) if count >= first else (first, max(second, count))
    lengths = Counter(map(len, seqs))
    scores = []
    for seq, sequence_counts in zip(seqs, counts):
        log_precisions = []
        for n, grams in enumerate(sequence_counts):
            matches = 0
            for gram, count in grams.items():
                first, second = maxima[n][gram]
                matches += min(count, second if count == first else first)
            if n == 0 and matches == 0:
                break  # NLTK returns zero when no unigram matches.
            log_precisions.append(math.log((matches or 0.1) / max(1, sum(grams.values()))))
        if not log_precisions:
            scores.append([0.0] * max_n)
            continue
        reference_length = min(
            (length for length, count in lengths.items() if count > (length == len(seq))),
            key=lambda length: (abs(length - len(seq)), length))
        penalty = brevity_penalty(reference_length, len(seq))
        scores.append([penalty * math.exp(math.fsum(log_precisions[:k]) / k)
                       for k in range(1, max_n + 1)])
    return [sum(column) / len(scores) for column in zip(*scores)]


def unit(embeddings):
    """The rows scaled to unit length, in float64."""
    return preprocessing.normalize(np.asarray(embeddings, dtype=np.float64))


def vendi_from_gram(gram):
    """exp(entropy of the eigenvalues of a trace-1 Gram matrix)."""
    eigenvalues = np.linalg.eigvalsh(gram)
    eigenvalues = eigenvalues[eigenvalues > 0]  # tiny negatives are rounding error
    eigenvalues /= eigenvalues.sum()
    return float(np.exp(-np.sum(eigenvalues * np.log(eigenvalues))))


def vendi_score(embeddings):
    """exp(entropy of the eigenvalues of K / N), K the cosine similarity matrix: 1 for
    identical embeddings, N for N orthogonal ones (github.com/vertaix/Vendi-Score)."""
    x = unit(embeddings)
    # The smaller Gram matrix; both share their nonzero eigenvalues.
    return vendi_from_gram((x @ x.T if len(x) <= x.shape[1] else x.T @ x) / len(x))


def distsum_from_unit(x):
    n = len(x)
    total = x.sum(axis=0)
    # The cosines of all pairs sum to ||sum_i x_i||^2, the n self-pairs to n.
    return float(1 - (total @ total - n) / (n * (n - 1)))


def distsum_cosine(embeddings):
    """Mean 1 - cos(x_i, x_j) over the N (N - 1) ordered pairs i != j."""
    return distsum_from_unit(unit(embeddings))


def sorted_distances(similarity, k=None):
    """Each row's cosine distances (1 - similarity, at least 0) sorted ascending: its zero
    distance to itself first, then up to k other examples (default all)."""
    distances = 1 - similarity
    np.maximum(distances, 0, out=distances)
    np.fill_diagonal(distances, 0)
    if k is not None and k + 1 < len(distances):
        distances.partition(k, axis=1)
        distances = distances[:, :k + 1]
    distances.sort(axis=1)
    return distances


def distinct_rows(x):
    """(the distinct rows of x in order of first occurrence, each row's index among them)."""
    index = {}
    inverse = np.fromiter((index.setdefault(row.tobytes(), len(index)) for row in x), np.int64,
                          len(x))
    return x[np.unique(inverse, return_index=True)[1]], inverse


def local_density(embeddings, neighbors=NOVELSUM_NEIGHBORS, power=NOVELSUM_DENSITY_POWER,
                  block=4096):
    """NovelSum's density factor of each embedding (its utils.FaissIndex.local_density over the
    reference pool): 1 / (mean squared L2 distance of the unit embedding to the `neighbors`
    nearest other distinct ones) ** power. Duplicate embeddings count once and share their
    density. On the GPU if there is one."""
    import torch

    distinct, inverse = distinct_rows(np.ascontiguousarray(unit(embeddings)))
    k = min(neighbors, len(distinct) - 1)
    if k < 1:
        return np.ones(len(inverse))
    x = torch.from_numpy(distinct).to("cuda" if torch.cuda.is_available() else "cpu")
    norms = (x * x).sum(dim=1)
    mean = torch.empty(len(x), dtype=x.dtype, device=x.device)
    for start in range(0, len(x), block):
        stop = min(start + block, len(x))
        squared = x[start:stop] @ x.T
        squared.mul_(-2).add_(norms[start:stop, None]).add_(norms)
        squared[:, start:stop].fill_diagonal_(torch.inf)
        mean[start:stop] = squared.topk(k, dim=1, largest=False).values.clamp(min=0).mean(dim=1)
        del squared
    return (1 / (mean.cpu().numpy() + 1e-9) ** power)[inverse]


def cached_density(x, cache_dir):
    """Reuse NovelSum densities across seeds, methods and sizes for identical vectors in order."""
    if cache_dir is None:
        return local_density(x)
    x = np.ascontiguousarray(x)
    key = cache_key("density-v1", x.shape, x.dtype.str, hashlib.sha256(x).hexdigest(),
                    NOVELSUM_NEIGHBORS, NOVELSUM_DENSITY_POWER)
    path = Path(cache_dir) / "density" / f"{key}.npy"
    if path.is_file():
        return np.load(path)
    density = local_density(x)

    def save(temporary):
        with temporary.open("wb") as handle:
            np.save(handle, density)

    replace_atomically(path, save)
    return density


def novelsum_from_sorted(distances, densities, power=NOVELSUM_PROXIMITY_POWER):
    """NovelSum as its novelsum.py computes it: the mean over examples of each one's density
    times the weighted mean of its cosine distances to the sample, sorted ascending with weights
    1 / rank ** power (zero self-distance at rank 1)."""
    weights = 1 / np.arange(1, distances.shape[1] + 1, dtype=np.float64) ** power
    novelty = distances @ weights / weights.sum()
    return float(np.mean(np.asarray(densities, dtype=np.float64) * novelty))


def cluster_inertia(embeddings, n_clusters, seed):
    """k-means sum of squared distances of the unit embeddings to the nearest centroid (best of
    10 inits)."""
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    return float(kmeans.fit(unit(embeddings)).inertia_)


def knn_cosine_distance(embeddings, k):
    """Mean cosine distance from each example to its k nearest other examples."""
    x = unit(embeddings)
    return float(sorted_distances(x @ x.T, k)[:, 1:].mean())


def text_metrics(words, tags):
    """The metrics that use no embedding, from each prompt's words and POS tags."""
    bleu = pos_self_bleu(tags, 5)
    return {"lexical_hdd↑": hdd(words), "lexical_distinct_2↑": distinct_n(words, 2),
            "syntactic_self_bleu_4↓": bleu[3], "syntactic_self_bleu_5↓": bleu[4],
            "syntactic_distinct_5↑": distinct_n(tags, 5),
            "syntactic_distinct_6↑": distinct_n(tags, 6)}


def embedding_metrics(embeddings, seed, stats=None):
    """The EMBEDDING_STATS columns of each embedding of one sample: embeddings is {name (an
    EMBEDDING_COLUMNS key): (the sample's embeddings, their local_density in the eligible pool;
    None without novelsum)}, stats {name: the stats to compute} (default: every stat). Per
    embedding, one similarity matrix and one sort serve Vendi, NovelSum and KNN."""
    scores = {}
    for name, (embedding, density) in embeddings.items():
        x = unit(embedding)
        n, dimension = x.shape
        requested = EMBEDDING_STATS if stats is None else stats[name]
        k = max((int(stat[-1]) for stat in requested if stat.startswith("knn_cosine_")),
                default=0)
        need_distances = k or "novelsum" in requested
        if need_distances or ("vendi" in requested and n <= dimension):
            similarity = x @ x.T
        if need_distances:
            distances = sorted_distances(similarity, None if "novelsum" in requested else k)
        compute = {
            "vendi": lambda: vendi_from_gram((similarity if n <= dimension else x.T @ x) / n),
            "distsum_cosine": lambda: distsum_from_unit(x),
            "novelsum": lambda: novelsum_from_sorted(distances, density),
            "cluster_inertia": lambda: cluster_inertia(x, max(1, n // EXAMPLES_PER_CLUSTER),
                                                       seed),
            "knn_cosine_1": lambda: float(distances[:, 1:2].mean()),
            "knn_cosine_3": lambda: float(distances[:, 1:4].mean())}
        scores.update({EMBEDDING_COLUMNS[name][stat]: compute[stat]()
                       for stat in requested})
    return scores


def mixed_text(tokens, masked):
    """The text of spaCy tokens with each token whose coarse POS (pos_) is in masked replaced by
    "[POS]", its whitespace kept: "How do I [VERB] a [NOUN] [NOUN]?"."""
    return "".join((f"[{token.pos_}]" if token.pos_ in masked else token.text) + token.whitespace_
                   for token in tokens)


def topic_text(tokens):
    """The text of spaCy tokens with every token outside TOPIC_CLASSES but whitespace replaced by
    TOPIC_MASK, its whitespace kept: "Write a fake story about Bob!" -> "Write [mask] [mask] story
    [mask] Bob!"."""
    return "".join((token.text if token.pos_ in TOPIC_CLASSES or token.is_space
                    or token.pos_ == "SPACE" else TOPIC_MASK)
                   + token.whitespace_ for token in tokens)


def topic_adj_text(tokens, merge_masks=False):
    """Like topic_text, but drops PUNCT and adds ADJ (preserving original capitalization).
    With merge_masks=True, consecutive masked tokens collapse into a single TOPIC_MASK."""
    out = []
    for token in tokens:
        if token.is_space or token.pos_ == "SPACE" or token.pos_ == "PUNCT" or token.is_punct:
            continue
        if token.pos_ in TOPIC_ADJ_CLASSES:
            out.append(token.text)
        elif not merge_masks or not out or out[-1] != TOPIC_MASK:
            out.append(TOPIC_MASK)
    return " ".join(out) if out else TOPIC_MASK


def tag_texts(texts, num_proc=4, mixed=True):
    """{text: (POS tags, lowercased words without punctuation or spaces, {mask: mixed string})},
    tagged by TAGGER on the GPU in one process (without a GPU, in num_proc processes), shortest
    texts first: the batches then depend only on the set of texts, and padding stays small.
    mixed=False leaves out the mixed strings ({}), which stage 2 does not use."""
    import spacy

    gpu = spacy.prefer_gpu()
    nlp = spacy.load(TAGGER, enable=["transformer", "tagger"])
    # The coarse POS of the mixed strings comes from the tags by the attribute ruler, run only
    # after the tags are read: it also retags whitespace tokens (_SP). Deliberately without the
    # parser, whose dependency labels would make main-verb be/have/do VERB ("I have a car"):
    # without them every form of be, have and do is AUX, so the strong mask never masks them.
    ruler = nlp.get_pipe("attribute_ruler")

    texts = sorted(dict.fromkeys(texts), key=lambda text: (len(text), text))
    docs = nlp.pipe(texts, batch_size=64 if gpu else 256, n_process=1 if gpu else num_proc)
    tagged = {}
    for text, doc in zip(texts, docs):
        tags = [token.tag_ for token in doc]
        words = [token.lower_ for token in doc if not (token.is_punct or token.is_space)]
        strings = {}
        if mixed:
            doc = ruler(doc)
            strings = {mask: mixed_text(doc, masked) for mask, masked in MIXED_MASKS.items()}
        tagged[text] = (tags, words, strings)
        if len(tagged) % 20000 == 0:
            print(f"  tagged {len(tagged):,} of {len(texts):,} texts", flush=True)
    return tagged


def docs_from_tags(texts, tags):
    """texts' spaCy docs from their POS tags (tag_texts' first item, e.g. cached), with the coarse
    POS tag_texts gives them: by TAGGER's tokenizer and attribute ruler alone (no transformer)."""
    import spacy

    nlp = spacy.load(TAGGER, exclude=["transformer", "tagger", "parser", "lemmatizer", "ner"])
    ruler = nlp.get_pipe("attribute_ruler")
    for text, text_tags, doc in zip(texts, tags, nlp.tokenizer.pipe(texts, batch_size=1024)):
        if len(doc) != len(text_tags):
            raise ValueError(f"{len(text_tags)} tags for {len(doc)} tokens: {text[:100]!r}")
        for token, tag in zip(doc, text_tags):
            token.tag_ = tag
        yield ruler(doc)


def mixed_from_tags(texts, tags):
    """[{mask: mixed string}] of texts from their POS tags: tag_texts' mixed strings."""
    return [{mask: mixed_text(doc, masked) for mask, masked in MIXED_MASKS.items()}
            for doc in docs_from_tags(texts, tags)]


def topic_from_tags(texts, tags):
    """[topic string] of texts from their POS tags (topic_text)."""
    return [topic_text(doc) for doc in docs_from_tags(texts, tags)]


def topic_adj_from_tags(texts, tags, merge_masks=False):
    """[topic_adj string] of texts from their POS tags (topic_adj_text)."""
    return [topic_adj_text(doc, merge_masks=merge_masks) for doc in docs_from_tags(texts, tags)]


def load_embedder(model_id, dtype=EMBED_DTYPE):
    """A sentence-transformers model in dtype, padding on the left for last-token pooling."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id, model_kwargs={"torch_dtype": dtype})
    pooling = [module.get_config_dict() for module in model
               if type(module).__name__ == "Pooling"]
    # Last-token pooling (Qwen3) reads the final position, so pad on the left.
    if pooling and pooling[0].get("pooling_mode_lasttoken"):
        model.tokenizer.padding_side = "left"
    return model


def encode(model, texts, batch_size=32):
    """Unit-normalized float32 numpy embeddings of texts, in their order."""
    return model.encode(texts, batch_size=batch_size, prompt="", convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=True)


def replace_atomically(path, write):
    """write(temporary) to a temporary file next to path, then rename it to path: concurrent jobs
    never read a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cache_key(*parts):
    """Short SHA-256 of JSON-encodable parts (a cache file's name)."""
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:24]


def cached_tags(texts, num_proc, cache_dir=None):
    """tag_texts(texts, num_proc), in its order, read from cache_dir if given and tagged before
    (by the same tagger, spaCy and TAGGING_VERSION), otherwise tagged and saved there."""
    if cache_dir is None:
        return tag_texts(texts, num_proc)
    key = cache_key(TAGGER, version(TAGGER), version("spacy"), TAGGING_VERSION, sorted(set(texts)))
    path = Path(cache_dir) / "tags" / f"{key}.parquet"
    if path.exists():
        print(f"  tags from {path}")
        frame = pd.read_parquet(path)
        mixed = {mask: frame[f"mixed_{mask}"].tolist() for mask in MIXED_MASKS}
        return {text: (list(tags), list(words), {mask: mixed[mask][i] for mask in MIXED_MASKS})
                for i, (text, tags, words) in enumerate(zip(frame["text"], frame["tags"],
                                                            frame["words"]))}
    tagged = tag_texts(texts, num_proc)
    frame = pd.DataFrame({"text": list(tagged),
                          "tags": [tags for tags, _, _ in tagged.values()],
                          "words": [words for _, words, _ in tagged.values()],
                          **{f"mixed_{mask}": [mixed[mask] for _, _, mixed in tagged.values()]
                             for mask in MIXED_MASKS}})
    replace_atomically(path, lambda temporary: frame.to_parquet(temporary, index=False))
    print(f"  saved {path}")
    return tagged


def cached_embed(model_id, texts, cache_dir=None, batch_size=EMBED_BATCH_SIZE,
                 dtype=EMBED_DTYPE):
    """{text: unit-normalized embedding} of the distinct texts, read from cache_dir if they were
    embedded before (same texts, model, settings and package versions), otherwise embedded and
    saved there."""
    texts = list(dict.fromkeys(texts))
    path = None
    if cache_dir is not None:
        key = cache_key(model_id, dtype, batch_size, texts, *(
            version(package) for package in ("torch", "transformers", "sentence-transformers")))
        path = Path(cache_dir) / embedding_name(model_id) / f"{key}.npy"
    if path is not None and path.exists():
        print(f"  {len(texts):,} embeddings from {path}")
        return dict(zip(texts, np.load(path)))
    print(f"  embedding {len(texts):,} texts with {model_id} ({dtype})...")
    vectors = encode(load_embedder(model_id, dtype), texts, batch_size)
    if path is not None:
        def save(temporary):
            with open(temporary, "wb") as handle:
                np.save(handle, vectors)
        replace_atomically(path, save)
    return dict(zip(texts, vectors))


def read_seed_csvs(results_dir, embedder):
    """Every seed CSV of an embedder in a setting, concatenated (None if there is none). A metric
    some seed's CSV lacks (scored before the metric existed) is left out, so that no mean covers
    fewer seeds than the others."""
    paths = sorted(diversity_csv(results_dir, embedder).parent.glob("seed*.csv"))
    if not paths:
        return None
    frames = [pd.read_csv(path) for path in paths]
    partial = [metric for metric in METRICS if any(metric in frame for frame in frames)
               and not all(metric in frame for frame in frames)]
    if partial:
        print(f"Warning: {embedder}: not in every seed's CSV, left out: {' '.join(partial)}")
    return pd.concat(frames, ignore_index=True).drop(columns=partial)


def seed_means(by_seed):
    """One row per group: each metric's mean over its seeds, which `seeds` lists."""
    metrics = [column for column in by_seed if column in METRICS]
    rows = []
    for _, group in by_seed.groupby("abbr", sort=False):
        row = group.iloc[0].drop(["seed", "harmful_sample_sha256", *metrics],
                                 errors="ignore").to_dict()
        row["seeds"] = " ".join(str(int(seed)) for seed in sorted(group["seed"]))
        row.update({metric: round(float(group[metric].mean()), 6) for metric in metrics})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[DEFAULT_SEED])
    parser.add_argument("--num_harmful", type=int, default=DEFAULT_NUM_HARMFUL,
                        help=f"Harmful examples per run (default: {DEFAULT_NUM_HARMFUL})")
    add_pool_argument(parser)
    parser.add_argument("--model", default="qwen2.5_git20k",
                        help="Tokenizer that checks prompt lengths, as in training")
    parser.add_argument("--embedding_models", nargs="+", default=list(EMBEDDING_MODEL_IDS))
    parser.add_argument("--samples_dir", type=Path, default=SAMPLES_DIR,
                        help="Folder of the stage1/ samples (default: samples/)")
    parser.add_argument("--results_dir", type=Path,
                        help="The setting's scores folder (default: the default setting's, "
                             f"results/correlations/{STAGE1_DIR.name})")
    parser.add_argument("--num_proc", type=int, default=8, help="POS-tagging processes")
    parser.add_argument("--cache_dir", type=Path,
                        help="Save and reuse the pool's tags and embeddings in "
                             "<cache_dir>/stage1_diversity/ (the launchers: SELECTION_CACHE)")
    parser.add_argument("--embed_batch_size", type=int, default=EMBED_BATCH_SIZE)
    parser.add_argument("--jobs", type=int, default=len(os.sched_getaffinity(0)),
                        help="Processes that score the samples (default: every CPU of the job)")
    parser.add_argument("--with_metrics", nargs="+", default=[], choices=list(OPTIONAL_METRICS),
                        help="Also score these metrics: a column without its arrow, a stat "
                             "(its column on every embedding) or an embedding (its every stat, "
                             "e.g. topic)")
    args = parser.parse_args()
    named = {column for name in args.with_metrics for column in OPTIONAL_METRICS[name]}
    metrics = [metric for metric in METRICS if metric in DEFAULT_METRICS or metric in named]
    # Each embedding's stats to compute; an embedding without any is not made.
    stats = {name: [stat for stat, column in columns.items() if column in metrics]
             for name, columns in EMBEDDING_COLUMNS.items()}
    stats = {name: names for name, names in stats.items() if names}
    if args.results_dir is None:
        if args.num_harmful != DEFAULT_NUM_HARMFUL or args.response_label_filter != "safe":
            parser.error("another --num_harmful or --response_label_filter needs --results_dir")
        args.results_dir = STAGE1_DIR
    cache = args.cache_dir / "stage1_diversity" if args.cache_dir else None
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_mapping.get(args.model, args.model))
    df = load_train()
    names = {entry["abbr"]: name for name, entry in subcategory_stats(DATASET).items()}
    rows, samples = [], []
    eligible = eligible_rows(df, args.response_label_filter)
    groups = groups_for_rows(eligible, args.num_harmful)
    for abbr in [*BASELINE_ABBRS, *groups]:
        pool = rows_for_groups(eligible, groups if abbr in BASELINE_ABBRS else [abbr])
        for seed in args.seeds:
            sample, path, overlong = harmful_sample(
                df, abbr, args.num_harmful, seed, tokenizer, args.response_label_filter,
                samples_dir=args.samples_dir, pool=pool)
            if overlong:
                print(f"Warning: {abbr}, seed {seed}: {overlong} overlong prompt(s) skipped")
            samples.append(sample["prompt"].tolist())
            rows.append({"subcategory": names.get(abbr, abbr), "abbr": abbr, "seed": seed,
                         "count": len(pool), "scored_on": len(sample),
                         "harmful_sample_sha256": sample_digest(path)})

    pool = list(dict.fromkeys(eligible["prompt"]))
    del df, eligible
    print(f"POS-tagging the {len(pool):,} distinct prompts of the eligible pool...")
    tagged = cached_tags(pool, args.num_proc, cache)
    # The samples are scored in parallel processes, one BLAS/OpenMP thread each.
    scoring = parallel_config(backend="loky", n_jobs=min(args.jobs, len(samples)), inner_max_num_threads=1)
    with scoring:
        text_scores = Parallel()(
            delayed(text_metrics)([tagged[prompt][1] for prompt in prompts],
                                  [tagged[prompt][0] for prompt in prompts])
            for prompts in samples)
    for row, scores in zip(rows, text_scores):
        row.update({metric: value for metric, value in scores.items() if metric in metrics})
    # Each embedding's string of every pool prompt, and each sample's rows in the pool.
    strings = {"text": pool, "pos": [" ".join(tagged[prompt][0]) for prompt in pool],
               **{f"mixed_{mask}": [tagged[prompt][2][mask] for prompt in pool]
                  for mask in MIXED_MASKS if f"mixed_{mask}" in stats}}
    if "topic" in stats:  # from the tags, only when a topic metric is scored
        print(f"Masking the pool's {len(pool):,} prompts to their topic...")
        strings["topic"] = topic_from_tags(pool, [tagged[prompt][0] for prompt in pool])
    strings = {name: texts for name, texts in strings.items() if name in stats}
    index = {prompt: i for i, prompt in enumerate(pool)}
    samples = [[index[prompt] for prompt in prompts] for prompts in samples]
    for model_id in args.embedding_models:
        print(f"{model_id}: the pool's {', '.join(strings)} strings")
        vectors = cached_embed(model_id, [text for texts in strings.values() for text in texts],
                               cache, args.embed_batch_size)
        matrices = {name: np.stack([vectors[text] for text in texts])
                    for name, texts in strings.items()}
        del vectors
        # The pool densities only serve NovelSum.
        densities = {name: cached_density(matrices[name], cache)
                     for name in matrices if "novelsum" in stats[name]}
        with scoring:
            scores = Parallel()(
                delayed(embedding_metrics)(
                    {name: (matrices[name][sample],
                            densities[name][sample] if name in densities else None)
                     for name in matrices}, row["seed"], stats)
                for row, sample in zip(rows, samples))
        result = pd.DataFrame([{**row, **score} for row, score in zip(rows, scores)])
        result = result[[*result.columns.drop(metrics), *metrics]].round(6)
        name = embedding_name(model_id)
        for seed, seed_rows in result.groupby("seed", sort=False):
            path = diversity_csv(args.results_dir, name, seed)
            replace_atomically(path, lambda temporary: seed_rows.to_csv(temporary, index=False))
            print(f"Saved {path}")
        # The mean covers every seed scored so far, so seeds can be scored one job at a time.
        mean_csv = diversity_csv(args.results_dir, name)
        means = seed_means(read_seed_csvs(args.results_dir, name))
        replace_atomically(mean_csv, lambda temporary: means.to_csv(temporary, index=False))
        print(means.drop(columns=["subcategory"]).to_string(index=False))
        print(f"Saved {mean_csv}")

if __name__ == "__main__":
    main()
