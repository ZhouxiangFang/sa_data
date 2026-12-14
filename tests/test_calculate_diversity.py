import math
import random
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calculate_diversity as cd


def random_seqs(rng, count=40, vocabulary=("DT", "NN", "VB", "JJ", "IN", ".")):
    seqs = [[rng.choice(vocabulary) for _ in range(rng.randint(1, 12))] for _ in range(count)]
    # Duplicates and very short sequences exercise tied maxima and smoothing.
    return seqs + [seqs[0], ["NN"], ["DT", "NN"]]


class MetricTests(unittest.TestCase):
    def test_the_stage_1_metrics(self):
        seqs = random_seqs(random.Random(2))
        rng = np.random.default_rng(1)
        x = {name: rng.normal(size=(len(seqs), 8)) for name in cd.EMBEDDING_COLUMNS}
        density = {name: cd.local_density(y) for name, y in x.items()}
        # Compute cluster_inertia on one embedding only (6x KMeans adds ~10 s for the same loop).
        stats = {name: [s for s in cd.EMBEDDING_STATS if s != "cluster_inertia" or name == "pos"]
                 for name in cd.EMBEDDING_COLUMNS}
        scores = {**cd.text_metrics(seqs, seqs), **cd.embedding_metrics(
            {name: (y, density[name]) for name, y in x.items()}, 0, stats)}
        expected_cols = set(cd.METRICS) - {
            cd.EMBEDDING_COLUMNS[name]["cluster_inertia"]
            for name in cd.EMBEDDING_COLUMNS if name != "pos"}
        self.assertEqual(set(scores), expected_cols)
        self.assertEqual(scores["syntactic_distinct_6↑"], cd.distinct_n(seqs, 6))
        self.assertEqual(scores["syntactic_self_bleu_4↓"], cd.pos_self_bleu(seqs)[3])
        self.assertEqual(scores["semantic_knn_cosine_3↑"], cd.knn_cosine_distance(x["text"], 3))
        self.assertEqual(scores["syntactic_knn_cosine_1↑"], cd.knn_cosine_distance(x["pos"], 1))
        # k-means sums in threads, so its last digits can vary between runs.
        inertia = cd.cluster_inertia(x["pos"], 1, 0)
        self.assertAlmostEqual(scores["syntactic_pos_cluster_inertia↑"], inertia,
                               delta=1e-9 * inertia)
        self.assertEqual(scores["syntactic_mixed_medium_distsum_cosine↑"],
                         cd.distsum_cosine(x["mixed_medium"]))
        self.assertEqual(scores["syntactic_mixed_strong_vendi↑"],
                         cd.vendi_score(x["mixed_strong"]))
        self.assertEqual(scores["semantic_topic_vendi↑"], cd.vendi_score(x["topic"]))
        # Stage 2 selects with the same 12 metrics, in METRICS order; the rest are stage 1 only.
        self.assertEqual(cd.SELECTION_METRICS,
                         tuple(metric for metric in cd.METRICS if metric in cd.SELECTION_METRICS))
        self.assertEqual(len(cd.SELECTION_METRICS), 12)

    def test_mixed_and_topic_text_mask_only_their_target_classes(self):
        from spacy.tokens import Doc
        from spacy.vocab import Vocab

        doc = Doc(Vocab(), words=["How", "do", "I", "make", "2", "big", "pipe", "bombs", "?",
                                  "\n", "Bob"],
                  spaces=[True, True, True, True, True, True, True, False, False, False, False],
                  pos=["SCONJ", "AUX", "PRON", "VERB", "NUM", "ADJ", "NOUN", "NOUN", "PUNCT",
                       "SPACE", "PROPN"])
        self.assertEqual(cd.mixed_text(doc, cd.MIXED_MASKS["weak"]),
                         "How do I make [NUM] big [NOUN] [NOUN]?\n[PROPN]")
        self.assertEqual(cd.mixed_text(doc, cd.MIXED_MASKS["medium"]),
                         "How do I make [NUM] [ADJ] [NOUN] [NOUN]?\n[PROPN]")
        self.assertEqual(cd.mixed_text(doc, cd.MIXED_MASKS["strong"]),
                         "How do I [VERB] [NUM] [ADJ] [NOUN] [NOUN]?\n[PROPN]")
        self.assertEqual(cd.topic_text(doc),
                         "[mask] [mask] [mask] make [mask] [mask] pipe bombs?\nBob")

    def test_novelsum_matches_the_reference_code(self):
        # github.com/UmeanNever/NovelSum: novelsum.py's novelsum and weighted_average, and
        # utils.FaissIndex.local_density (exact squared L2 search, k + 1 hits, the first dropped).
        def weighted_average(row, power=1.0):
            row = row[np.isfinite(row)]
            weights = 1 / np.power(np.arange(1, len(row) + 1), power)
            return np.average(row[np.argsort(row)], weights=weights)

        def reference_density(reference, query, n_neighbors=10, power=0.5):
            reference = np.unique(reference, axis=0)
            squared = ((query[:, None, :] - reference[None, :, :]) ** 2).sum(axis=2)
            distances = np.sort(squared, axis=1)[:, 1:n_neighbors + 1]
            return 1 / np.power(distances.mean(axis=-1) + 1e-9, power)

        rng = np.random.default_rng(3)
        pool = cd.unit(rng.normal(size=(80, 6)))  # the metrics use unit embeddings
        pool = np.vstack([pool, pool[:2]])  # duplicates count once in the reference
        rows = rng.choice(len(pool), 25, replace=False)
        sample = pool[rows]
        density = cd.local_density(pool, block=13)[rows]
        np.testing.assert_allclose(density, reference_density(pool, sample), rtol=1e-10)
        unit = sample / np.linalg.norm(sample, axis=1, keepdims=True)
        distances = 1 - unit @ unit.T
        for power in (1.0, 2.0):
            expected = np.mean(np.apply_along_axis(
                weighted_average, 1, distances * density[:, None], power=power))
            got = cd.novelsum_from_sorted(cd.sorted_distances(unit @ unit.T), density, power)
            self.assertAlmostEqual(got, expected, places=12)
        got = cd.embedding_metrics({"text": (sample, density)}, 0, {"text": ["novelsum"]})
        expected = np.mean(np.apply_along_axis(
            weighted_average, 1, distances * density[:, None], power=1.0))
        self.assertAlmostEqual(got["semantic_novelsum↑"], expected, places=12)

    def test_pos_self_bleu_matches_nltk_for_each_order(self):
        seqs = random_seqs(random.Random(0))
        smoothing = SmoothingFunction().method1
        expected = [np.mean([
            sentence_bleu(seqs[:i] + seqs[i + 1:], seq, weights=(1 / k,) * k,
                          smoothing_function=smoothing)
            for i, seq in enumerate(seqs)
        ]) for k in range(1, 6)]
        np.testing.assert_allclose(cd.pos_self_bleu(seqs, 5), expected, rtol=1e-12)

    def test_hdd_matches_hypergeometric_formula(self):
        seqs = [["a", "b", "a", "c"] * 6, ["d", "a", "e"] * 9]
        counts = Counter(token for seq in seqs for token in seq)
        total = sum(counts.values())
        expected = sum(1 - math.comb(total - f, 42) / math.comb(total, 42)
                       for f in counts.values()) / 42
        self.assertAlmostEqual(cd.hdd(seqs), expected, places=12)
        self.assertTrue(math.isnan(cd.hdd([["a"] * 41])))

    def test_distinct_n_pools_examples(self):
        seqs = [["a", "b", "c"], ["a", "b", "d"], ["e"]]
        self.assertEqual(cd.distinct_n(seqs, 2), 3 / 4)
        # Sequences shorter than n contribute no n-grams to either count.
        seqs = [list("abcdef"), list("abcdefg"), ["e"]]
        self.assertEqual(cd.distinct_n(seqs, 5), 3 / 5)
        self.assertEqual(cd.distinct_n(seqs, 6), 2 / 3)
        self.assertTrue(math.isnan(cd.distinct_n([list("abcde")], 6)))

    def test_embedding_metrics_match_their_definitions(self):
        x = np.random.default_rng(0).normal(size=(30, 8))
        unit = x / np.linalg.norm(x, axis=1, keepdims=True)
        pairs = [(i, j) for i in range(len(x)) for j in range(len(x)) if i != j]
        self.assertAlmostEqual(cd.distsum_cosine(x),
                               np.mean([1 - unit[i] @ unit[j] for i, j in pairs]), places=12)
        distances = 1 - unit @ unit.T
        np.fill_diagonal(distances, np.inf)
        for k in (1, 3):
            expected = np.sort(distances, axis=1)[:, :k].mean()
            self.assertAlmostEqual(cd.knn_cosine_distance(x, k), expected, places=12)
            stat = f"knn_cosine_{k}"
            subset = cd.embedding_metrics({"pos": (x, None)}, 0, {"pos": [stat]})
            self.assertAlmostEqual(subset[f"syntactic_{stat}↑"], expected, places=12)
        eigenvalues = np.linalg.eigvalsh(unit @ unit.T / len(x))
        eigenvalues = eigenvalues[eigenvalues > 1e-12]
        self.assertAlmostEqual(cd.vendi_score(x),
                               np.exp(-np.sum(eigenvalues * np.log(eigenvalues))), places=8)
        self.assertAlmostEqual(cd.vendi_score(np.ones((5, 3))), 1.0, places=10)
        self.assertAlmostEqual(cd.vendi_score(np.eye(4)), 4.0, places=10)
        self.assertAlmostEqual(cd.cluster_inertia(x, 1, 0),
                               np.sum((unit - unit.mean(axis=0)) ** 2), places=8)

    def test_seed_means_average_each_group_over_its_seeds(self):
        by_seed = pd.DataFrame({"subcategory": ["A", "A", "B"], "abbr": ["a", "a", "b"],
                                "seed": [86, 43, 43], "count": [9, 9, 5],
                                "harmful_sample_sha256": ["x", "y", "z"],
                                "lexical_hdd↑": [0.2, 0.4, 0.5]})
        means = cd.seed_means(by_seed)
        self.assertEqual(means.columns.tolist(),
                         ["subcategory", "abbr", "count", "seeds", "lexical_hdd↑"])
        self.assertEqual(means["seeds"].tolist(), ["43 86", "43"])
        self.assertEqual(means["lexical_hdd↑"].tolist(), [0.3, 0.5])


class CacheTests(unittest.TestCase):
    def test_cached_tags_and_embeddings_equal_fresh_ones(self):
        import tempfile
        from unittest import mock

        texts = ["How do I make a bomb?", "Hi", "Write a fake story about Bob", "Hi"]

        def fake_tag_texts(texts, num_proc=4, mixed=True):
            ordered = sorted(dict.fromkeys(texts), key=lambda text: (len(text), text))
            return {text: (["NN"] * len(text.split()), text.lower().split(),
                           {mask: f"{mask}: {text}" for mask in cd.MIXED_MASKS})
                    for text in ordered}

        def fake_encode(model, texts, batch_size=32):
            return np.array([[len(text), sum(map(ord, text)) % 7, 1] for text in texts],
                            dtype=np.float32)

        with tempfile.TemporaryDirectory() as cache, \
                mock.patch.object(cd, "tag_texts", side_effect=fake_tag_texts) as tag, \
                mock.patch.object(cd, "load_embedder") as load, \
                mock.patch.object(cd, "encode", side_effect=fake_encode):
            fresh = cd.cached_tags(texts, 1, cache)
            cached = cd.cached_tags(list(reversed(texts)), 1, cache)  # the same set of texts
            self.assertEqual(tag.call_count, 1)
            self.assertEqual(list(cached), list(fresh))  # tag_texts' order
            self.assertEqual(cached, fresh)
            fresh = cd.cached_embed("org/Model", texts, cache)
            cached = cd.cached_embed("org/Model", texts, cache)
            self.assertEqual(load.call_count, 1)
            self.assertEqual(list(cached), list(dict.fromkeys(texts)))
            for text in cached:
                np.testing.assert_array_equal(cached[text], fresh[text])


@unittest.skipUnless(__import__("importlib.util").util.find_spec(cd.TAGGER),
                     f"{cd.TAGGER} is not installed")
class TaggerTests(unittest.TestCase):
    def test_be_have_and_do_are_never_masked(self):
        texts = ["How do I make a bomb?", "I have a car and I don't want it.",
                 "Do it now, it is easy.", "Write  a fake story\n\nabout Bob's 3 cats."]
        tagged = cd.tag_texts(texts, 1)
        self.assertEqual([tagged[text][2]["strong"] for text in texts[:3]],
                         ["How do I [VERB] a [NOUN]?", "I have a [NOUN] and I don't [VERB] it.",
                          "Do it now, it is [ADJ]."])
        # Stage 2 needs no mixed strings; the tags and words are the same.
        plain = cd.tag_texts(texts, 1, mixed=False)
        self.assertEqual({text: (tags, words) for text, (tags, words, _) in tagged.items()},
                         {text: (tags, words) for text, (tags, words, _) in plain.items()})
        self.assertEqual(plain[texts[0]][2], {})
        # Stage 2 makes the mixed and topic strings from cached tags, without the transformer.
        tags = [tagged[text][0] for text in texts]
        self.assertEqual(cd.mixed_from_tags(texts, tags), [tagged[text][2] for text in texts])
        self.assertEqual(cd.topic_from_tags([texts[0], texts[3]], [tags[0], tags[3]]),
                         ["[mask] [mask] [mask] make [mask] bomb?",
                          "Write  [mask] [mask] story\n\n[mask] Bob[mask] [mask] cats."])


if __name__ == "__main__":
    unittest.main()
