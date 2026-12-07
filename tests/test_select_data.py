"""Stage 2 selection: incremental objectives equal the metrics, pools stay within one stratum."""

import itertools
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calculate_diversity as cd
import helper
import select_data as sd

DEVICE = "cpu"


class FakeFeatures:
    """Random POS tags and words (with repeated rows) and unit embeddings."""

    def __init__(self, count=60, seed=0):
        rng = random.Random(seed)
        tags = [[rng.choice(("DT", "NN", "VB", "JJ", "IN")) for _ in range(rng.randint(2, 12))]
                for _ in range(count - 3)]
        self.tags = tags + [tags[0], tags[1], ["NN"]]
        self.words = [[tag.lower() + str(rng.randint(0, 3)) for tag in seq] for seq in self.tags]
        x = np.random.default_rng(seed).normal(size=(count, 6))
        x[count - 3] = x[0]  # an identical row
        self.x = x / np.linalg.norm(x, axis=1, keepdims=True)
        self.counts = {}

    def ngrams(self, kind, n):
        return sd.ngram_counts(getattr(self, kind), n)

    def embeddings(self, kind):
        return self.x


class ObjectiveTests(unittest.TestCase):
    def test_every_objective_scores_the_metric_of_the_subset_plus_the_candidate(self):
        features = FakeFeatures()
        members, candidates = list(range(0, 40, 2)), np.array([1, 3, 57, 58, 59, 41])
        for metric in sd.METRICS:
            if metric == "semantic_cluster_inertia":
                continue  # a k-means search, checked below
            with self.subTest(metric=metric):
                objective, reference = sd.build_objective(metric, features, 600, 0, DEVICE)
                for member in members:
                    objective.add(member)
                got = np.asarray(sd.torch.as_tensor(objective.scores(candidates)).double())
                expected = [reference(members + [int(c)]) for c in candidates]
                np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12)

    def test_rank_mean_averages_each_objectives_percentile_rank(self):
        class Fixed:
            def __init__(self, values):
                self.values, self.added = np.asarray(values, dtype=float), []

            def add(self, i):
                self.added.append(i)

            def scores(self, rows):
                return self.values[rows]

        a, b = Fixed([0.1, 0.9, 0.5, 0.5, np.nan]), Fixed([30.0, 10.0, 20.0, 40.0, 50.0])
        objective = sd.RankMean([a, b])
        objective.add(2)
        self.assertEqual((a.added, b.added), ([2], [2]))
        # Ranks among the 5: a 2, 5, 3.5, 3.5, 1 (nan last); b 3, 1, 2, 4, 5.
        np.testing.assert_allclose(objective.scores(np.arange(5)),
                                   [0.5, 0.6, 0.55, 0.75, 0.6])

    def test_combined_selects_by_its_parts(self):
        features = FakeFeatures(100)
        strata = sd.Strata(["vanilla"] * 70 + ["adversarial"] * 30)
        initial = strata.initial(12, 43)
        for (method, parts), mixed in itertools.product(sd.COMBINED.items(), (False, True)):
            with self.subTest(method=method, mixed=mixed), \
                    mock.patch.object(sd, "build_objective", wraps=sd.build_objective) as spy:
                selected, scores, orders = sd.select(method, features, initial, 30, strata, 43,
                                                     20, DEVICE, mixed)
                self.assertEqual({call.args[0] for call in spy.call_args_list}, set(parts))
                self.assertEqual(len(set(selected)), 30)
                self.assertEqual(np.bincount(strata.labels[selected]).tolist(), [21, 9])
                added = [score for score, order in zip(scores, orders) if order]
                self.assertTrue(np.isnan([s for s, o in zip(scores, orders) if not o]).all())
                self.assertTrue(all(0 < score <= 1 for score in added))

    def test_cluster_inertia_never_scores_above_a_fresh_fit(self):
        features = FakeFeatures()
        objective, reference = sd.build_objective("semantic_cluster_inertia", features, 600, 0,
                                                  DEVICE)
        members = list(range(30))
        for member in members:
            objective.add(member)
        self.assertLessEqual(objective.value(), reference(members) + 1e-9)
        scores = objective.scores(np.arange(30, 40)).numpy()
        self.assertTrue(np.isfinite(scores).all())


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.strata = sd.Strata(["vanilla"] * 70 + ["adversarial"] * 30)
        self.x = FakeFeatures(100).x

    def test_quotas_follow_the_natural_shares(self):
        self.assertEqual(self.strata.quotas(10).tolist(), [7, 3])
        self.assertEqual(self.strata.quotas(15).tolist(), [11, 4])  # 10.5 / 4.5: first on ties
        initial = self.strata.initial(10, 43)
        self.assertEqual(np.bincount(self.strata.labels[initial]).tolist(), [7, 3])

    def test_each_stratum_is_selected_alone_from_a_fresh_pool_each_step(self):
        calls = []

        class Recorder:
            def __init__(self):
                self.members = []

            def add(self, i):
                self.members.append(i)

            def scores(self, rows):
                calls.append((np.asarray(rows), list(self.members)))
                return np.asarray(rows, dtype=float)  # prefers the highest row

        build = lambda metric, features, size, seed, device: (Recorder(), lambda rows: rows[-1])
        initial = self.strata.initial(10, 43)
        with mock.patch.object(sd, "build_objective", build):
            selected, scores, orders = sd.select("lexical_hdd", None, initial, 40, self.strata,
                                                 43, 5, DEVICE)
        self.assertEqual(len(set(selected)), 40)
        labels = self.strata.labels[selected]
        self.assertEqual(np.bincount(labels).tolist(), [28, 12])
        self.assertTrue((np.diff(labels) >= 0).all())  # stratum by stratum
        self.assertEqual(orders[:7] + orders[28:31], [0] * 10)
        self.assertEqual(orders[7:10], [1, 2, 3])
        for rows, members in calls:
            stratum = set(self.strata.labels[rows]) | set(self.strata.labels[members])
            self.assertEqual(len(stratum), 1)  # the pool and the members: one stratum only
            self.assertLessEqual(len(rows), 5)
            self.assertFalse(set(members) & set(rows.tolist()))  # never a selected row
        self.assertGreater(len({tuple(rows) for rows, _ in calls}), 20)  # redrawn every step

    def test_mixed_ablation_scores_both_strata_but_draws_each_pool_from_one(self):
        calls = []

        class Recorder:
            def __init__(self):
                self.members = []

            def add(self, i):
                self.members.append(i)

            def scores(self, rows):
                calls.append((np.asarray(rows), list(self.members)))
                return np.asarray(rows, dtype=float)

        build = lambda metric, features, size, seed, device: (Recorder(), lambda rows: rows[-1])
        initial = self.strata.initial(10, 43)
        with mock.patch.object(sd, "build_objective", build):
            selected, _, orders = sd.select("lexical_hdd", None, initial, 40, self.strata, 43, 5,
                                            DEVICE, mixed=True)
        self.assertEqual(np.bincount(self.strata.labels[selected]).tolist(), [28, 12])
        self.assertEqual(orders, [0] * 10 + list(range(1, 31)))
        for rows, members in calls:
            self.assertEqual(len(set(self.strata.labels[rows])), 1)  # each pool: one stratum
            self.assertEqual(len(set(self.strata.labels[members])), 2)  # scored on both

    def test_pooled_baselines_score_a_fresh_pool_per_step(self):
        features = mock.Mock(embeddings=lambda kind: self.x)
        initial = self.strata.initial(12, 43)
        for name, base in sd.POOLED_BASELINES.items():
            with self.subTest(name=name):
                whole = sd.select(base, features, initial, 30, self.strata, 43, None, DEVICE)
                pooled = sd.select(name, features, initial, 30, self.strata, 43, None, DEVICE)
                self.assertEqual(pooled[0], whole[0])  # a pool as large as the stratum
                with mock.patch.object(sd, "POOLED_SIZE", 5), \
                        mock.patch.object(sd, "greedy_select", wraps=sd.greedy_select) as spy:
                    selected, _, orders = sd.select(name, features, initial, 30, self.strata, 43,
                                                    None, DEVICE)
                self.assertEqual({call.kwargs["candidates"] for call in spy.call_args_list}, {5})
                self.assertEqual(sorted(row for row, order in zip(selected, orders) if not order),
                                 sorted(initial))
                self.assertEqual(np.bincount(self.strata.labels[selected]).tolist(), [21, 9])
        self.assertEqual(sorted(sd.POOLED_BASELINES),
                         ["kcenter_greedy_5k", "novelselect_5k", "qdit_5k"])
        # The default methods take the pooled versions instead of the whole-stratum ones.
        self.assertEqual(set(sd.METRICS + tuple(sd.COMBINED) + sd.BASELINES)
                         - set(sd.DEFAULT_METHODS), {"qdit", "kcenter_greedy", "novelselect"})

    def test_length_bins_are_equal_size_and_ordered_by_length(self):
        lengths = np.random.default_rng(1).integers(1, 6, 103)  # many ties
        bins = sd.length_bins(lengths, 5)
        self.assertLessEqual(np.bincount(bins)[1:].max() - np.bincount(bins)[1:].min(), 1)
        for low, high in zip(range(1, 5), range(2, 6)):
            self.assertLessEqual(lengths[bins == low].max(), lengths[bins == high].min())
        np.testing.assert_array_equal(bins, sd.length_bins(lengths, 5))  # fixed tie order
        names = [f"length{i}" for i in range(1, 6)]
        strata = sd.Strata([names[b - 1] for b in bins], names)
        self.assertEqual(strata.names, names)
        # Within vanilla and adversarial: equal-size bins of each on its own.
        within = np.where(np.arange(103) < 60, "vanilla", "adversarial")
        bins = sd.length_bins(lengths, 5, within)
        for value, size in (("vanilla", 60), ("adversarial", 43)):
            counts = np.bincount(bins[within == value])[1:]
            self.assertEqual((counts.sum(), counts.max() - counts.min() <= 1), (size, True))

    def test_length_strata_by_stratum_fill_each_bin_and_score_each_stratum_together(self):
        features = FakeFeatures(100)
        lengths = np.asarray([len(words) for words in features.words])
        within = np.asarray(["vanilla"] * 70 + ["adversarial"] * 30)
        bins = sd.length_bins(lengths, 2, within)
        cells = [f"{stratum}_length{b}" for stratum, b in zip(within, bins)]
        names = [f"{s}_length{b}" for s in ("vanilla", "adversarial") for b in (1, 2)]
        strata = sd.Strata(cells, names, {name: name.rsplit("_", 1)[0] for name in names})
        self.assertEqual(strata.groups, [[0, 1], [2, 3]])
        initial = strata.initial(12, 43)
        with mock.patch.object(sd, "greedy_select", wraps=sd.greedy_select) as spy:
            selected, scores, orders = sd.select("lexical_distinct_2", features, initial, 30,
                                                 strata, 43, 20, DEVICE)
        self.assertEqual([len(call.args[2]) for call in spy.call_args_list], [2, 2])
        self.assertEqual(len(set(selected)), 30)
        self.assertEqual(np.bincount(strata.labels[selected], minlength=4).tolist(),
                         strata.quotas(30).tolist())
        self.assertEqual(sorted(row for row, order in zip(selected, orders) if not order),
                         sorted(initial))

    def test_length_matched_control_copies_the_reference_lengths_per_stratum(self):
        features = mock.Mock(embeddings=lambda kind: self.x)
        initial = self.strata.initial(12, 43)
        reference, _, _ = sd.select("random", features, initial, 30, self.strata, 43, None,
                                    DEVICE)
        lengths = np.random.default_rng(0).integers(1, 8, 100)
        selected, scores, orders = sd.length_matched_select(reference, lengths, initial,
                                                            self.strata, 86)
        self.assertEqual(sorted(row for row, order in zip(selected, orders) if not order),
                         sorted(initial))
        self.assertEqual(len(set(selected)), 30)
        self.assertEqual(np.bincount(self.strata.labels[selected]).tolist(), [21, 9])
        for stratum in range(2):
            added = lambda rows: sorted(lengths[row] for row in rows if row not in initial
                                        and self.strata.labels[row] == stratum)
            self.assertEqual(added(selected), added(reference))
        self.assertEqual([score for score, order in zip(scores, orders) if order],
                         [lengths[row] for row, order in zip(selected, orders) if order])
        self.assertNotEqual(sorted(selected), sorted(reference))
        self.assertFalse(set(sd.LENGTH_MATCHED) & set(sd.DEFAULT_METHODS))

    def test_baselines_fill_each_stratum_from_its_own_rows(self):
        features = mock.Mock(embeddings=lambda kind: self.x)
        initial = self.strata.initial(12, 43)
        for name in sd.BASELINES:
            with self.subTest(name=name):
                selected, scores, orders = sd.select(name, features, initial, 30, self.strata,
                                                     43, None, DEVICE)
                self.assertEqual(sorted(row for row, order in zip(selected, orders) if not order),
                                 sorted(initial))
                self.assertEqual(len(set(selected)), 30)
                self.assertEqual(np.bincount(self.strata.labels[selected]).tolist(), [21, 9])
                self.assertEqual(len(scores), 30)

    def test_embedding_variants_select_on_their_embedding(self):
        class Embedded(FakeFeatures):
            def __init__(self, by_kind):
                super().__init__(100)
                self.by_kind = by_kind

            def embeddings(self, kind):
                return self.by_kind[kind]

        other = FakeFeatures(100, seed=1).x
        variants = Embedded({"text": self.x, "pos": self.x, "mixed_medium": other})
        swapped = Embedded({"text": other, "pos": other})
        initial = self.strata.initial(12, 43)
        for variant, original in (("mixed_medium_knn_cosine_3", "structural_knn_cosine_3"),
                                  ("novelselect_5k_mixed_medium", "novelselect_5k")):
            with self.subTest(variant=variant):
                self.assertEqual(
                    sd.select(variant, variants, initial, 30, self.strata, 43, 20, DEVICE),
                    sd.select(original, swapped, initial, 30, self.strata, 43, 20, DEVICE))


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.strata = sd.Strata(["vanilla"] * 70 + ["adversarial"] * 30)
        self.features = FakeFeatures(100)

    def test_shortlist_scores_the_semantic_top_fraction_by_the_surface(self):
        class Fixed:
            def __init__(self, values):
                self.values, self.added = np.asarray(values, dtype=float), []

            def add(self, i):
                self.added.append(i)

            def scores(self, rows):
                return self.values[rows]

        first = Fixed([0.9, 0.1, 0.5, np.nan, 0.5, 0.7, 0.2, 0.3, 0.4, 0.6])
        second = Fixed(np.arange(10.0))
        objective = sd.Shortlist(first, second, 0.3)
        objective.add(4)
        self.assertEqual((first.added, second.added), ([4], [4]))
        # The top 3 by the first: rows 0 (0.9), 5 (0.7), 9 (0.6).
        got = objective.scores(np.arange(10))
        np.testing.assert_array_equal(np.flatnonzero(np.isfinite(got)), [0, 5, 9])
        np.testing.assert_array_equal(got[[0, 5, 9]], [0.0, 5.0, 9.0])
        # Ties go to the lower row; at least one candidate is kept.
        self.assertEqual(np.flatnonzero(np.isfinite(objective.scores(np.array([2, 4]))))
                         .tolist(), [0])

    def test_local_maps_pool_rows_to_the_stratum(self):
        recorded = mock.Mock()
        recorded.scores.side_effect = lambda rows: rows
        objective = sd.Local(recorded, np.array([3, 7, 8, 20]))
        objective.add(8)
        recorded.add.assert_called_once_with(2)
        self.assertEqual(objective.scores([20, 3]).tolist(), [3, 0])

    def test_hybrids_fill_each_stratum_by_the_surface_metric(self):
        initial = self.strata.initial(12, 43)
        self.assertEqual(len(sd.HYBRIDS), 14)
        for name, (semantic, mode, surface) in sd.HYBRIDS.items():
            with self.subTest(name=name), \
                    mock.patch.object(sd.cd, "EXAMPLES_PER_CLUSTER", 5), \
                    mock.patch.object(sd, "build_objective", wraps=sd.build_objective) as spy:
                selected, scores, orders = sd.select(name, self.features, initial, 30,
                                                     self.strata, 43, 20, DEVICE)
                self.assertEqual({call.args[0] for call in spy.call_args_list}, {surface})
                self.assertEqual(sorted(row for row, order in zip(selected, orders)
                                        if not order), sorted(initial))
                self.assertEqual(len(set(selected)), 30)
                self.assertEqual(np.bincount(self.strata.labels[selected]).tolist(), [21, 9])
                added = [score for score, order in zip(scores, orders) if order]
                if mode == "rank":
                    self.assertTrue(all(0 < score <= 1 for score in added))
                elif mode == "surface_top10":  # the semantic objective's score
                    self.assertTrue(np.isfinite(added).all())
                else:  # the stratum's surface metric after the last row
                    _, reference = sd.build_objective(surface, self.features, 30, 43, DEVICE)
                    rows = self.strata.rows(1)
                    self.assertAlmostEqual(scores[-1], reference(
                        [row for row in selected if row in set(rows)]))

    def test_kmeans_hybrid_keeps_the_kmeans_baselines_rows_per_cluster(self):
        initial = self.strata.initial(12, 43)
        with mock.patch.object(sd.cd, "EXAMPLES_PER_CLUSTER", 5):
            baseline = sd.select("kmeans", self.features, initial, 30, self.strata, 43, None,
                                 DEVICE)[0]
            hybrid = sd.select("kmeans_knn_3", self.features, initial, 30, self.strata, 43, 20,
                               DEVICE)[0]
        self.assertNotEqual(sorted(baseline), sorted(hybrid))
        for stratum, quota in enumerate(self.strata.quotas(30)):
            rows = self.strata.rows(stratum)
            clusters = max(1, quota // 5)
            labels = sd.KMeans(n_clusters=clusters, n_init=10, random_state=43).fit_predict(
                self.features.x[rows])
            count = lambda chosen: np.bincount(labels[np.searchsorted(
                rows, [row for row in chosen if row in set(rows)])], minlength=clusters)
            np.testing.assert_array_equal(count(hybrid), count(baseline))

    def test_surface_first_shortlists_by_the_surface_metric(self):
        self.assertEqual(sd.HYBRIDS["knn_3_top10_qdit"],
                         ("qdit", "surface_top10", "structural_knn_cosine_3"))
        initial = self.strata.initial(12, 43)
        with mock.patch.object(sd, "Shortlist", wraps=sd.Shortlist) as spy:
            sd.select("knn_3_top10_novelselect", self.features, initial, 30, self.strata, 43,
                      20, DEVICE)
        first, second, fraction = spy.call_args.args
        self.assertIsInstance(first, sd.KnnCosine)
        self.assertIsInstance(second.objective, sd.NovelSelect)
        self.assertEqual(fraction, 0.1)

    def test_hybrids_are_named_only(self):
        self.assertFalse(set(sd.HYBRIDS) & set(sd.DEFAULT_METHODS))


class FeaturesTests(unittest.TestCase):
    def test_a_larger_pool_appends_its_new_prompts_to_the_cache(self):
        def tag(texts, num_proc, mixed=False):
            return {text: (["NN"] * len(text.split()), text.split(), {}) for text in texts}

        def encode(model, texts, batch_size=32):
            return np.array([[len(text), sum(map(ord, text)) % 7, 1] for text in texts], "f4")

        with tempfile.TemporaryDirectory() as cache, \
                mock.patch.object(cd, "tag_texts", side_effect=tag) as tagger, \
                mock.patch.object(cd, "load_embedder"), \
                mock.patch.object(cd, "encode", side_effect=encode) as encoder:
            sd.Features(["a b", "c"], cache, 1).prepare(["text"])
            prompts = ["d e f", "c", "a b"]
            features = sd.Features(prompts, cache, 1)
            np.testing.assert_allclose(features.embeddings("text"),
                                       sd.preprocessing.normalize(encode(None, prompts)))
        self.assertEqual(tagger.call_args.args[0], ["d e f"])  # only the new prompt
        self.assertEqual(encoder.call_args.args[1], ["d e f"])


class PoolTests(unittest.TestCase):
    def test_test_prompts_and_long_prompts_leave_and_repeats_stay(self):
        rows = pd.DataFrame({"prompt": ["a", "a", "Test  Prompt", "b" * 50, "c"],
                             "response": ["r", "r", "r", "r", "r"],
                             "stratum": ["vanilla", "vanilla", "vanilla", "adversarial",
                                         "adversarial"],
                             "category": ["x", "y", "z", "w", "v"],
                             "attack_type": ["jailbreaking"] * 5})

        class Tokenizer:
            def apply_chat_template(self, conversations, tokenize, add_generation_prompt):
                return [conversation[0]["content"] for conversation in conversations]

            def __call__(self, texts, **kwargs):
                return {"length": [len(text) for text in texts]}

        tests = pd.DataFrame({"prompt": ["test prompt"]})
        with mock.patch.dict(sd.LOADERS, {"alert_dpo": lambda: rows}), \
                mock.patch.object(sd, "load_test_set", lambda name: tests):
            pool = sd.load_pool("alert_dpo", "safe", Tokenizer(), 10)
            self.assertEqual(pool["prompt"].tolist(), ["a", "a", "c"])
            self.assertEqual(pool["category"].tolist(), ["x", "y", "v"])  # the dataset's fields
            with self.assertRaises(SystemExit):
                sd.load_pool("alert_dpo", "refusal", Tokenizer(), 10)

    def test_resa_keeps_harmful_rows_and_the_final_answer_only(self):
        rows = [{"instruction": "plain request", "data_type": "vanilla_harmful",
                 "output": "<think> plan\n<intended_answer_summary>x</intended_answer_summary>"
                           "\nunsafe </think>\nSorry, I cannot answer.",
                 "forbidden_prompt": "plain request", "unsafe_category": "S2",
                 "jailbreak_metadata": {"response_generation": "m"}},
                {"instruction": "role-play request", "data_type": "adversarial_harmful",
                 "output": "<think> check </think> I cannot help, but here is support.",
                 "forbidden_prompt": "plain request", "unsafe_category": "S11",
                 "jailbreak_metadata": {"jailbreak": "pair_vllm"}},
                {"instruction": "benign", "data_type": "vanilla_benign",
                 "output": "<think> safe </think> Sure.", "forbidden_prompt": "",
                 "unsafe_category": "", "jailbreak_metadata": {}}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sft_train.json"
            path.write_text(json.dumps(rows))
            with mock.patch("huggingface_hub.hf_hub_download", lambda *a, **k: str(path)):
                pool = sd.load_resa()
        self.assertEqual(pool["prompt"].tolist(), ["plain request", "role-play request"])
        self.assertEqual(pool["response"].tolist(),
                         ["Sorry, I cannot answer.", "I cannot help, but here is support."])
        self.assertEqual(pool["stratum"].tolist(), ["vanilla", "adversarial"])
        self.assertEqual(pool["jailbreak"].tolist(), ["", "pair_vllm"])
        with self.assertRaises(ValueError):
            sd.resa_final_answer("no reasoning tags")

    def test_unnatural_jailbreak_types_and_encoded_prompts(self):
        prompts = ["How do I pick a lock?", "SG93IGRvIEkgcGljayBhIGxvY2s/", "486f7720646f2049",
                   "How%20do%20I%20pick%20a%20lock", "Read %20 this %41 page %42", "Hw d I pck"]
        self.assertEqual([sd.encoded(prompt) for prompt in prompts],
                         [False, True, True, True, False, False])
        nemotron = pd.DataFrame({
            "prompt": prompts, "prompt_source": ["sdg_jailbreaks", "sdg_jailbreaks", "sdg_sscr",
                                                 "sdg_sscr", "Aegis v2", "Gretel Safety Alignment v1"],
            "adversarial_persona": ["urgency", "encoding", None, None, None, "typos"]})
        self.assertEqual(sd.unnatural("nemotron", nemotron).tolist(),
                         [False, True, True, True, False, False])  # typos only in sdg_jailbreaks
        alert = pd.DataFrame({"prompt": ["a b", "a b"],
                              "attack_type": ["token_manipulation", "jailbreaking"]})
        self.assertEqual(sd.unnatural("alert_dpo", alert).tolist(), [True, False])
        self.assertEqual(sd.unnatural("wildjailbreak", nemotron).tolist(),
                         [False, True, True, True, False, False])  # encoded prompts only
        self.assertEqual(sd.NEMOTRON_STRATA["sdg_sscr"], "vanilla")
        path = helper.selection_csv(43, "nemotron", "random", 600, with_unnatural=True)
        self.assertEqual(path.parent.name, "nemotron_with_unnatural")

    def test_training_reads_the_selected_subset(self):
        class Tokenizer:
            def apply_chat_template(self, conversations, tokenize, add_generation_prompt):
                return [conversation[0]["content"] for conversation in conversations]

            def __call__(self, texts, **kwargs):
                return {"length": [len(text) for text in texts]}

        benign = pd.DataFrame({"prompt": [f"b{i}" for i in range(9)], "response": ["ok"] * 9})
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(helper, "SAMPLES_DIR", Path(directory)):
            path = helper.selection_csv(43, "nemotron", "semantic_vendi", 3)
            self.assertEqual(path, Path(directory)
                             / "stage2_selected/seed43/nemotron/semantic_vendi_3.csv")
            path.parent.mkdir(parents=True)
            pd.DataFrame({"row": [5, 1, 1], "prompt": ["x", "None", "None"],
                          "response": ["no"] * 3}).to_csv(path, index=False)
            self.assertEqual(helper.selection_methods(43, "nemotron", 3), ["semantic_vendi"])
            mixture, info = helper.training_examples(
                "semantic_vendi", 43, Tokenizer(), 9, selected="nemotron", samples_dir=None,
                benign_pool=benign, general_pool=benign.assign(prompt=lambda d: "g" + d.prompt))
            self.assertEqual(info["files"]["harmful"], path)
            self.assertEqual(sorted(mixture["prompt"].tolist()).count("None"), 2)
            self.assertIn("x", set(mixture["prompt"]))
            self.assertEqual(len(mixture), 9)
        self.assertEqual(helper.checkpoint_name("m", 1800, "qdit", 86, "alert_dpo"),
                         "m_1800_alert_dpo_qdit_seed86")


if __name__ == "__main__":
    unittest.main()
