"""Stage 2 selection: incremental objectives equal the metrics, pools stay within one stratum."""

import contextlib
import io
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

    def ngrams(self, kind, n):
        return sd.ngram_counts(getattr(self, kind), n)

    def embeddings(self, kind, rows=slice(None)):
        return self.x[rows]


class Fixed:
    """An objective with a fixed score per row; records the rows added."""

    def __init__(self, values):
        self.values, self.added = np.asarray(values, dtype=float), []

    def add(self, i):
        self.added.append(i)

    def scores(self, rows):
        return self.values[rows]


class Tokenizer:
    """Formats a prompt as itself and counts characters as tokens."""

    def apply_chat_template(self, conversations, tokenize, add_generation_prompt):
        return [conversation[0]["content"] for conversation in conversations]

    def __call__(self, texts, **kwargs):
        return {"length": [len(text) for text in texts]}


class ObjectiveTests(unittest.TestCase):
    def test_every_objective_scores_the_metric_of_the_subset_plus_the_candidate(self):
        features = FakeFeatures()
        members, candidates = list(range(0, 40, 2)), np.array([1, 3, 57, 58, 59, 41])
        for metric in sd.METRICS:
            with self.subTest(metric=metric):
                objective, reference = sd.build_objective(metric, features, 600, 0, DEVICE)
                for member in members:
                    objective.add(member)
                got = np.asarray(sd.torch.as_tensor(objective.scores(candidates)).double())
                expected = [reference(members + [int(c)]) for c in candidates]
                np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12)

    def test_incremental_knn_and_vendi_match_reference_across_buffer_growth(self):
        features = FakeFeatures(300)
        members, candidates = list(range(270)), np.array([270, 275, 297, 298, 299])
        for metric in ("syntactic_knn_cosine_3", "semantic_vendi"):
            with self.subTest(metric=metric):
                objective, reference = sd.build_objective(metric, features, 300, 0, DEVICE)
                for member in members:
                    objective.add(member)
                got = np.asarray(sd.torch.as_tensor(objective.scores(candidates)).double())
                expected = [reference(members + [int(c)]) for c in candidates]
                np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-11)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.strata = sd.Strata(["vanilla"] * 70 + ["adversarial"] * 30)
        self.features = FakeFeatures(100)

    def test_initializer_validation_follows_the_scoring_groups(self):
        names = ["v1", "v2", "a1", "a2"]
        strata = sd.Strata(names * 12, names, {name: name[0] for name in names})
        starts, quotas = strata.quotas(8), strata.quotas(24)
        sd.validate_initial(strata, starts, quotas, sd.METRICS + sd.BASELINES, False)
        sd.validate_initial(strata, starts, quotas, ["syntactic_knn_cosine_3"], True)
        single = sd.Strata(names * 12, names)
        sd.validate_initial(single, starts, quotas, ["lexical_distinct_2", "kmeans"], False)
        with self.assertRaisesRegex(ValueError, "needs 4"):
            sd.validate_initial(single, starts, quotas, ["knn_3_top0.5_semantic_vendi"], False)

    def test_resume_checks_settings_and_selected_contents(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(helper, "SAMPLES_DIR", Path(tmp)):
            selection = helper.Selection("merged")
            path = selection.csv(42, "random", 50)
            path.parent.mkdir(parents=True)
            path.write_text("draw")
            config = sd.selection_config(mock.Mock(model="qwen2.5_git20k", num_harmful=50, seed=42,
                                                   init_size=5, candidates=5000, max_length=4096),
                                         selection)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertTrue(sd.reusable_subset(path, config, "random"))
            with self.assertRaises(SystemExit):
                sd.reusable_subset(path, dict(config, init_size=10), "random")
            path.with_suffix(".json").write_text(json.dumps(
                {"config": config, "method": "random", "sha256": helper.sample_digest(path)}))
            self.assertTrue(sd.reusable_subset(path, config, "random"))
            for change in [{"init_size": 20}, {"candidates": 4}, {"rules": {}}]:
                with self.assertRaises(SystemExit):
                    sd.reusable_subset(path, dict(config, **change), "random")
            self.assertEqual(helper.run_files("random", 42, 50, selection=selection)["harmful"], path)
            path.write_text("tampered")
            with self.assertRaisesRegex(ValueError, "manifest"):
                helper.run_files("random", 42, 50, selection=selection)
            with self.assertRaises(SystemExit):
                sd.reusable_subset(path, config, "random")

    def test_quotas_follow_the_natural_shares(self):
        self.assertEqual(self.strata.quotas(10).tolist(), [7, 3])
        self.assertEqual(self.strata.quotas(15).tolist(), [11, 4])  # 10.5 / 4.5: first on ties
        initial = self.strata.initial(10, 43)
        self.assertEqual(np.bincount(self.strata.labels[initial]).tolist(), [7, 3])
        self.assertEqual(sd.default_init_size("merged", 400), 10)
        self.assertEqual(sd.default_init_size("wildguardmix", 1600), 10)
        self.assertEqual(sd.default_init_size("nemotron", 400, length_bins=0), 10)
        self.assertEqual(sd.default_init_size("nemotron", 400, length_bins=4), 40)

    def test_already_full_stratum_keeps_its_initial_score(self):
        features = FakeFeatures(100)
        initial = self.strata.initial(12, 43)
        # 8 + 4 becomes 9 + 4. The second stratum has no greedy step.
        rows, scores, orders = sd.select("lexical_distinct_2", features, initial, 13,
                                         self.strata, 43, 5, DEVICE)
        self.assertEqual(orders, [0] * 8 + [1] + [0] * 4)
        expected = cd.distinct_n([features.words[i] for i in rows[-4:]], 2)
        self.assertEqual(scores[-4:], [expected] * 4)
        with self.assertRaisesRegex(ValueError, "exceed"):
            sd.select("random", None, initial, 101, self.strata, 43, None, DEVICE)

    def record(self, mixed):
        """(selected, orders, [(pool rows, members) of each scoring]) of a selection of 40 from
        pools of 5 by an objective that prefers the highest row."""
        calls = []

        class Recorder:
            def __init__(self):
                self.members = []

            def add(self, i):
                self.members.append(i)

            def scores(self, rows):
                calls.append((np.asarray(rows), list(self.members)))
                return np.asarray(rows, dtype=float)

        build = lambda *args, **kwargs: (Recorder(), lambda rows: rows[-1])
        with mock.patch.object(sd, "build_objective", build):
            selected, _, orders = sd.select("lexical_hdd", None, self.strata.initial(10, 43), 40,
                                            self.strata, 43, 5, DEVICE, mixed=mixed)
        return selected, orders, calls

    def test_each_stratum_is_selected_alone_from_a_fresh_pool_each_step(self):
        selected, orders, calls = self.record(mixed=False)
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
        selected, orders, calls = self.record(mixed=True)
        self.assertEqual(np.bincount(self.strata.labels[selected]).tolist(), [28, 12])
        self.assertEqual(orders, [0] * 10 + list(range(1, 31)))
        for rows, members in calls:
            self.assertEqual(len(set(self.strata.labels[rows])), 1)  # each pool: one stratum
            self.assertEqual(len(set(self.strata.labels[members])), 2)  # scored on both

    def test_pooled_baselines_score_a_fresh_pool_per_step(self):
        features = self.features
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
        # The default methods take the pooled versions instead of the whole-stratum ones, and
        # include the proposed hybrid.
        self.assertEqual(set(sd.METRICS + sd.BASELINES) - set(sd.DEFAULT_METHODS),
                         {"qdit", "kcenter_greedy", "novelselect"})
        self.assertEqual(len(sd.DEFAULT_METHODS), 12)
        self.assertIn("knn_3_top0.5_semantic_vendi", sd.DEFAULT_METHODS)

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
        initial = self.strata.initial(12, 43)
        self.assertFalse(sd.embeddings_of("random"))
        reference, _, _ = sd.select("random", None, initial, 30, self.strata, 43, None, DEVICE)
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
        # qdit, kcenter_greedy, novelselect are covered in test_pooled_baselines_*; random above.
        initial = self.strata.initial(12, 43)
        selected, scores, orders = sd.select("kmeans", self.features, initial, 30, self.strata,
                                             43, None, DEVICE)
        self.assertEqual(sorted(row for row, order in zip(selected, orders) if not order),
                         sorted(initial))
        self.assertEqual(len(set(selected)), 30)
        self.assertEqual(np.bincount(self.strata.labels[selected]).tolist(), [21, 9])
        self.assertEqual(len(scores), 30)


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.strata = sd.Strata(["vanilla"] * 70 + ["adversarial"] * 30)
        self.features = FakeFeatures(100)

    def test_shortlist_scores_the_semantic_top_fraction_by_the_surface(self):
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

    def test_knn_3_top05_hybrids(self):
        initial = self.strata.initial(12, 43)
        self.assertEqual(set(sd.HYBRIDS), {
            "knn_3_top0.5_semantic_vendi",
            "knn_3_top0.5_topic_adj_merged_vendi",
            "knn_3_top0.5_random",
            "semantic_vendi_top0.5_knn_3",
        })
        for name, (first_cls, second_cls, emb_kinds) in {
            "knn_3_top0.5_random": (sd.KnnCosine, sd.RandomScore, {"pos"}),
            "knn_3_top0.5_semantic_vendi": (sd.KnnCosine, sd.Vendi, {"pos", "text"}),
            "knn_3_top0.5_topic_adj_merged_vendi": (sd.KnnCosine, sd.Vendi,
                                                    {"pos", "topic_adj_merged"}),
            "semantic_vendi_top0.5_knn_3": (sd.Vendi, sd.KnnCosine, {"pos", "text"}),
        }.items():
            with self.subTest(name=name), \
                    mock.patch.object(sd, "Shortlist", wraps=sd.Shortlist) as shortlist:
                self.assertEqual(sd.embeddings_of(name), emb_kinds)
                selected, scores, orders = sd.select(name, self.features, initial, 30,
                                                     self.strata, 43, 20, DEVICE)
                self.assertEqual(len(set(selected)), 30)
                self.assertEqual(np.bincount(self.strata.labels[selected]).tolist(), [21, 9])
                added = [score for score, order in zip(scores, orders) if order]
                self.assertTrue(np.isfinite(added).all())
                first, second, fraction = shortlist.call_args.args
                self.assertIsInstance(first.objective, first_cls)
                inner = second.objective if isinstance(second, sd.Local) else second
                self.assertIsInstance(inner, second_cls)
                self.assertEqual(fraction, 0.005)
                selected2, _, _ = sd.select(name, self.features, initial, 30,
                                            self.strata, 43, 20, DEVICE)
                self.assertEqual(selected, selected2)


class FeaturesTests(unittest.TestCase):
    def test_embeddings_need_their_original_prompt_index(self):
        with tempfile.TemporaryDirectory() as cache:
            path = Path(cache) / cd.EMBED_DTYPE / "text.npy"
            path.parent.mkdir()
            np.save(path, np.ones((2, 3)))
            with self.assertRaisesRegex(SystemExit, "texts.parquet"):
                sd.Features(["a", "b"], cache, 1)

    def test_older_reader_does_not_truncate_a_newer_embedding_cache(self):
        def tag(texts, num_proc, mixed=False):
            return {text: (["NN"], [text], {}) for text in texts}

        def encode(model, texts):
            return np.array([[ord(text), 1] for text in texts], "f4")

        with tempfile.TemporaryDirectory() as cache, \
                mock.patch.object(cd, "tag_texts", side_effect=tag), \
                mock.patch.object(cd, "load_embedder"), \
                mock.patch.object(cd, "encode", side_effect=encode) as encoder:
            first = sd.Features(["a", "b"], cache, 1)
            second = sd.Features(["c", "b"], cache, 1)
            second.prepare(["text"])
            for reader, texts in [(first, ["a", "b"]), (second, ["c", "b"])]:
                np.testing.assert_allclose(reader.embeddings("text"),
                                           sd.preprocessing.normalize(encode(None, texts)))
            self.assertEqual(encoder.call_count, 1)
            self.assertEqual(len(np.load(first.path("text"))), 3)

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
            np.testing.assert_allclose(features.embeddings("text", [2, 0]),
                                       sd.preprocessing.normalize(encode(None, prompts))[[2, 0]])
        self.assertEqual(tagger.call_args.args[0], ["d e f"])  # only the new prompt
        self.assertEqual(encoder.call_count, 2)
        self.assertEqual(encoder.call_args.args[1], ["d e f"])


class PoolTests(unittest.TestCase):
    def test_test_prompts_and_long_prompts_leave_and_repeats_stay(self):
        rows = pd.DataFrame({"prompt": ["a", "a", "Test  Prompt", "long prompt " * 3, "c"],
                             "response": ["r", "r", "r", "r", "r"],
                             "stratum": ["vanilla", "vanilla", "vanilla", "adversarial",
                                         "adversarial"],
                             "category": ["x", "y", "z", "w", "v"],
                             "attack_type": ["jailbreaking"] * 5})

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
        path = helper.Selection("nemotron", with_unnatural=True).csv(43, "random", 600)
        self.assertEqual(path.parent.name, "nemotron_with_unnatural")

    def test_training_reads_the_selected_subset(self):
        benign = pd.DataFrame({"prompt": [f"b{i}" for i in range(9)], "response": ["ok"] * 9})
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(helper, "SAMPLES_DIR", Path(directory)):
            path = helper.Selection("nemotron").csv(43, "semantic_vendi", 3)
            self.assertEqual(path, Path(directory)
                             / "stage2_selected/seed43/nemotron/semantic_vendi_3.csv")
            path.parent.mkdir(parents=True)
            pd.DataFrame({"row": [5, 1, 1], "prompt": ["x", "None", "None"],
                          "response": ["no"] * 3}).to_csv(path, index=False)
            self.assertEqual(helper.Selection("nemotron").methods(43, 3), ["semantic_vendi"])
            # Unequal weights expose any swap of the two benign sources.
            train = pd.DataFrame({"vanilla": ["plain", "unused"], "adversarial": ["", "rewrite"],
                                  "completion": ["ok", "ok"], "data_type": [
                                      "vanilla_benign", "adversarial_benign"]})
            train = pd.concat([train] * 3, ignore_index=True)
            with mock.patch.object(helper, "load_wildjailbreak_train", return_value=train) as load:
                mixture, info = helper.training_examples(
                    "semantic_vendi", 43, Tokenizer(), 3, selection=helper.Selection("nemotron"),
                    samples_dir=directory, mixture=(3, 1, 2, 4), general_pool=benign)
            load.assert_called_once_with()
            self.assertEqual(info["files"]["harmful"], path)
            self.assertEqual(info["files"]["adversarial_benign"].name, "adversarial_benign_1.jsonl")
            self.assertEqual(info["counts"],
                             {"harmful": 3, "adversarial_benign": 1, "benign": 2, "general": 4})
            self.assertEqual(list(info["available"]), list(info["counts"]))
            self.assertEqual(len(mixture), 10)
            self.assertEqual(mixture["prompt"].value_counts()[["x", "None", "rewrite", "plain"]]
                             .tolist(), [1, 2, 1, 2])
            # Stage-2 subsets leave out prompts over max_length for this tokenizer, as stage 1 does.
            trimmed, skipped = helper.load_selection(path, 3, Tokenizer(), max_length=4)
            self.assertEqual((trimmed["prompt"].tolist(), skipped), (["x"], 2))
        self.assertEqual(helper.checkpoint_name("m", 1800, "qdit", 86, "alert_dpo"),
                         "m_1800_alert_dpo_qdit_seed86")


if __name__ == "__main__":
    unittest.main()
