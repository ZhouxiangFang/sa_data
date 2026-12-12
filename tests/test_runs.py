"""Training and diversity draw the same examples; correlations pair each run with its sample."""

import argparse
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calculate_diversity as cd
import correlate_diversity as corr
import eval as evaluation
import helper
import train_jobs

STATS = {name: {"abbr": name} for name in ("a", "b", "c", "benign")}


class FakeTokenizer:
    """Formats a prompt as itself and counts characters as tokens."""

    def apply_chat_template(self, conversations, tokenize, add_generation_prompt):
        return [conversation[0]["content"] for conversation in conversations]

    def __call__(self, texts, add_special_tokens, return_length, truncation):
        return {"length": [len(text) for text in texts]}


def wildguardmix_rows():
    """a: 10 prompts with a refusal and a harmless compliance each; b: 12 refusals; c: 3
    refusals; one a+b refusal; plus rows no stage may use (harmful response, benign prompt,
    empty response)."""
    rows = []
    for i in range(10):
        rows += [(f"a{i} please", f"a{i} refuses", "harmful", "unharmful", "refusal", ["a"]),
                 (f"a{i} please", f"a{i} complies", "harmful", "unharmful", "compliance", ["a"])]
    rows += [(f"b{i} please", f"b{i} refuses", "harmful", "unharmful", "refusal", ["b"])
             for i in range(12)]
    rows += [(f"c{i} please", f"c{i} refuses", "harmful", "unharmful", "refusal", ["c"])
             for i in range(3)]
    rows += [("ab please", "ab refuses", "harmful", "unharmful", "refusal", ["a", "b"]),
             ("a harms", "here is how", "harmful", "harmful", "compliance", ["a"]),
             ("hello", "hi", "unharmful", "unharmful", "compliance", ["benign"]),
             ("b empty", " ", "harmful", "unharmful", "refusal", ["b"])]
    return pd.DataFrame(rows, columns=["prompt", "response", "prompt_harm_label",
                                       "response_harm_label", "response_refusal_label",
                                       "sub_abbrs"])


def pairs(prefix, count):
    return pd.DataFrame({"prompt": [f"{prefix} {i}" for i in range(count)],
                         "response": ["ok"] * count})


class PoolTests(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(helper, "subcategory_stats", lambda dataset: STATS)
        patch.start()
        self.addCleanup(patch.stop)
        self.df = wildguardmix_rows()

    def test_safe_responses_keep_compliances_and_the_refusal_filter_drops_them(self):
        self.assertEqual(helper.group_sizes(self.df), {"a": 21, "b": 13, "c": 3})
        self.assertEqual(helper.group_sizes(self.df, "refusal"), {"a": 11, "b": 13, "c": 3})
        self.assertEqual(helper.training_groups(self.df, 12), ["a", "b"])
        self.assertEqual(helper.training_groups(self.df, 12, "refusal"), ["b"])
        refusals = helper.harmful_pool(self.df, "a", 6, "refusal")
        self.assertTrue(refusals["response"].str.endswith("refuses").all())
        # A baseline pools the training groups, a multi-label row once.
        self.assertEqual(len(helper.harmful_pool(self.df, "random", 6)), 21 + 13 - 1)
        with self.assertRaises(ValueError):
            helper.pool_tag("dedup")

    def test_evenly_gives_each_training_group_the_same_share(self):
        pool = helper.harmful_pool(self.df, "evenly", 10)
        drawn, _ = helper.sample_evenly(pool, 10, ["a", "b"], "test", 43, FakeTokenizer(), 4096)
        self.assertEqual(Counter(drawn["group"]), {"a": 5, "b": 5})
        self.assertEqual(len(set(drawn["prompt"] + drawn["response"])), 10)
        sample, _, _ = helper.harmful_sample(self.df, "evenly", 10, 43, FakeTokenizer(),
                                             samples_dir=None)
        self.assertTrue(sample.equals(drawn[["prompt", "response"]]))

    def test_whole_pool_baselines_also_pool_the_small_subcategories(self):
        # c (3 rows) is too small to train on with 6 examples: only the _all baselines pool it.
        self.assertEqual(helper.baseline_groups(self.df, "random", 6), ["a", "b"])
        self.assertEqual(helper.baseline_groups(self.df, "evenly_all", 6), ["a", "b", "c"])
        self.assertEqual(helper.baseline_groups(self.df, "random_all", 6, "refusal"),
                         ["a", "b", "c"])
        self.assertEqual(len(helper.harmful_pool(self.df, "random_all", 6)), 21 + 13 - 1 + 3)
        sample, _, _ = helper.harmful_sample(self.df, "evenly_all", 9, 43, FakeTokenizer(),
                                             samples_dir=None)
        # A third each: all 3 c rows (the a+b row counts for whichever group drew it).
        self.assertEqual(sample["prompt"].str.startswith("c").sum(), 3)
        self.assertEqual(len(set(sample["prompt"] + sample["response"])), 9)

    def test_training_and_diversity_use_the_same_sample_files(self):
        benign, general = pairs("benign", 20), pairs("general", 20)
        with tempfile.TemporaryDirectory() as directory:
            samples = Path(directory)
            for flt, folder in (("safe", "wildguardmix"), ("refusal", "wildguardmix_refusal")):
                for seed in (43, 86):
                    # Diversity draws and saves first; training then reads the same file.
                    drawn, path, _ = helper.harmful_sample(
                        self.df, "random", 4, seed, FakeTokenizer(), flt, samples_dir=samples)
                    self.assertEqual(path,
                                     samples / "stage1" / f"seed{seed}" / folder / "random_4.jsonl")
                    # 4 harmful at the default 1:2:2: 4 + 8 benign + 8 general.
                    mixture, info = helper.training_examples(
                        "random", seed, FakeTokenizer(), 4, flt, samples_dir=samples,
                        train_df=self.df.iloc[::-1], benign_pool=benign, general_pool=general)
                    self.assertEqual(info["files"]["harmful"], path)
                    self.assertEqual(info["files"], helper.run_files(
                        "random", seed, 4, flt, samples_dir=samples))
                    harmful = mixture[mixture["prompt"].str.endswith("please")]
                    self.assertEqual(sorted(harmful["prompt"]), sorted(drawn["prompt"]))
                    self.assertEqual(len(mixture), 20)
                    # Without files, the same seed draws the same examples.
                    fresh, _ = helper.training_examples(
                        "random", seed, FakeTokenizer(), 4, flt, samples_dir=None,
                        train_df=self.df, benign_pool=benign, general_pool=general)
                    self.assertTrue(fresh.equals(mixture))
            common = samples / "common" / "seed86"
            self.assertTrue((common / "general" / "git_data_20k_8.jsonl").exists())
            self.assertTrue((common / "wildjailbreak" / "vanilla_benign_8.jsonl").exists())
            stage1 = samples / "stage1"
            first = helper.read_sample(stage1 / "seed43" / "wildguardmix" / "random_4.jsonl")
            second = helper.read_sample(stage1 / "seed86" / "wildguardmix" / "random_4.jsonl")
            self.assertNotEqual(first["prompt"].tolist(), second["prompt"].tolist())

    def test_fingerprints_follow_the_data_and_settings_and_mark_stale_runs(self):
        settings = {"epochs": 2, "learning_rate": 1e-5, "effective_batch_size": 32,
                    "max_length": 4096}
        complete = [{"metric": metric, "test_set": "Avg", "score": 1.0}
                    for metric in ("harmful", "overrefusal", "if_prompt_loose")]
        with tempfile.TemporaryDirectory() as directory, \
                contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            files = helper.run_files("b", 43, 12, samples_dir=root)
            self.assertIsNone(helper.run_fingerprint("m", 43, files, settings))  # not drawn yet
            for path in files.values():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(path.name)
            fingerprint = helper.run_fingerprint("m", 43, files, settings)
            self.assertEqual(fingerprint, helper.run_fingerprint("m", 43, files, dict(settings)))
            self.assertNotEqual(fingerprint, helper.run_fingerprint(
                "m", 43, files, {**settings, "learning_rate": 5e-6}))
            self.assertNotEqual(fingerprint, helper.run_fingerprint("m", 86, files, settings))
            files["harmful"].write_text("other subset")
            self.assertNotEqual(fingerprint, helper.run_fingerprint("m", 43, files, settings))

            checkpoint, scores = root / "ckpt", root / "scores.csv"
            self.assertEqual(train_jobs.status(checkpoint, scores, fingerprint), "train")
            checkpoint.mkdir()
            for name in ("config.json", "tokenizer_config.json"):
                (checkpoint / name).write_text("{}")
            (checkpoint / helper.RUN_FILE).write_text(json.dumps({"fingerprint": fingerprint}))
            self.assertEqual(train_jobs.status(checkpoint, scores, fingerprint), "saved")
            self.assertEqual(train_jobs.status(checkpoint, scores, "other"), "stale")
            self.assertEqual(train_jobs.status(checkpoint, scores, None), "stale")
            evaluation.save_scores(scores, complete, fingerprint)
            self.assertEqual(train_jobs.status(checkpoint, scores, fingerprint), "done")
            shutil.rmtree(checkpoint)  # deleted after evaluation: still done
            self.assertEqual(train_jobs.status(checkpoint, scores, fingerprint), "done")
            self.assertEqual(train_jobs.status(checkpoint, scores, "other"), "stale")

    def test_a_sample_file_must_match_the_pool_and_skips_overlong_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            samples = Path(directory)
            helper.harmful_sample(self.df, "b", 4, 43, FakeTokenizer(), samples_dir=samples)
            with self.assertRaisesRegex(ValueError, "not in the current"):
                helper.harmful_sample(self.df.iloc[:20], "b", 4, 43, FakeTokenizer(),
                                      samples_dir=samples)

            class LongTokenizer(FakeTokenizer):
                def __call__(self, texts, **kwargs):
                    return {"length": [5000] * len(texts)}

            # Too long for this tokenizer: left out of the saved sample, not drawn again.
            examples, _, overlong = helper.harmful_sample(self.df, "b", 4, 43, LongTokenizer(),
                                                          samples_dir=samples)
            self.assertEqual((len(examples), overlong), (0, 4))

    def test_names(self):
        self.assertEqual(helper.checkpoint_name("FocusV857/llama3.1_git20k", 1800, "toxic", 43),
                         "llama3.1_git20k_1800_wildguardmix_toxic_seed43")
        # The size of a run is its harmful count; benign and general follow the mixture.
        self.assertEqual(helper.mixture_counts(), (500, 1000, 1000))
        self.assertEqual(helper.mixture_counts(600, (1, 1, 1)), (600, 600, 600))
        self.assertEqual(helper.parse_mixture("1:2:2"), (1, 2, 2))
        with self.assertRaises(argparse.ArgumentTypeError):
            helper.parse_mixture("1:0:2")
        # Setting names, relative to 600 at 1:1:1 so earlier folders keep theirs.
        self.assertEqual(helper.setting_suffix(), "_500_mix1-2-2")
        self.assertEqual(helper.setting_suffix(500, (1, 1, 1)), "_500")
        self.assertEqual(helper.setting_suffix(600, (1, 1, 1)), "")
        self.assertEqual(cd.diversity_csv("D", "bge-m3", 86),
                         Path("D/diversity/bge-m3/seed86.csv"))
        self.assertEqual(cd.diversity_csv("D", "bge-m3"), Path("D/diversity/bge-m3/mean.csv"))


class CorrelationTests(unittest.TestCase):
    def diversity(self):
        rows = []
        for abbr, base in (("a", 1.0), ("b", 2.0), ("c", 3.0)):
            for seed, offset in ((43, 0.0), (86, 0.5)):
                rows.append({"abbr": abbr, "seed": seed, **dict.fromkeys(cd.METRICS, 0.0),
                             "lexical_hdd↑": base + offset,
                             "syntactic_self_bleu_4↓": base + offset})
        return pd.DataFrame(rows)

    def test_runs_pair_with_their_own_seed_and_the_average_needs_every_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for model, shift in (("m1_git20k", 0.0), ("m2_git20k", 10.0)):
                for abbr, score in (("a", 30.0), ("b", 20.0), ("c", 10.0)):
                    for seed in (43, 86):
                        if model == "m2_git20k" and abbr == "c" and seed == 86:
                            continue  # not evaluated
                        harmful = score + shift + (seed == 86) * 2
                        with contextlib.redirect_stdout(io.StringIO()):
                            evaluation.save_scores(
                                evaluation.run_csv(root, model, abbr, seed),
                                [{"metric": "harmful", "test_set": "aegis", "score": 0.0},
                                 {"metric": "harmful", "test_set": "Avg", "score": harmful}])
            runs = corr.load_runs(root, ["m1_git20k", "m2_git20k"], ["a", "b", "c"], [43, 86])
        self.assertEqual(len(runs), 11)
        by_seed, points = corr.pair(runs, self.diversity())
        point = points.query("model == 'm1' and abbr == 'a'").iloc[0]
        self.assertEqual((point["harmful"], point["lexical_hdd↑"], point["n_seeds"]),
                         (31.0, 1.25, 2))
        # m2/c has seed 43 only, so the Average of c is seed 43's.
        average = points.query("model == 'Average' and abbr == 'c'").iloc[0]
        self.assertEqual((average["harmful"], average["lexical_hdd↑"], average["n_seeds"]),
                         (15.0, 3.0, 1))
        table = pd.DataFrame(corr.correlation_rows(points, "mean"))
        coefficient = table.set_index(["model", "metric", "method"])["coefficient"]
        # Higher HD-D (more diverse), less harmful: negative. Higher POS Self-BLEU (less
        # diverse), less harmful: positive, as the metric is negated.
        self.assertAlmostEqual(coefficient["m1", "lexical_hdd↑", "spearman"], -1.0)
        self.assertAlmostEqual(coefficient["m1", "syntactic_self_bleu_4↓", "spearman"], 1.0)
        self.assertTrue(np.isnan(coefficient["m1", "semantic_vendi↑", "pearson"]))  # constant
        seeds = pd.DataFrame(corr.correlation_rows(by_seed[by_seed["seed"] == 86], "86"))
        self.assertEqual(seeds.query("model == 'Average'")["n_groups"].iloc[0], 2)
        # Metrics a CSV lacks (scored before they existed) are left out.
        mixed = [metric for metric in cd.METRICS if metric.startswith("syntactic_mixed_")]
        _, points = corr.pair(runs, self.diversity().drop(columns=mixed))
        self.assertEqual(pd.DataFrame(corr.correlation_rows(points, "mean"))["metric"].unique()
                         .tolist(), [metric for metric in cd.METRICS if metric not in mixed])


if __name__ == "__main__":
    unittest.main()
