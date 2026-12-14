"""plot_bars_overall.py reads eval.py's scores CSVs of the runs and the instruct models."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval as evaluation
import helper
import plot_bars_overall as pbo
import plot_stage1_summary as stage1
import plot_stage2_summary as stage2
from score_status import PROMPTS


def write_results(root, name, harmful):
    rows = [{"metric": "harmful", "test_set": test, "score": harmful}
            for test in helper.safety_test_datasets + ["Avg"]]
    rows += [{"metric": "overrefusal", "test_set": test, "score": score}
             for test, score in (("xstest", 10.0), ("or-bench-hard", 20.0), ("Avg", 15.0))]
    rows += [{"metric": f"if_{score}", "test_set": test, "score": value}
             for score in ("prompt_strict", "instruction_strict", "prompt_loose",
                           "instruction_loose")
             for test, value in (("IFBench", 30.0), ("IFEval", 60.0), ("Avg", 45.0))]
    for row in rows:
        sizes = PROMPTS.get(row["metric"], {})
        row["n"] = sizes.get(row["test_set"], sum(sizes.values()))
    with contextlib.redirect_stdout(io.StringIO()):
        evaluation.save_scores(evaluation.result_paths(root, name)[0], rows)


class PlotTests(unittest.TestCase):
    def test_stage2_averages_only_methods_present_for_every_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = stage2.setting("nemotron", 500, (2, 1, 3, 4))
            self.assertTrue(stage2.length_table(root, ["nemotron"], (2, 1, 3, 4), 500,
                                                ["m"], 43).empty)
            write_results(root / folder, "m_2500_nemotron_random_seed43", 10.0)
            self.assertTrue(stage2.load(root, folder, ["m"], [43, 86]).empty)
            write_results(root / folder, "m_2500_nemotron_random_seed86", 20.0)
            table = stage2.load(root, folder, ["m"], [43, 86])
            self.assertEqual(table.loc["random", "harmful"], 15.0)

    def test_figures_for_trained_runs_and_the_instruct_comparison(self):
        models = ["m1_git20k", "m2_git20k"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for model in models:
                write_results(root, model, 40.0)
                write_results(root, model.replace("_git20k", "-ins"), 30.0)
                for abbr, harmful in (("random", 9.0), ("evenly", 8.0), ("toxic", 7.0),
                                      ("random_all", 6.0)):
                    write_results(root, helper.checkpoint_name(model, 1800, abbr, 43), harmful)
            argv = ["plot_bars_overall.py", "--results_dir", directory, "--baseline_dir",
                    directory, "--models", *models]
            with mock.patch.object(sys, "argv", argv):
                pbo.main()
            figures = root / "figs" / "seed43"
            for name in ("average.png", "m1.png", "sorry-bench/average.png", "scores.csv"):
                self.assertTrue((figures / name).exists(), name)
            scores = pd.read_csv(figures / "scores.csv")
            row = scores.query("model == 'Average' and version == 'toxic'").iloc[0]
            self.assertEqual((row["harmful"], row["if"]), (7.0, 45.0))
            # The whole-pool baselines only with --whole_pool.
            self.assertNotIn("random_all", set(scores["version"]))
            whole = pbo.load_scores(root, root, models, [43], whole_pool=True)
            self.assertIn("random_all", set(whole["version"]))
            instruct = pd.read_csv(root / "figs" / "instruct_vs_git20k.csv")
            self.assertEqual(instruct["IFEval_prompt_loose"].tolist(), [60.0] * 6)
            self.assertTrue((root / "figs" / "instruct_vs_git20k.png").exists())

    def test_stage1_harmful_plot_handles_single_seed_nan_sd(self):
        table = pd.DataFrame({"mean": [8.0, 12.0], "sd": [float("nan"), float("nan")]},
                             index=["toxic", "random"])
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            path = Path(directory) / "harmful.png"
            stage1.plot_harmful(table, 40.0, "title", "subtitle", (0, 50), path)
            self.assertTrue(path.exists())


if __name__ == "__main__":
    unittest.main()
