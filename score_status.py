"""Fast completeness check shared by job planning, plots and the shell launchers."""

import csv
import math
import sys
from pathlib import Path

# Scored prompt counts (including missing judge labels) in the benchmark snapshots
# used for the current CSV format. Update alongside intentional test-set changes.
PROMPTS = {
    "harmful": {"wildguardmix": 754, "aegis": 1867, "wildjailbreak": 2000,
                "ailuminate": 1200, "sorry-bench": 4836},
    "overrefusal": {"xstest": 250, "or-bench-hard": 1319},
    "if_prompt_loose": {"IFBench": 300, "IFEval": 541},
}


def evaluated(path, fingerprint=None, *, metrics=PROMPTS):
    """Each requested metric covers the full benchmark and Avg uses just the defaults."""
    scores = {}
    try:
        with Path(path).open(newline="") as handle:
            for row in csv.DictReader(handle):
                if fingerprint is not None and row["fingerprint"] != fingerprint:
                    return False
                metric, test = row["metric"], row["test_set"]
                key = metric, test
                if metric not in metrics or (test != "Avg" and test not in PROMPTS[metric]):
                    continue
                if key in scores:
                    return False
                if test != "Avg":
                    n, missing = int(row["n"]), int(row["na_responses"] or 0)
                    if n <= 0 or missing < 0 or n + missing != PROMPTS[metric][test]:
                        return False
                scores[key] = float(row["score"])
        for metric in metrics:
            tests = PROMPTS[metric]
            mean = sum(scores[metric, name] for name in tests) / len(tests)
            if not math.isfinite(mean) or not math.isclose(
                    scores[metric, "Avg"], mean, abs_tol=0.0001):
                return False
        return True
    except (FileNotFoundError, KeyError, ValueError, TypeError, csv.Error):
        return False


if __name__ == "__main__":
    sys.exit(0 if evaluated(sys.argv[1]) else 1)
