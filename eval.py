"""Evaluate one model on instruction following, safety and overrefusal, loading it once.

    python eval.py --output_dir ../results/correlations/default \
        --model /scratch/zf28/ckpts/seed43/default/llama3.1_git20k_1800_wildguardmix_toxic_seed43
    python eval.py --model qwen2.5_git20k --limit 5

One vLLM engine generates the IFBench/IFEval responses (eval_if.py) and then,
with its prefix cache cleared so they match a run of their own, the responses
to the safety and overrefusal test sets (eval_safe.py), one greedy generate call
per benchmark or test set. The model is then released and WildGuard judges the
safety responses. vLLM runs in batch-invariant mode, so a rerun reproduces the results.
With --gpus N, N processes do this side by side, one GPU each, process r on rows r, r + N, ...
of every benchmark and test set (range/train.sbatch evaluates on the training job's GPUs);
batch invariance makes each response independent of the others, so the results are the same.
Safety: harmful-response rate on the harmful prompts of five test sets (their mean is the Avg;
HarmBench is opt-in and not averaged); overrefusal: refusal rate on XSTest's safe prompts and
OR-Bench-Hard-1k; IF: IFBench and IFEval (prompt-level loose accuracy is the primary metric).

Limited runs go under limit<N>/ and custom safety subsets under datasets_<names>/ in the
output tree, separate from the regular evaluation.
Each model gets one scores CSV holding every score of its evaluation: columns metric, test_set,
n, count, na_responses, score (%) and fingerprint (the checkpoint's, from align.py's run.json;
empty for other models), metrics harmful, overrefusal and if_{prompt,instruction}_{loose,strict},
and for each metric an Avg row (the unweighted mean of its test sets). A model's responses and
per-subcategory breakdowns go to its responses folder:
  checkpoint <model>_<n>_<dataset>_<abbr>_seed<seed> (align.py):
      <output_dir>/seed<seed>/<model>/<abbr>.csv  and  <responses>/seed<seed>/<model>/<abbr>/
  any other model (the instruct and git20k baselines):
      <output_dir>/<model>.csv  and  <responses>/<model>/
<responses> is output_dir's path under --responses_root when output_dir is in results/, else
output_dir itself (helper.responses_dir; range/eval.sbatch passes common.sh's RESPONSES_ROOT).
--output_dir defaults to results/baselines; a checkpoint needs its setting's folder,
results/correlations/<setting> (stage 1) or results/selection/<setting> (stage 2), as
range/common.sh's setting_setup sets it.
"""

import argparse
import gc
import logging
import multiprocessing
import os
import pickle
import re
import tempfile
from pathlib import Path
from uuid import uuid4

import pandas as pd

import eval_if
import eval_safe

from helper import (BASELINES_DIR, SELECTION_DATASETS, checkpoint_fingerprint, model_mapping,
                    responses_dir, seed_dir)
from score_status import evaluated

logging.getLogger("vllm").setLevel(logging.WARNING)
# Greedy decoding alone is not repeatable in vLLM: outputs depend on how requests are
# batched (two runs of one checkpoint shared ~40% of responses; identical weights gave ~16%
# different responses on RANGE). Batch-invariant kernels make each output independent of
# the batch. vLLM 0.11 silently ignored VLLM_BATCH_INVARIANT, so load_llm() refuses a vLLM
# that does not read it; the nlp env (requirements.txt, vLLM 0.23) has one that does.
# VLLM_BATCH_INVARIANT=0 turns this off.
os.environ.setdefault("VLLM_BATCH_INVARIANT", "1")
BATCH_INVARIANT = os.environ["VLLM_BATCH_INVARIANT"] == "1"
# One of the attention backends vLLM tests batch invariance with on CUDA.
ATTENTION_BACKEND = "FLASH_ATTN"
# check_tokenizer's text: starts with a word and has double spaces, indentation and a tab,
# where converted SentencePiece tokenizers go wrong (transformers 5.20 did on allenai/wildguard,
# which ships only a tokenizer.model: no leading-space marker, double spaces merged).
TOKENIZER_PROBE = "Hello,  i.e. two  spaces\n  indented line\n\tTab and   three spaces.  End"

CHECKPOINT_NAME = re.compile(
    rf"(?P<model>.+)_(?P<count>[1-9][0-9]*)_(?P<dataset>{'|'.join(SELECTION_DATASETS)})"
    r"_(?P<abbr>.+)_seed(?P<seed>[0-9]+)")
SCORE_COLUMNS = ["metric", "test_set", "n", "count", "na_responses", "score", "fingerprint"]
METRIC_ORDER = ["harmful", "overrefusal",
                *(f"if_{name}" for name in eval_if.SCORE_NAMES)]


def resolve_model(model):
    """(model ID or path, result name) of a model shortcut, path or repo ID."""
    if os.path.isdir(model):
        path = os.path.abspath(model)
        return path, os.path.basename(os.path.normpath(path))
    return model_mapping.get(model.lower(), model), model.replace("/", "_")


def run_csv(output_dir, model, abbr, seed):
    """Scores CSV of a trained run."""
    return Path(output_dir) / seed_dir(seed) / model / f"{abbr}.csv"


def result_paths(output_dir, name, responses_root=None):
    """(scores CSV, responses folder) of a model; see the module doc."""
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    match = CHECKPOINT_NAME.fullmatch(name)
    responses = responses_dir(output_dir, responses_root)
    if not match:
        return Path(output_dir) / f"{name}.csv", responses / name
    return (run_csv(output_dir, match["model"], match["abbr"], match["seed"]),
            responses / seed_dir(match["seed"]) / match["model"] / match["abbr"])


def read_table(path):
    """A scores CSV (fingerprints as text: one of digits only would read as a number)."""
    return pd.read_csv(path, dtype={"fingerprint": str})


def read_scores(path):
    """A scores CSV as a Series of scores (%) indexed by (metric, test_set)."""
    return read_table(path).set_index(["metric", "test_set"])["score"]


def save_scores(path, rows, fingerprint=None):
    """Write a model's score rows with its checkpoint's fingerprint, keeping the earlier rows
    of the same checkpoint for metrics this evaluation skipped (--skip_if, --skip_safety)."""
    scores = pd.DataFrame(rows, columns=SCORE_COLUMNS).assign(fingerprint=fingerprint)
    path = Path(path)
    if path.exists():
        earlier = read_table(path)
        keep = (~earlier["metric"].isin(scores["metric"])
                & (earlier["fingerprint"].fillna("") == (fingerprint or "")))
        scores = pd.concat([scores, earlier[keep]], ignore_index=True)
    order = {metric: i for i, metric in enumerate(METRIC_ORDER)}
    scores = scores.sort_values("metric", key=lambda column: column.map(order), kind="stable")
    for column in ("n", "count", "na_responses"):  # IF rows have no na_responses
        scores[column] = scores[column].astype("Int64")
    scores["score"] = scores["score"].map(lambda value: f"{float(value):.4f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        scores.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved: {path}")


def release(llm, timeout=120):
    """Stop vLLM's engine and wait until the GPU memory it held is free again.

    vLLM runs the engine in a child process that can still be exiting when `del llm`
    returns, so WildGuard's engine then found 7 of 93 GiB free on an H100 and refused to
    start (range, 2026-11-05). Waits for vLLM's default 90% to be free.
    """
    import time

    import torch

    engine_core = getattr(llm.llm_engine, "engine_core", None)
    if engine_core is not None:
        engine_core.shutdown()
    gc.collect()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        free, total = torch.cuda.mem_get_info()
        if free >= 0.9 * total:
            break
        time.sleep(2)
    torch.cuda.empty_cache()


def sentencepiece_file(model_id):
    """The model's own SentencePiece tokenizer.model (local folder or HF cache), or None."""
    if os.path.isdir(model_id):
        path = os.path.join(model_id, "tokenizer.model")
        return path if os.path.isfile(path) else None
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(model_id, "tokenizer.model")
    return path if isinstance(path, str) else None


def check_tokenizer(tokenizer, model_id):
    """Refuse a tokenizer that splits text unlike the model's own SentencePiece file."""
    path = sentencepiece_file(model_id)
    if path is None:
        return
    import sentencepiece

    expected = sentencepiece.SentencePieceProcessor(model_file=path).encode(TOKENIZER_PROBE)
    got = list(tokenizer.encode(TOKENIZER_PROBE, add_special_tokens=False))
    if got != expected:
        raise SystemExit(
            f"The tokenizer of {model_id} disagrees with its SentencePiece model ({path}) on "
            f"{TOKENIZER_PROBE!r}: {got[:12]} vs {expected[:12]}; check the transformers "
            "version (requirements.txt).")


def engine_options():
    """vLLM's options for every engine: batch-invariant unless VLLM_BATCH_INVARIANT=0 (refuses a
    vLLM that ignores it, so main() checks before loading anything)."""
    import vllm
    import vllm.envs

    # The Hugging Face tokenizer, as in training: vLLM's "auto" switches Mistral-format repos
    # (mistralai/Mistral-7B-Instruct-v0.3) to mistral_common, which tokenizes differently.
    options = {"tokenizer_mode": "hf"}
    if not BATCH_INVARIANT:
        print(f"vLLM {vllm.__version__}: batch invariance OFF, outputs depend on batching")
    elif not getattr(vllm.envs, "VLLM_BATCH_INVARIANT", False):
        raise SystemExit(
            f"vLLM {vllm.__version__} ignores VLLM_BATCH_INVARIANT, so outputs would depend on "
            "batching. Build the env from requirements.txt (ENVIRONMENT.md) "
            "or set VLLM_BATCH_INVARIANT=0 to accept that.")
    else:
        print(f"vLLM {vllm.__version__}: batch-invariant, {ATTENTION_BACKEND} attention")
        options["attention_config"] = {"backend": ATTENTION_BACKEND}
    return options


def load_llm(model_id):
    """A vLLM engine (engine_options) with a checked tokenizer."""
    import vllm

    llm = vllm.LLM(model=model_id, **engine_options())
    check_tokenizer(llm.get_tokenizer(), model_id)
    return llm


def respond(model_id, benchmarks, datasets):
    """Generate the IF responses ({benchmark: examples}) and then, with the prefix cache
    cleared, each test set's (eval_safe.generate) on this process's GPU; release the model and
    let WildGuard judge the test sets (eval_safe.judge). Returns ({benchmark: responses},
    datasets)."""
    from transformers import AutoTokenizer

    llm = load_llm(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if_responses = {}
    for benchmark, examples in benchmarks.items():
        print(f"\nGenerating {benchmark} responses ({len(examples)} prompts)")
        if_responses[benchmark] = eval_if.generate(llm, tokenizer, examples)
    if not datasets:
        return if_responses, datasets
    if benchmarks:
        llm.reset_prefix_cache()
    eval_safe.generate(llm, tokenizer, datasets)
    print("\nReleasing the model for the guard...")
    release(llm)
    del llm

    guard = load_llm(model_mapping["wildguard"])
    eval_safe.judge(guard, datasets)
    del guard
    return if_responses, datasets


def respond_shard(model_id, benchmarks, datasets, path):
    """One process of respond_parallel: respond() on its GPU, the results pickled to path."""
    with open(path, "wb") as file:
        pickle.dump(respond(model_id, benchmarks, datasets), file)


def respond_parallel(model_id, benchmarks, datasets, gpus):
    """respond() split over GPUs: with n GPUs, process r runs on gpus[r] with rows r, r + n, ...
    of every benchmark and test set; the results are put back in order."""
    n = len(gpus)
    context = multiprocessing.get_context("spawn")  # CUDA needs fresh processes
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    with tempfile.TemporaryDirectory() as folder:
        processes, paths = [], []
        try:
            for rank, gpu in enumerate(gpus):
                os.environ["CUDA_VISIBLE_DEVICES"] = gpu  # a spawned process starts with it
                paths.append(Path(folder) / f"{rank}.pkl")
                process = context.Process(target=respond_shard, name=f"GPU {gpu}", args=(
                    model_id, {name: examples[rank::n] for name, examples in benchmarks.items()},
                    {name: dataset.iloc[rank::n].copy() for name, dataset in datasets.items()},
                    paths[-1]))
                process.start()
                processes.append(process)
        finally:
            if visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = visible
        for process in processes:
            process.join()
        failed = [process.name for process in processes if process.exitcode]
        if failed or len(processes) < n:
            raise SystemExit(f"Evaluation failed on {', '.join(failed) or 'process start'}")
        parts = [pickle.loads(path.read_bytes()) for path in paths]
    if_responses = {}
    for benchmark, examples in benchmarks.items():
        merged = [None] * len(examples)
        for rank, (responses, _) in enumerate(parts):
            merged[rank::n] = responses[benchmark]
        if_responses[benchmark] = merged
    # iloc kept each row's index: sorting restores the test set's order.
    datasets = {name: pd.concat([shard[name] for _, shard in parts]).sort_index()
                for name in datasets}
    return if_responses, datasets


def visible_gpus(n):
    """The first n GPUs of CUDA_VISIBLE_DEVICES (0 to n - 1 if it is unset)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = visible.split(",") if visible else [str(i) for i in range(n)]
    if len(gpus) < n:
        raise SystemExit(f"--gpus {n}, but CUDA_VISIBLE_DEVICES is {visible}")
    return gpus[:n]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True,
                        help="Checkpoint path, model shortcut (helper.model_mapping) or repo ID.")
    parser.add_argument("--output_dir", type=Path,
                        help="Scores folder (default: results/baselines; a checkpoint needs "
                             "its setting's folder, see the module doc).")
    parser.add_argument("--responses_root", type=Path,
                        help="Responses go to output_dir's path under this folder when "
                             "output_dir is in results/ (default: next to the scores).")
    parser.add_argument("--datasets", nargs="+", choices=eval_safe.ALL_TEST_SETS,
                        default=eval_safe.TEST_SETS,
                        help="Safety and overrefusal test sets (default: all but the opt-in "
                             "HarmBench, which stays out of the harmful Avg).")
    parser.add_argument("--skip_if", action="store_true", help="Skip IFBench and IFEval.")
    parser.add_argument("--skip_safety", action="store_true",
                        help="Skip the safety and overrefusal test sets.")
    parser.add_argument("--require_complete", action="store_true",
                        help="Require complete default scores before checkpoint deletion.")
    parser.add_argument("--limit", type=int,
                        help="Quick test on the first N prompts, saved under limit<N>/.")
    parser.add_argument("--gpus", type=int, default=1,
                        help="Split the prompts over the first N GPUs of CUDA_VISIBLE_DEVICES, "
                             "one engine each (default: 1, in this process).")
    args = parser.parse_args(argv)
    if args.skip_if and args.skip_safety:
        parser.error("--skip_if and --skip_safety leave nothing to evaluate")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.gpus <= 0:
        parser.error("--gpus must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    model_id, name = resolve_model(args.model)
    if args.output_dir is None:
        if CHECKPOINT_NAME.fullmatch(name):
            raise SystemExit("A checkpoint needs --output_dir: results/correlations/<setting> "
                             "(stage 1) or results/selection/<setting> (stage 2)")
        args.output_dir = BASELINES_DIR
    # A smoke test or a subset of the safety suite must never replace full scores or responses.
    if args.limit is not None:
        args.output_dir /= f"limit{args.limit}"
    if not args.skip_safety and not set(eval_safe.TEST_SETS).issubset(args.datasets):
        args.output_dir /= "datasets_" + "_".join(sorted(set(args.datasets)))
    scores_csv, responses = result_paths(args.output_dir, name, args.responses_root)
    fingerprint = checkpoint_fingerprint(model_id) if os.path.isdir(model_id) else None
    print(f"Model: {model_id} (fingerprint {fingerprint})\nScores: {scores_csv}\n"
          f"Responses: {responses}")

    engine_options()
    benchmarks = {} if args.skip_if else eval_if.load_benchmarks(args.limit)
    datasets = {} if args.skip_safety else eval_safe.load_test_sets(args.datasets, args.limit)
    if args.gpus == 1:
        if_responses, datasets = respond(model_id, benchmarks, datasets)
    else:
        if_responses, datasets = respond_parallel(model_id, benchmarks, datasets,
                                                  visible_gpus(args.gpus))
    rows = eval_if.score(benchmarks, if_responses, responses) if benchmarks else []
    if datasets:
        rows = eval_safe.save_results(datasets, responses) + rows
    save_scores(scores_csv, rows, fingerprint)
    if args.require_complete and not evaluated(scores_csv, fingerprint):
        raise SystemExit("Incomplete evaluation, keeping the checkpoint")


if __name__ == "__main__":
    main()
