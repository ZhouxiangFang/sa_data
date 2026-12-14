# range: Slurm launchers for the RANGE cluster

Every script prints its options with `-h`; resource defaults are in `common.sh` and are
overridden through the environment. Every job runs in the `nlp` env (`../ENVIRONMENT.md`).

| Script | What it does |
| --- | --- |
| `prefetch.sh` | Run once: caches the models and datasets in `/scratch/zf28/huggingface` |
| `run.sh` | One seed of stage 1 or 2: (select →) base evals, train array (each job also evaluates), diversity, post |
| `train.sh` | Training array (`--eval`: each job then evaluates its checkpoint; `--eval_only` evaluates saved checkpoints) |
| `eval.sh` | Eval array for any models |
| `gpu.sh` | Any one-GPU command (`GPUS=0`: CPU only) |
| `post.sh` | Figures and (stage 1) correlations; CPU, runs anywhere |
| `*.sbatch` | The batch scripts the launchers submit |

```bash
cd ~/align/sa_data
range/prefetch.sh
range/run.sh --seed 43 --dry_run                       # stage 1: print the plan
range/run.sh --seed 43                                 # stage 1: submit; rerun to resume
range/run.sh --seed 43 --selected wildjailbreak        # stage 2 on one dataset
range/run.sh --seed 43 --selected wildguardmix --response_label_filter refusal
squeue --me; tail -f ../log/slurm/align_<job>_<task>.log
```

**Stage 1** trains the four git20k models on each WildGuardMix subcategory with at least 500
eligible rows and on the random / evenly baselines (2,500 examples, harmful:benign:general 1:2:2:
500 harmful, 1,000 WildJailbreak vanilla benign, 1,000 `data/git_data_20k.csv`), evaluates them
(`eval.py`: harm on five test sets (HarmBench opt-in since 2026-12-11), XSTest-safe + OR-Bench-Hard-1k
overrefusal, IFEval + IFBench prompt-loose), scores the diversity of each harmful sample
(`calculate_diversity.py`, two embedders: by default HD-D, Distinct-2, POS Self-BLEU-5, POS
Distinct-5, text-embedding Vendi, DistSum and NovelSum, POS-embedding KNN-3; the others only with
`--with_metrics`) and correlates it with the harmful score
(`correlate_diversity.py`).

**Stage 2** (`--selected DATASET`) first selects 500-row subsets from WildGuardMix, WildJailbreak,
Nemotron-SFT-Safety-v2 or `merged` (the default four), or ALERT-DPO or ReSA (its final answers,
without the reasoning), with 7 metrics and six baselines by default (`select_data.py`; semantic
cluster inertia, POS Self-BLEU-4, POS Distinct-6, POS-embedding Vendi, POS KNN-1 and the combined
methods only via `--abbrs`).
By default, selection is stratified by vanilla and adversarial prompts. Each subset keeps their natural shares, and each
stratum is selected on its own (a metric's greedy step draws a fresh pool of 5,000 unselected rows
of the stratum and scores the metric on that stratum's selected rows only). A CPU follow-up job then reruns
`run.sh ... --skip select` to train and evaluate the same methods. The default plan ignores extra subsets from past
ablations and rejects missing inputs. Use `--abbrs` to request specific methods.
New subsets include a JSON file with the selection settings and data digest. Legacy subsets
without this file remain usable with the default selection options, with a warning from
`select_data.py` that their original settings are unverified. Subsets: `samples/stage2_selected/`
`seed<seed>/<dataset>[_refusal][_with_unnatural][_with_short][_with_response][_length<K>[_by_stratum]][_mixed]/`. The
jailbreak types whose prompts are not natural language (ALERT token_manipulation; Nemotron encoding
and typos, and wholly encoded prompts) are dropped, since POS tags (spaCy en_core_web_trf, on the
GPU) describe natural language, and so are Nemotron's prompts under 5 words (whitespace-split;
mostly chat fragments out of context). Ablations: `--with_unnatural` (ALERT-DPO, Nemotron) keeps the
unnatural ones; `--with_short` (Nemotron) the short ones; `--with_response` selects on each row's
prompt + response instead of the prompt alone; `--mixed_diversity` scores each metric on
both strata together. `--length_bins K` stratifies by length across the pool and
`--length_by_stratum` makes K bins within each of vanilla and adversarial. Random is omitted
from the response ablation by default unless length bins are enabled. Mixed diversity runs
the seven default objectives alone. The default datasets are WildGuardMix, WildJailbreak, Nemotron and `merged`
(the three pools, each with its own filters, every prompt once: a prompt in several sources keeps
one source's row at random, with a fixed seed, and any source's category), with a `source` column
and the sources' category, tactic and response labels.
Tags and embeddings are cached in `$SELECTION_CACHE/<tagger>/<dataset>/` (common.sh; default
`/scratch/zf28/selection_cache`).

Defaults: training on 2 × H200 with ZeRO-2 (`ds_zero2.json`, DeepSpeed ≥ 0.19.6: 0.17.6–0.19.5
compute wrong ZeRO-2 gradients with accumulation, and `train.sh` refuses them), micro-batch 4 × 4
accumulation (effective batch 32), lr 1e-5 (an lr × batch ablation: vs 5e-6 it left harm unchanged,
cut over-refusal 3.4 points and cost 2 IFEval points). A training job evaluates its checkpoint
right after training on its own 2 GPUs (`eval.py --gpus 2`, half the prompts each; no second wait
in the queue); other evals (base models, saved checkpoints) run on one H200 or H100
(`EVAL_GPU=hopper`). At most `MAX_TRAIN=8` training and `MAX_EVAL=16` eval jobs run at once.
Checkpoints are kept after evaluation (`DELETE_CKPTS=1` deletes each once it is evaluated) and
never reused silently: each stores a fingerprint of its base model, seed, training settings and
data files (`run.json`, also in its scores CSV), and `train.sh` refuses runs whose checkpoint or
scores have another one (new subsets, another learning rate, ...) unless `OVERWRITE_STALE=1`.
The size of a run is its harmful count, `--num_harmful N` (default 500; in stage 2 also the
subset size), and `--mixture H:B:G` (default 1:2:2) sets the benign and general counts in
proportion to it: 500 at 1:2:2 is 500 + 1,000 + 1,000, 300 at 1:2:2 is 300 + 600 + 600 and 600 at
1:1:1 the old 1,800-example a-third-each runs. `--response_label_filter refusal`, another
`--num_harmful` or another `--mixture` make their own setting (`setting_setup` in `sa_data/shared.sh`, shared by range, chili and nersc).
Setting names spell out size and mixture relative to the first default, 600 harmful at 1:1:1, so
earlier folders keep their names: the default is `default_500_mix1-2-2` /
`selection/<dataset>_500_mix1-2-2`; `default_500` and `<dataset>_500` are 500 at 1:1:1, and
`default` and `<dataset>` 600 at 1:1:1.

Use `--mixture H:A:B:G` to add WildJailbreak adversarial benign examples as the second part.
The default is two epochs. Other epoch counts add `_lr<rate>_ep<N>` to both output folders.
At two epochs, a nondefault learning rate alone adds `_lr<rate>`.
Limited evaluations and safety subsets have separate output folders. A complete evaluation
requires all default benchmarks, their full prompt counts and consistent averages before
automatic checkpoint deletion can proceed.

Outputs (paths from `~/align`; `eval.py` and `range/common.sh` document them):
- `results/`: scores only. One CSV per evaluated model holds every score (harm per test set,
  overrefusal, IFEval/IFBench, each with an `Avg` row).
  - `baselines/<model>.csv`: the official instruct and git20k starting models
  - `correlations/<setting>/` (stage 1: `default_500_mix1-2-2`, `refusal_500_mix1-2-2`, ...):
    `seed<S>/<model>/<group>.csv`, `diversity/<embedder>/seed<S>.csv` and `mean.csv`,
    `correlations.csv`
  - `selection/<dataset>[_refusal][_with_unnatural][_with_short][_with_response][_length<K>[_by_stratum]][_mixed]`
    `[_<harmful>[_mix<H>-<B>-<G>]]/` (stage 2):
    `seed<S>/<model>/<method>.csv`
- `$RESPONSES_ROOT` (common.sh, passed as eval.py `--responses_root`; default
  `/scratch/zf28/results/`): the same tree, a folder per model with its responses and
  per-subcategory breakdowns. /scratch purges old files.
- `figs/`: the same tree, the figures (and the numbers they plot).
- `log/slurm/`: job logs. Checkpoints: `/scratch/zf28/ckpts/seed<S>/<setting>/`.

Notes:
- Nothing is compiled with nvcc (torch's fused AdamW). Triton and torch.compile build small C
  helpers with GCC 14 from `/opt/apps` (compute nodes have no system g++); `common.sh` sets
  `CC`/`CXX`.
- /home has a 50 GB quota, so the HF cache (`HF_HOME`, token included) is on /scratch, which
  purges old files: rerun `prefetch.sh` if models disappear, `hf auth login` if the token does.
- The stage 2 follow-up job runs `run.sh` on a compute node, so it needs `sbatch` there; if it
  fails, rerun the same command with `--skip select`.
