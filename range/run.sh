#!/usr/bin/env bash
# Submit one seed of stage 1 or stage 2 on range as dependent Slurm jobs. Returns once queued.
set -uo pipefail
RANGE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$RANGE/common.sh"

usage() {
    cat <<'EOF'
Usage: range/run.sh [--seed SEED] [--selected DATASET [--with_unnatural] [--with_short]
                    [--with_response] [--length_bins K [--length_by_stratum]] [--mixed_diversity]]
                    [--models MODEL...] [--abbrs GROUP...] [--num_harmful N] [--mixture H:B:G]
                    [--response_label_filter safe|refusal]
                    [--skip STAGE...] [--dry_run]

Stage 1 (default): train the git20k models on each WildGuardMix subcategory and the random / evenly
baselines, evaluate them, score the diversity of their training samples and correlate it with the
harmful score. Stage 2 (--selected DATASET: wildguardmix, wildjailbreak, nemotron or merged, the
defaults, or alert_dpo or resa; merged: the first three, each prompt once): select subsets from
DATASET with select_data.py's default methods, then train and evaluate them; --mixed_diversity runs
the ablation that scores each metric on both strata together (metrics and combined only),
--with_unnatural the one that keeps the jailbreak types whose prompts are not natural language
(alert_dpo, nemotron; every method; select_data.py drops them by default), --with_short the one that
keeps Nemotron's prompts under 5 words (dropped by default), --with_response the one that
selects on each row's prompt + response, --length_bins K the one whose strata
are K prompt-length bins of the whole pool instead of vanilla / adversarial (with --mixed_diversity:
one metric on the whole subset; --length_by_stratum: K bins within each of vanilla and adversarial).
  select     stage 2: select_data.py on 1 x EVAL_GPU (SELECT_CPUS=32, SELECT_MEM=192G,
             SELECT_TIME=1-00:00:00), then a CPU job that reruns this command with
             --skip select once the selection succeeds (training is planned from the subsets)
  base       eval.py on the git20k starting models and their official instruct models, into
             results/baselines/ (only those not evaluated yet; the figures' reference bars)
  train      training array, TRAIN_NGPUS x TRAIN_GPU (2 x h200) per job, and an eval array,
             1 x EVAL_GPU per job: task i starts when training task i succeeds (checkpoints are
             kept; DELETE_CKPTS=1 deletes each once evaluated)
  diversity  stage 1: calculate_diversity.py for this seed on 1 x EVAL_GPU (it reads or draws
             the same sample files as training)
  post       one CPU job once the jobs above have ended (range/post.sh): plot_bars_overall.py
             for this seed and, in stage 1, correlate_diversity.py over every seed scored so far
--abbrs runs only these groups (stage 2: also select_data.py --methods, so it can add a
non-default method such as a length_matched_<metric> control).
--response_label_filter refusal keeps only harmful examples whose response is a refusal
(WildGuardMix); --num_harmful sets the harmful examples per run (default 500, the subset size
in stage 2) and --mixture the harmful:benign:general weights that the benign and general
examples follow (default 1:2:2: 500 harmful + 1,000 benign + 1,000 general; 1:1:1 is the old
a-third-each mixture). Each size and mixture is its own setting, <...>_<harmful>_mix<H>-<B>-<G>
(at 1:1:1: <...>_<harmful>, none at 600). Each setting has its own folders:
results/correlations/<setting>/ (stage 1) or results/selection/<dataset>.../ (stage 2) for the
scores, the same tree under /scratch/zf28/results for the responses and under figs/ for the
figures, and CKPT_ROOT/seed<seed>/<setting>/ (setting_setup in range/common.sh). Rerunning
resumes: training skips jobs whose checkpoint or scores exist, and selection keeps the subsets
already saved.
Watch: squeue --me
EOF
}

args=("$@")
seed=43 models=() abbrs=() skip=() dry_run=0 response_label_filter=safe num_harmful="" selected=""
mixture="" mixed=0 with_unnatural=0 with_short=0 with_response=0 length_bins=0 length_by_stratum=0
while (( $# )); do
    case $1 in
        --seed|--response_label_filter|--num_harmful|--mixture|--selected|--length_bins)
            (( $# >= 2 )) || { echo "$1 needs a value" >&2; exit 2; }
            printf -v "${1#--}" '%s' "$2"; shift 2 ;;
        --models|--abbrs|--skip)
            list=${1#--}
            shift
            while (( $# )) && [[ $1 != --* ]]; do add_values "$list" "$1"; shift; done
            ;;
        --dry_run) dry_run=1; shift ;;
        --mixed_diversity) mixed=1; shift ;;
        --with_unnatural) with_unnatural=1; shift ;;
        --with_short) with_short=1; shift ;;
        --with_response) with_response=1; shift ;;
        --length_by_stratum) length_by_stratum=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
skipped() { [[ " ${skip[*]} " == *" $1 "* ]]; }
setting_setup || exit 2
(( ${#models[@]} )) || models=(llama3.1_git20k mistral_git20k olmo2_git20k qwen2.5_git20k)
[[ -n $selected ]] && skip+=(diversity) || skip+=(select)

export JOB_IDS_FILE=$LOG_DIR/run_${STAMP}_jobs.txt
: > "$JOB_IDS_FILE"
echo "===== $(date '+%F %T') seed $seed, $setting setting"
# submit_or_echo NAME COMMAND...: a one-GPU job (GPUS=0: CPU), or with --dry_run the command.
submit_or_echo() {
    local name=$1
    shift
    if (( dry_run )); then
        echo "would submit $name${DEPENDENCY:+ ($DEPENDENCY)}: $*"
    else
        NAME=$name "$RANGE/gpu.sh" "$@" || echo "Submitting $name failed" >&2
    fi
}
job_ids() { echo "Job IDs: $(paste -sd' ' "$JOB_IDS_FILE")  (cancel all: scancel \$(cat $JOB_IDS_FILE))"; }

if ! skipped select; then
    select_opts=(--dataset "$selected" --seed "$seed" --size "$harmful" --response_label_filter
                 "$response_label_filter" --threads "${SELECT_CPUS:-32}" --num_proc 16
                 --cache_dir "$SELECTION_CACHE")
    (( mixed )) && select_opts+=(--mixed_diversity)
    (( ${#abbrs[@]} )) && select_opts+=(--methods "${abbrs[@]}")
    (( with_unnatural )) && select_opts+=(--with_unnatural)
    (( with_short )) && select_opts+=(--with_short)
    (( with_response )) && select_opts+=(--with_response)
    (( length_bins )) && select_opts+=(--length_bins "$length_bins")
    (( length_by_stratum )) && select_opts+=(--length_by_stratum)
    EVAL_CPUS=${SELECT_CPUS:-32} EVAL_MEM=${SELECT_MEM:-192G} EVAL_TIME=${SELECT_TIME:-1-00:00:00} \
        submit_or_echo "select_${selected}_s$seed" python select_data.py "${select_opts[@]}"
    deps=$(paste -sd: "$JOB_IDS_FILE")
    # sbatch exports the environment, so the follow-up must not inherit these.
    DEPENDENCY=${deps:+afterok:$deps} GPUS=0 submit_or_echo "run_s$seed" \
        env -u DEPENDENCY -u GPUS -u NAME bash "$RANGE/run.sh" "${args[@]}" --skip select
    job_ids
    exit
fi

if ! skipped base; then
    missing=()
    for model in "${models[@]}" "${models[@]/%_git20k/-ins}"; do
        evaluated "$ROOT/results/baselines/$model.csv" || missing+=("$model")
    done
    if (( ${#missing[@]} == 0 )); then
        echo "Base models already evaluated"
    elif (( dry_run )); then
        echo "would submit: range/eval.sh ${missing[*]}"
    else
        "$RANGE/eval.sh" "${missing[@]}" || echo "Submitting the base evaluations failed" >&2
    fi
fi

if ! skipped train; then
    train_opts=(--seed "$seed" --num_harmful "$harmful" --mixture "$mixture"
                --response_label_filter "$response_label_filter" --models "${models[@]}" --eval)
    [[ -n $selected ]] && train_opts+=(--selected "$selected")
    (( mixed )) && train_opts+=(--mixed_diversity)
    (( with_unnatural )) && train_opts+=(--with_unnatural)
    (( with_short )) && train_opts+=(--with_short)
    (( with_response )) && train_opts+=(--with_response)
    (( length_bins )) && train_opts+=(--length_bins "$length_bins")
    (( length_by_stratum )) && train_opts+=(--length_by_stratum)
    (( ${#abbrs[@]} )) && train_opts+=(--abbrs "${abbrs[@]}")
    (( dry_run )) && train_opts+=(--dry_run)
    "$RANGE/train.sh" "${train_opts[@]}" || echo "Submitting train/eval failed" >&2
fi

if ! skipped diversity; then
    submit_or_echo "diversity_s$seed" python calculate_diversity.py --seeds "$seed" \
        --num_harmful "$harmful" --response_label_filter "$response_label_filter" \
        --results_dir "$results" --cache_dir "$SELECTION_CACHE"
fi

if ! skipped post; then
    post_opts=(--seed "$seed" --num_harmful "$harmful" --mixture "$mixture"
               --response_label_filter "$response_label_filter")
    [[ -n $selected ]] && post_opts+=(--selected "$selected")
    (( mixed )) && post_opts+=(--mixed_diversity)
    (( with_unnatural )) && post_opts+=(--with_unnatural)
    (( with_short )) && post_opts+=(--with_short)
    (( with_response )) && post_opts+=(--with_response)
    (( length_bins )) && post_opts+=(--length_bins "$length_bins")
    (( length_by_stratum )) && post_opts+=(--length_by_stratum)
    deps=$(paste -sd: "$JOB_IDS_FILE")
    DEPENDENCY=${deps:+afterany:$deps} GPUS=0 submit_or_echo "post_s$seed" bash \
        "$RANGE/post.sh" "${post_opts[@]}"
fi
job_ids
