#!/usr/bin/env bash
# Submit one seed of stage 1 or stage 2 on Perlmutter as dependent Slurm jobs. Returns once queued.
set -uo pipefail
NERSC=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$NERSC/common.sh"

usage() {
    cat <<'EOF'
Usage: nersc/run.sh [setting options] [--models MODEL...] [--abbrs GROUP...]
                    [--skip STAGE...] [--dry_run]

Stage 1 (default): train the git20k models on each WildGuardMix subcategory and the random /
evenly baselines, evaluate them, score the diversity of their training samples and correlate it
with the harmful score. Stage 2 (--selected DATASET): select subsets from DATASET with select_data.py's default
methods (with an ablation's options, its selection), then train and evaluate them.
  select     stage 2: select_data.py on a whole GPU node (it needs ~192 GB of memory;
             SELECT_TIME=1-00:00:00), then a CPU job that reruns this command with
             --skip select once the selection succeeds (training is planned from the subsets)
  base       eval.py on the git20k starting models and their official instruct models, into
             results/baselines/ (only those not evaluated yet; the figures' reference bars)
  train      training array, TRAIN_NGPUS x A100 (a whole node) per job, and an eval array,
             1 x A100 per job: task i starts when training task i succeeds (checkpoints are
             kept; DELETE_CKPTS=1 deletes each once evaluated)
  diversity  stage 1: calculate_diversity.py for this seed on 1 x A100 (it reads or draws
             the same sample files as training)
  post       one CPU job once the jobs above have ended (nersc/post.sh): plot_bars_overall.py
             for this seed and, in stage 1, correlate_diversity.py over every seed scored so far
--abbrs runs only these groups (stage 2: also select_data.py --methods, so it can add a
non-default method such as a length_matched_<metric> control).
--response_label_filter refusal keeps only harmful examples whose response is a refusal
(WildGuardMix); --num_harmful sets the harmful examples per run (default 500, the subset size in
stage 2) and --mixture sets harmful:benign:general weights (default 1:2:2, 500 + 1,000 + 1,000)
or harmful:adversarial_benign:benign:general weights (e.g. 2:1:3:4). Each
setting has its own folders: results/correlations/<setting>/ (stage 1) or
results/selection/<dataset>.../ (stage 2) for the scores, the same tree under
$SCRATCH/results for the responses and under figs/ for the figures, and
CKPT_ROOT/seed<seed>/<setting>/ (setting_setup in shared.sh). Rerunning resumes: training
skips jobs whose checkpoint or scores exist, and selection keeps the subsets already saved.
Watch: squeue --me
EOF
    setting_usage
}

args=("$@")
setting_defaults
models=() abbrs=() skip=() dry_run=0
while (( $# )); do
    setting_option "$@" && { shift "$taken"; continue; }
    case $1 in
        --models|--abbrs|--skip)
            list=${1#--}
            shift
            while (( $# )) && [[ $1 != --* ]]; do add_values "$list" "$1"; shift; done
            ;;
        --dry_run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done
skipped() { [[ " ${skip[*]} " == *" $1 "* ]]; }
setting_setup || exit 2
(( ${#models[@]} )) || models=(llama3.1_git20k mistral_git20k olmo2_git20k qwen2.5_git20k)
[[ -n $selected ]] && skip+=(diversity) || skip+=(select)

export JOB_IDS_FILE=$LOG_DIR/run_${STAMP}_jobs.txt
: > "$JOB_IDS_FILE" || exit 1
echo "===== $(date '+%F %T') seed $seed, $setting setting"
# submit_or_echo NAME COMMAND...: a one-GPU job (GPUS=0: CPU), or with --dry_run the command.
submit_or_echo() {
    local name=$1
    shift
    if (( dry_run )); then
        echo "would submit $name${DEPENDENCY:+ ($DEPENDENCY)}: $*"
    else
        NAME=$name "$NERSC/gpu.sh" "$@" || { echo "Submitting $name failed" >&2; exit 1; }
    fi
}
job_ids() { echo "Job IDs: $(paste -sd' ' "$JOB_IDS_FILE")  (cancel all: scancel \$(cat $JOB_IDS_FILE))"; }

if ! skipped select; then
    select_opts=(--dataset "$selected" --seed "$seed" --num_harmful "$harmful" --response_label_filter
                 "$response_label_filter" --threads 32 --num_proc 16 --cache_dir "$SELECTION_CACHE" "${selection_args[@]}")
    (( ${#abbrs[@]} )) && select_opts+=(--methods "${abbrs[@]}")
    GPUS=4 TIME=${SELECT_TIME:-1-00:00:00} submit_or_echo "select_${selected}_s$seed" \
        python select_data.py "${select_opts[@]}"
    deps=$(paste -sd: "$JOB_IDS_FILE") || exit 1
    (( dry_run )) || [[ -n $deps ]] || { echo "Missing selection job ID" >&2; exit 1; }
    # sbatch exports the environment, so the follow-up must not inherit these.
    DEPENDENCY=${deps:+afterok:$deps} GPUS=0 TIME=00:30:00 submit_or_echo "run_s$seed" \
        env -u DEPENDENCY -u GPUS -u NAME -u TIME bash "$NERSC/run.sh" "${args[@]}" --skip select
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
        echo "would submit: nersc/eval.sh ${missing[*]}"
    else
        "$NERSC/eval.sh" "${missing[@]}" || exit 1
    fi
fi

if ! skipped train; then
    train_opts=("${setting_args[@]}" --models "${models[@]}" --eval)
    (( ${#abbrs[@]} )) && train_opts+=(--abbrs "${abbrs[@]}")
    (( dry_run )) && train_opts+=(--dry_run)
    "$NERSC/train.sh" "${train_opts[@]}" || exit 1
fi

if ! skipped diversity; then
    submit_or_echo "diversity_s$seed" python calculate_diversity.py --seeds "$seed" \
        --num_harmful "$harmful" --response_label_filter "$response_label_filter" \
        --results_dir "$results" --cache_dir "$SELECTION_CACHE"
fi

if ! skipped post; then
    deps=$(paste -sd: "$JOB_IDS_FILE") || exit 1
    DEPENDENCY=${deps:+afterany:$deps} GPUS=0 TIME=02:00:00 submit_or_echo "post_s$seed" bash \
        "$NERSC/post.sh" "${setting_args[@]}" --models "${models[@]}"
fi
job_ids
