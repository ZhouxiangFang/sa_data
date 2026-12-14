#!/usr/bin/env bash
#SBATCH --job-name=align
#SBATCH --nodes=1
#SBATCH --ntasks=1
# One align.py job of a training array (range/train.sh submits it):
#   train.sbatch JOBS_TSV OUTPUT_DIR EVAL_DIR DELETE [align.py options]
# Task i trains line i+1 of JOBS_TSV (train_jobs.py output: model, group, checkpoint, status)
# with DeepSpeed on every GPU of the allocation. Unless EVAL_DIR is -, it then evaluates the
# checkpoint on the same GPUs (eval.py --gpus, scores in EVAL_DIR), so the evaluation does not
# queue again for a GPU; DELETE=1 deletes the checkpoint once its evaluation succeeds.
set -uo pipefail
source "${RANGE_DIR:?submit with range/train.sh}/common.sh"
python -c 'import deepspeed, torch, transformers; print("DeepSpeed", deepspeed.__version__, "torch",
    torch.__version__, "transformers", transformers.__version__, "from", deepspeed.__file__)' 2>&1 | grep '^DeepSpeed'

jobs_tsv=$1 output_dir=$2 eval_dir=$3 delete=$4
shift 4
IFS=$'\t' read -r model abbr checkpoint _ < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$jobs_tsv")
[[ -n ${checkpoint:-} ]] || { echo "No line $((SLURM_ARRAY_TASK_ID + 1)) in $jobs_tsv" >&2; exit 2; }
echo "$(date '+%F %T') $(basename "$checkpoint") on $(hostname), GPUs ${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader

# With no --include/--num_gpus, the launcher uses exactly the GPUs Slurm assigned
# (CUDA_VISIBLE_DEVICES). The port depends on the job, as jobs share nodes, and stays below
# the ephemeral range (32768+): 29500 + job % 10000 reached it, and a client socket already
# on the port failed task 112 of array 383741 (EADDRINUSE, 2026-11-06). Ports in use are skipped.
# A failed attempt may have left part of the checkpoint; the planner said it is incomplete.
master_port=$((29500 + SLURM_JOB_ID % 2000))
while ss -Htan "sport = :$master_port" | grep -q .; do
    master_port=$((29500 + (master_port - 29500 + 1) % 3000))
done
mem_log=$(mktemp)
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits -l 15 \
    > "$mem_log" 2>/dev/null &
sampler=$!
deepspeed --master_port="$master_port" "$SA_DIR/align.py" \
    --model "$model" --abbr "$abbr" \
    --output_dir "$output_dir" --overwrite_output_dir "$@"
status=$?
kill "$sampler" 2>/dev/null
awk -F', ' '$2 > peak[$1] { peak[$1] = $2; total[$1] = $3 }
            END { for (g in peak) printf "Peak memory on GPU %s: %d of %d MiB\n", g, peak[g], total[g] }' "$mem_log"
rm -f -- "$mem_log"
if (( status == 0 )) && [[ $eval_dir != - ]]; then
    IFS=, read -ra gpus <<< "${CUDA_VISIBLE_DEVICES:-0}"
    echo "$(date '+%F %T') eval $(basename "$checkpoint") on ${#gpus[@]} GPU(s)"
    python "$SA_DIR/eval.py" --model "$checkpoint" --output_dir "$eval_dir" \
        --responses_root "$RESPONSES_ROOT" --gpus "${#gpus[@]}" --require_complete
    status=$?
    if (( status == 0 && delete )) && [[ -d $checkpoint && ! -L $checkpoint
                                         && -f $checkpoint/config.json
                                         && $(basename "$checkpoint") =~ _seed[0-9]+$ ]]; then
        rm -rf -- "$checkpoint" && echo "Deleted $checkpoint"
    fi
fi
echo "$(date '+%F %T') exit $status"
exit "$status"
