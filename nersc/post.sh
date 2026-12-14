#!/usr/bin/env bash
# The CPU stage of a run (nersc/run.sh submits it after the GPU jobs; it also runs anywhere):
#   nersc/post.sh [setting options] (shared.sh's setting_usage)
# plot_bars_overall.py for the seed's runs, then (stage 1) correlate_diversity.py over every
# seed scored.
set -uo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

setting_defaults
model_args=()
while (( $# )); do
    setting_option "$@" && { shift "$taken"; continue; }
    if [[ $1 == --models ]]; then
        shift
        model_args=(--models)
        while (( $# )) && [[ $1 != --* ]]; do add_values model_args "$1"; shift; done
        continue
    fi
    echo "Unknown option: $1" >&2
    exit 2
done
setting_setup || exit 2
cd -- "$SA_DIR" || exit
status=0
python plot_bars_overall.py --results_dir "$results" --seeds "$seed" "${model_args[@]}" || status=1
[[ -n $selected ]] && exit "$status"
python correlate_diversity.py --results_dir "$results" "${model_args[@]}" || status=1
exit "$status"
