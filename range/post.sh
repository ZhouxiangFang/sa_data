#!/usr/bin/env bash
# The CPU stage of a run (range/run.sh submits it after the GPU jobs; it also runs anywhere):
#   range/post.sh [--seed SEED] [--num_harmful N] [--mixture H:B:G]
#                 [--response_label_filter safe|refusal]
#                 [--selected DATASET [--with_unnatural] [--with_short] [--with_response]
#                  [--length_bins K [--length_by_stratum]]
#                  [--mixed_diversity]]
# plot_bars_overall.py for the seed's runs, then (stage 1) correlate_diversity.py over every
# seed scored.
set -uo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

seed=43 response_label_filter=safe num_harmful="" mixture="" selected="" mixed=0 with_unnatural=0
with_short=0 with_response=0 length_bins=0 length_by_stratum=0
while (( $# )); do
    case $1 in
        --seed|--response_label_filter|--num_harmful|--mixture|--selected|--length_bins)
            (( $# >= 2 )) || { echo "$1 needs a value" >&2; exit 2; }
            printf -v "${1#--}" '%s' "$2"; shift 2 ;;
        --mixed_diversity) mixed=1; shift ;;
        --with_unnatural) with_unnatural=1; shift ;;
        --with_short) with_short=1; shift ;;
        --with_response) with_response=1; shift ;;
        --length_by_stratum) length_by_stratum=1; shift ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done
setting_setup || exit 2
cd -- "$SA_DIR" || exit
status=0
python plot_bars_overall.py --results_dir "$results" --seeds "$seed" || status=1
[[ -n $selected ]] && exit "$status"
python correlate_diversity.py --results_dir "$results" || status=1
exit "$status"
