# The launchers' cluster-independent part, sourced by range/, chili/ and nersc/common.sh: the
# options that name a setting, parsed the same way by every run.sh, train.sh and post.sh
# (setting_defaults, setting_option, setting_usage), the setting's folders (setting_setup;
# helper.Selection and helper.setting_suffix name the same folders in Python) and small helpers.
# A new stage-2 ablation: its variable in setting_defaults, its option in setting_option and
# setting_usage, its folder part and option in setting_setup, and its field in helper.Selection.

DEFAULT_LEARNING_RATE=1e-5  # another LEARNING_RATE is its own setting (_lr<rate>)

# add_values ARRAY VALUE...: appends comma- or space-separated values to the named array.
add_values() {
    local -n target=$1
    local value
    local -a parts
    shift
    for value; do
        IFS=, read -ra parts <<< "$value"
        target+=("${parts[@]}")
    done
}

# gcd A B: greatest common divisor of two positive integers.
gcd() {
    local a=$1 b=$2 t
    while (( b )); do t=$((a % b)) a=$b b=$t; done
    echo "$a"
}

# setting_defaults: the setting options' defaults; call it before parsing them.
setting_defaults() {
    seed=43 epochs=2 response_label_filter=safe num_harmful="" mixture="" selected=""
    with_unnatural=0 with_short=0 with_response=0 length_bins=0 length_by_stratum=0 mixed=0
}

# setting_option ARG...: when $1 is a setting option (setting_usage), sets its variable (from its
# value) and taken to the number of arguments it used; returns 1 for any other argument:
#   while (( $# )); do
#       setting_option "$@" && { shift "$taken"; continue; }
#       case $1 in ...
setting_option() {
    case $1 in
        --seed|--epochs|--num_harmful|--mixture|--response_label_filter|--selected|--length_bins)
            (( $# >= 2 )) || { echo "$1 needs a value" >&2; exit 2; }
            printf -v "${1#--}" '%s' "$2"; taken=2 ;;
        --with_unnatural|--with_short|--with_response|--length_by_stratum)
            printf -v "${1#--}" 1; taken=1 ;;
        --mixed_diversity) mixed=1; taken=1 ;;
        *) return 1 ;;
    esac
}

# setting_usage: the setting options, for the scripts' usage texts.
setting_usage() {
    cat <<'EOF'

Setting options (the same in run.sh, train.sh and post.sh; each setting has its own folders):
  --seed SEED            Run seed (default: 43)
  --epochs N             Training epochs (default: 2; other runs use _lr<rate>_ep<N>)
  --num_harmful N        Harmful examples per run (default: 500; stage 2: the subset size)
  --mixture H:B:G        harmful:benign:general weights; benign and general follow the harmful
                         count (default: 1:2:2, 500 + 1,000 + 1,000)
            H:A:B:G      Include adversarial benign examples as the second weight (e.g. 2:1:3:4)
  --response_label_filter safe|refusal
                         Responses of the harmful examples (default: safe; refusal: also
                         labeled a refusal, WildGuardMix only)
  --selected DATASET     Stage 2: the subsets select_data.py selects from DATASET:
                         wildguardmix, wildjailbreak, nemotron or merged (the defaults; merged:
                         the first three, each prompt once), alert_dpo or resa
Stage 2's ablations (with --selected; select_data.py's options of the same names):
  --with_unnatural       Keep the jailbreak types whose prompts are not natural language
                         (alert_dpo, nemotron; dropped by default)
  --with_short           Keep Nemotron's prompts under 5 words (dropped by default)
  --with_response        Select on each row's prompt + response instead of the prompt alone
  --length_bins K        Strata: K prompt-length bins of the whole pool instead of vanilla /
                         adversarial
  --length_by_stratum    With --length_bins: K bins within each of vanilla and adversarial
  --mixed_diversity      Score each metric on both strata together (metrics and combined only)
EOF
}

# Options after train.sh -- take precedence. Include them in the output paths too.
training_overrides() {
    while (( $# )); do
        case $1 in
            --epochs) epochs=${2:-}; (( $# > 1 )) && shift ;;
            --epochs=*) epochs=${1#*=} ;;
            --learning_rate) LEARNING_RATE=${2:-}; (( $# > 1 )) && shift ;;
            --learning_rate=*) LEARNING_RATE=${1#*=} ;;
        esac
        shift
    done
}

# setting_setup: from the setting options' variables (setting_defaults), sets the folders of a
# setting and the options that name it. Returns 2 on a bad option.
#   setting    default or refusal (stage 2:
#              selected_<dataset>[_refusal][_with_unnatural][_with_short][_with_response]
#              [_length<K>[_by_stratum]][_mixed]),
#              then _<harmful count> and _mix<H>-<B>-<G> (helper.setting_suffix), named relative
#              to the first default, 600 harmful at 1:1:1, so earlier folders keep their names:
#              none at 600 and 1:1:1, _<harmful> alone at 1:1:1 (default_500), both otherwise
#              (the default: default_500_mix1-2-2, selected_resa_500_mix1-2-2); then
#              _lr<LEARNING_RATE> for another learning rate (selected_resa_500_mix1-2-2_lr5e-6)
#   harmful    harmful examples per run (num_harmful); mixture is reduced to lowest terms
#   results    the setting's scores folder: results/correlations/<setting> (stage 1, with the
#              diversity scores in diversity/) or results/selection/<setting without selected_>
#   ckpt_dir   CKPT_ROOT/seed<seed>/<setting>
#   selection_args  the ablation options set (select_data.py's)
#   data_args       data options shared by train_jobs.py and align.py
#   setting_args    every setting option for train.sh and post.sh
setting_setup() {
    if [[ ! $seed =~ ^[0-9]+$ ]] || (( 10#$seed > 4294967295 )); then
        echo "--seed must be an integer in [0, 4294967295]" >&2
        return 2
    fi
    seed=$((10#$seed))
    if [[ ! $epochs =~ ^[0-9]+$ ]] || (( 10#$epochs < 1 )); then
        echo "--epochs must be a positive integer" >&2
        return 2
    fi
    epochs=$((10#$epochs))
    if [[ $response_label_filter == refusal && -n $selected && $selected != wildguardmix ]]; then
        echo "--response_label_filter refusal requires wildguardmix" >&2
        return 2
    fi
    case $response_label_filter in
        safe) setting="" ;;
        refusal) setting=refusal ;;
        *) echo "--response_label_filter is safe or refusal, not $response_label_filter" >&2; return 2 ;;
    esac
    if [[ ! ${length_bins:-0} =~ ^[0-9]+$ ]]; then
        echo "--length_bins is a positive integer, not $length_bins" >&2
        return 2
    fi
    length_bins=$((10#${length_bins:-0}))
    if (( ${length_by_stratum:-0} && ! length_bins )); then
        echo "--length_by_stratum needs --length_bins" >&2
        return 2
    fi
    selection_args=()
    (( ${mixed:-0} )) && selection_args+=(--mixed_diversity)
    (( ${with_unnatural:-0} )) && selection_args+=(--with_unnatural)
    (( ${with_short:-0} )) && selection_args+=(--with_short)
    (( ${with_response:-0} )) && selection_args+=(--with_response)
    (( length_bins )) && selection_args+=(--length_bins "$length_bins")
    (( ${length_by_stratum:-0} )) && selection_args+=(--length_by_stratum)
    if [[ -n ${selected:-} ]]; then
        setting=selected_$selected${setting:+_$setting}
        if (( ${with_unnatural:-0} )); then
            [[ $selected == alert_dpo || $selected == nemotron ]] ||
                { echo "--with_unnatural applies to alert_dpo and nemotron" >&2; return 2; }
            setting+=_with_unnatural
        fi
        if (( ${with_short:-0} )); then
            [[ $selected == nemotron ]] ||
                { echo "--with_short applies to nemotron" >&2; return 2; }
            setting+=_with_short
        fi
        (( ${with_response:-0} )) && setting+=_with_response
        (( length_bins )) && setting+=_length$length_bins
        (( ${length_by_stratum:-0} )) && setting+=_by_stratum
        (( ${mixed:-0} )) && setting+=_mixed
    elif (( ${#selection_args[@]} )); then
        echo "${selection_args[*]}: stage 2's ablations need --selected" >&2
        return 2
    else
        setting=${setting:-default}
    fi
    num_harmful=${num_harmful:-500} mixture=${mixture:-1:2:2}
    if [[ ! $num_harmful =~ ^[0-9]+$ ]] || (( 10#$num_harmful < 1 )); then
        echo "--num_harmful is a positive integer, not $num_harmful" >&2
        return 2
    fi
    harmful=$((10#$num_harmful)) num_harmful=$((10#$num_harmful))
    # A zero weight fails the first test; the second (last, so BASH_REMATCH is its) parses H:B:G
    # or H:A:B:G (A: WildJailbreak adversarial_benign examples, helper.MIXTURE_PARTS).
    if [[ $mixture =~ (^|:)0*(:|$) ]] ||
            [[ ! $mixture =~ ^([0-9]+):([0-9]+):([0-9]+)(:([0-9]+))?$ ]]; then
        echo "--mixture is harmful:benign:general or harmful:adversarial_benign:benign:general," \
             "positive integers such as 1:2:2 or 2:1:3:4, not $mixture" >&2
        return 2
    fi
    local h=$((10#${BASH_REMATCH[1]})) b=$((10#${BASH_REMATCH[2]})) g=$((10#${BASH_REMATCH[3]})) a="" d
    if [[ -n ${BASH_REMATCH[4]} ]]; then
        a=$b b=$g g=$((10#${BASH_REMATCH[5]}))
    fi
    d=$(gcd "$(gcd "$h" "$b")" "$g")
    if [[ -n $a ]]; then
        d=$(gcd "$d" "$a")
        a=$((a / d))
    fi
    h=$((h / d)) b=$((b / d)) g=$((g / d))
    mixture=$h${a:+:$a}:$b:$g
    [[ $harmful == 600 && $mixture == 1:1:1 ]] || setting+=_$harmful
    [[ $mixture == 1:1:1 ]] || setting+=_mix${mixture//:/-}
    # Another learning rate never shares folders (or the stale-run guard) with the default's runs.
    local rate=${LEARNING_RATE-$DEFAULT_LEARNING_RATE}
    if [[ ! $rate =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]]; then
        echo "Invalid learning rate: $rate" >&2
        return 2
    fi
    [[ $rate == "$DEFAULT_LEARNING_RATE" && $epochs == 2 ]] || setting+=_lr$rate
    [[ $epochs == 2 ]] || setting+=_ep$epochs
    results=$ROOT/results/correlations/$setting
    [[ -n ${selected:-} ]] && results=$ROOT/results/selection/${setting#selected_}
    ckpt_dir=$CKPT_ROOT/seed$seed/$setting
    data_args=(--seed "$seed" --num_harmful "$harmful" --mixture "$mixture"
                  --response_label_filter "$response_label_filter")
    [[ -n ${selected:-} ]] && data_args+=(--selected "$selected" "${selection_args[@]}")
    setting_args=(--epochs "$epochs" "${data_args[@]}")
    return 0
}

# Keep baseline checks identical to the training planner's, including benchmark coverage.
evaluated() {
    [[ -f $1 ]] && python "$SA_DIR/score_status.py" "$1"
}

# check_zero2 DS_CONFIG: fail if DS_CONFIG is ZeRO-2 on DeepSpeed 0.17.6 to 0.19.5 (issues #7718,
# #8224: wrong gradients with gradient accumulation; 8B checkpoints came out bit-identical to base).
check_zero2() {
    local bad_zero2
    bad_zero2=$(python - "$1" <<'EOF'
import json, sys
from importlib.metadata import version
from packaging.version import Version
stage = json.load(open(sys.argv[1])).get("zero_optimization", {}).get("stage")
deepspeed = Version(version("deepspeed"))
if stage == 2 and Version("0.17.6") <= deepspeed < Version("0.19.6"):
    print(deepspeed)
EOF
    ) || return 2
    if [[ -n $bad_zero2 ]]; then
        echo "DeepSpeed $bad_zero2 computes wrong ZeRO-2 gradients with gradient accumulation" \
             "(0.17.6 to 0.19.5); use DeepSpeed >= 0.19.6 (requirements.txt)." >&2
        return 2
    fi
}
