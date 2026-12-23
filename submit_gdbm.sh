#!/usr/bin/env bash
# Submit independent Addition GDBM runs. Each worker trains then evaluates.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    echo 'Usage: bash submit_gdbm.sh [0|1|both] [1|2|both] [native|hybrid|pca] [extra Python options]' >&2
    exit 2
}

opts=(0 1 native)
for i in 0 1 2; do
    if (( $# == 0 )) || [[ $1 == -* ]]; then break; fi
    opts[i]=$1
    shift
done
if (( $# )) && [[ $1 != --* ]]; then usage; fi
case "${opts[0]}" in
    0|1) seeds=("${opts[0]}") ;;
    both) seeds=(0 1) ;;
    *) usage ;;
esac
case "${opts[1]}" in
    1|2) coefs=("${opts[1]}") ;;
    both) coefs=(1 2) ;;
    *) usage ;;
esac
basis=${opts[2]}
case "$basis" in native|hybrid|pca) ;; *) usage ;; esac

# Two seeds share the DBM calibration grid unless a selection was requested.
selection=()
if (( ${#seeds[@]} == 2 )); then selection=(--selection-seeds 0 1); fi
for arg in "$@"; do
    case "${arg%%=*}" in
        --selection|--selection-seeds) selection=() ;;
        --variant|--seed|--coef|--feature-basis|--epochs|--check|--help|-h|--)
            echo "Option controlled by the launcher: $arg" >&2
            usage ;;
    esac
done

# Check every input first so a missing checkpoint cannot trigger a partial sweep.
for action in check submit; do
    for seed in "${seeds[@]}"; do
        for coef in "${coefs[@]}"; do
            for variant in gdbm_r gdbm_o; do
                args=(--variant "$variant" --seed "$seed" --coef "$coef" --feature-basis "$basis"
                      --epochs 20 "${selection[@]}" "$@")
                if [[ $action == check ]]; then
                    python3 addition_gdbm.py "${args[@]}" --check
                else
                    sbatch --job-name="add_${variant}_w${coef}_s${seed}_${basis}" run_gdbm.slurm "${args[@]}"
                fi
            done
        done
    done
done
