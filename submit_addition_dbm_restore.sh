#!/usr/bin/env bash
# Check every requested run before submitting one independent GPU job per lambda and basis.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    echo 'Usage: bash submit_addition_dbm_restore.sh [0.1|1|5|10|all] [native|pca|sae|all]' >&2
    exit 2
}
if (( $# > 2 )); then usage; fi
case ${1-all} in
    all) lambdas=(0.1 1 5 10) ;;
    0.1|1|5|10|1.0|5.0|10.0) lambdas=("${1%.0}") ;;
    *) usage ;;
esac
case ${2-all} in
    all) bases=(native pca sae) ;;
    native|pca|sae) bases=("$2") ;;
    *) usage ;;
esac
for lam in "${lambdas[@]}"; do
    for basis in "${bases[@]}"; do
        python3 addition_eval_dbm_restore.py --check --lambda "$lam" --basis "$basis" --seed 0
    done
done
for lam in "${lambdas[@]}"; do
    for basis in "${bases[@]}"; do
        echo "[Restore] DBM lambda=$lam basis=$basis seed=0"
        sbatch --job-name="restore_dbm_${basis}_${lam}" eval_addition_dbm_restore.slurm "$lam" "$basis"
    done
done
