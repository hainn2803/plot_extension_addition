#!/usr/bin/env bash
# One independent GPU job per (lambda, basis) on the 27 Addition SDAS pairs.
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    echo 'Usage: bash submit_addition_dbm_lambda.sh [0.1|1|5|10|all] [native|pca|sae|all]' >&2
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
        echo "Addition DBM lambda=$lam basis=$basis seed=0"
        sbatch "dbm_lambda/${basis}_lambda_${lam}.sbatch"
    done
done
