#!/bin/bash
# One independent GPU job per method/dimension, seed 0.
set -euo pipefail
cd "$(dirname "$0")"
for dim in 32 64 128 256; do
    for method in SDAS GDAS-R GDAS-O; do
        echo "[Restore] $method d=$dim seed=0"
        sbatch --job-name="restore_${method}_d${dim}" eval_addition_restore.slurm "$method" "$dim"
    done
done
