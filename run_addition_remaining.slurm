#!/bin/bash
#SBATCH --job-name=addition_remain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|h200"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=1-3
#SBATCH --output=addition_remain_%A_%a.log

set -eo pipefail

cd "$SLURM_SUBMIT_DIR"

export SEEDS="$SLURM_ARRAY_TASK_ID"
export TEST_PAIR_MODE=all
export INVARIANCE_SIZE=400
export RECIPIENT=1
export C_DIM=128
export T_DIM=128
export C_EPOCHS=20
export T_EPOCHS=20
export RESULT_ROOT=runs_addition_controlled_c128_t128_fixed

if [ "$SEEDS" = "1" ]; then
    METHODS="22" STAGE=all bash run_addition_selected_all.sh
    METHODS="standard 02 20" STAGE=eval bash run_addition_selected_all.sh
else
    METHODS="standard 02 20 22" STAGE=all bash run_addition_selected_all.sh
fi
