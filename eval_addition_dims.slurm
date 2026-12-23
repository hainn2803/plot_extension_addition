#!/bin/bash
#SBATCH --job-name=addition_dim_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|h200"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=32,64,256
#SBATCH --output=addition_dim_eval_%A_%a.log

set -eo pipefail

cd "$SLURM_SUBMIT_DIR"

DIM="$SLURM_ARRAY_TASK_ID"

export SEEDS="0"
export METHODS="standard 02 20 22"
export STAGE=eval
export TEST_PAIR_MODE=all
export INVARIANCE_SIZE=400
export RECIPIENT=1

export C_DIM="$DIM"
export T_DIM="$DIM"
export RESULT_ROOT="runs_addition_controlled_c${DIM}_t${DIM}_fixed"

bash run_addition_selected_all.sh
