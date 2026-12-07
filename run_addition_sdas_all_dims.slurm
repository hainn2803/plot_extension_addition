#!/bin/bash
#SBATCH --job-name=add_sdas_all
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|h200"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=32,64,256
#SBATCH --output=logs/add_sdas_d%A_%a.out
#SBATCH --error=logs/add_sdas_d%A_%a.err

set -e

module load anaconda/2025.06.0
eval "$(conda shell.bash hook)"
conda activate ~/workspace/condaenv/MCQA

cd "$SLURM_SUBMIT_DIR"

DIM=$SLURM_ARRAY_TASK_ID
RESULT_ROOT="runs_addition_controlled_c${DIM}_t${DIM}_fixed"
DATA_DIR="addition_controlled_data"
CACHE_DIR="addition_filtered_cache_dim${DIM}"

for SEED in 0 1 2 3
do
    echo "===== DIM $DIM | SEED $SEED ====="

    python -u addition_train_all_layers_standard.py \
        --result-dir "$RESULT_ROOT/sdas_seed_${SEED}" \
        --data-dir "$DATA_DIR" \
        --cache-dir "$CACHE_DIR" \
        --variables T,C \
        --layers all \
        --c-dim "$DIM" \
        --t-dim "$DIM" \
        --c-epochs 20 \
        --t-epochs 20 \
        --seed "$SEED"
done
