#!/bin/bash -l
#SBATCH --job-name=addition_dim
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|a100"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -eo pipefail

module load anaconda/2025.06.0
eval "$(conda shell.bash hook)"
conda activate ~/workspace/condaenv/MCQA

cd ~/workspace/plot_extension_addition

DIM=${1:?Specify dimension}

export PYTHONUNBUFFERED=1
export SEEDS="0"
export C_DIM="$DIM"
export T_DIM="$DIM"
export C_EPOCHS=20
export T_EPOCHS=20

export C_LAYERS="16,17,18,19,20,21,22"
export T_LAYERS="18,19,20,21,22,23"

export METHODS="standard 02 20 22"
export STAGE=train
export LR=0.01
export TRAIN_BATCH_SIZE=32
export EVAL_BATCH_SIZE=32

export DATA_DIR=addition_controlled_data
export CACHE_DIR=addition_filtered_cache_dim${DIM}
export RESULT_ROOT=runs_addition_controlled_c${DIM}_t${DIM}_fixed

for SPLIT in train validation test; do
    test -s "$DATA_DIR/$SPLIT.jsonl"
done

# Reuse the local cache when available. Otherwise the loader builds one per dimension.
if [ ! -d "$CACHE_DIR" ] && [ -d addition_filtered_cache ]; then
    cp -a addition_filtered_cache "$CACHE_DIR"
fi

echo "DIM=$DIM"
echo "START: $(date)"
nvidia-smi

bash run_addition_selected_all.sh

echo "FINISH: $(date)"
