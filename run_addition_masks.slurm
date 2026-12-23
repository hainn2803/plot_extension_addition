#!/bin/bash -l
#SBATCH --job-name=add_masks
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|a100"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%A_%a.out
#SBATCH --error=%x_%A_%a.err

# Tufts. Use a 0-9 train array, select across seeds, then a 0-9 eval array.
# See ADDITION_LAYER_PIPELINE.md for the commands. No array for a single run.
set -eo pipefail
module load anaconda/2025.06.0
eval "$(conda shell.bash hook)"
conda activate ~/workspace/condaenv/MCQA
cd "${SLURM_SUBMIT_DIR:-$PWD}"

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    stage=${1:?Specify train or eval}
    shift
    if [[ $stage != train && $stage != eval ]] || (( SLURM_ARRAY_TASK_ID > 9 )); then
        echo "Expected train or eval with array indices 0..9" >&2
        exit 1
    fi
    method=plot
    if (( SLURM_ARRAY_TASK_ID >= 5 )); then method=dbm; fi
    seed=$((SLURM_ARRAY_TASK_ID % 5))
    # Avoid concurrent writes from independent GPU workers.
    cache="${MASK_CACHE_ROOT:-results_addition_masks/cache}/${method}_seed_${seed}"
    if [[ ! -d "$cache/filtered" && -s addition_filtered_cache/manifest.json ]]; then
        mkdir -p "$cache"
        cp -a addition_filtered_cache "$cache/filtered"
    fi
    set -- --stage "$stage" --methods "$method" --seeds "$seed" \
        --cache-dir "$cache/filtered" --invariance-cache "$cache/invariance" "$@"
fi

exec python -u addition_mask_pipeline.py "$@"
