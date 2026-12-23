# Sourced from one of the fixed-basis, fixed-lambda jobs in this directory.
set -eo pipefail
basis=$1
lam=$2
module load anaconda/2025.06.0
eval "$(conda shell.bash hook)"
conda activate "${MCQA_ENV:-$HOME/workspace/condaenv/MCQA}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

root="results_addition_dbm_lambda/lambda_${lam}"
cache="$root/cache/${basis}_seed_0"
# Copy the existing baseline cache into a private directory. Only publish the
# copy after all files have arrived, even if the job is interrupted.
if [[ ! -d "$cache/filtered" && -s addition_filtered_cache/manifest.json ]]; then
    mkdir -p "$cache"
    tmp=$(mktemp -d "$cache/.filtered.XXXXXX")
    cp -RL addition_filtered_cache/. "$tmp/"
    mv -T "$tmp" "$cache/filtered"
fi

exec python -u addition_mask_pipeline.py \
    --stage all --methods dbm --seeds 0 --sdas27 \
    --feature-basis "$basis" --dbm-regularization "$lam" --epochs 10 \
    --result-root "$root" --cache-dir "$cache/filtered" \
    --invariance-cache "$cache/invariance"
