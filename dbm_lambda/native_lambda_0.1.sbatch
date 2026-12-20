#!/bin/bash -l
#SBATCH --job-name=add_dbm_native_0.1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="h200|a100"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source dbm_lambda/run.sh native 0.1
