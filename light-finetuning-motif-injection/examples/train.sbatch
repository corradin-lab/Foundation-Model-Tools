#!/usr/bin/env bash
#SBATCH --job-name=dnabert2-motif
#SBATCH --array=1-25%3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=dnabert2-motif-%A_%a.out

# Run from a shell where the environment containing dnabert2-motif is activated.
# Set a compatible partition, time limit and array range at submission.
set -euo pipefail
run_dir="${1:?Pass the absolute path to a prepared study directory}"
shift
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export TOKENIZERS_PARALLELISM=false
dnabert2-motif train --out "$run_dir" --replicate "${SLURM_ARRAY_TASK_ID:?}" --device cuda "$@"
