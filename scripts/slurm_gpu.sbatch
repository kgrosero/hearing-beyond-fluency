#!/bin/bash
# Generic Slurm wrapper. Example (2 GPUs for GRPO):
#   sbatch --gres=gpu:2 --cpus-per-task=16 --mem=128G --time=48:00:00 scripts/slurm_gpu.sbatch scripts/fdb.sh grpo
#SBATCH --job-name=hbf
#SBATCH --output=logs/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
set -euo pipefail
[ -f .env ] && set -a && source .env && set +a      # HF_TOKEN / HBF_LLM_API_KEY, never committed
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}         # prefetch weights before launching GPU jobs
"$@"
