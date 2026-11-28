#!/bin/bash
# 5-seed sanity run on the top 3 agents only (post-recalibration simulator).
# Tightens the CI on the LinUCB vs PPO vs Lagrangian PPO comparison that
# carries the Table 2B story, without rerunning the full 8-agent battery.
#
# Submit from the repo root on Zaratan:
#   sbatch scripts/zaratan/run_topseeds.sbatch

#SBATCH --job-name=infrarl-top3-5s
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=standard

set -euo pipefail

CONDA_HOME="${CONDA_HOME:-$HOME/miniforge3}"
ENV_NAME="${INFRARL_ENV:-infrarl}"
source "$CONDA_HOME/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export TOKENIZERS_PARALLELISM=false

mkdir -p logs results
echo "[run] host=$(hostname) env=$CONDA_DEFAULT_ENV cpus=${SLURM_CPUS_PER_TASK:-1}"
echo "[run] git sha=$(git rev-parse --short HEAD 2>/dev/null || echo none)"

: "${INFRARL_OUT:=results/topseeds_5x3_recalibrated}"
python -m infrarl.evaluation.run_experiment \
  --agents bandit_contextual,ppo,lagrangian_ppo \
  --seeds 5 \
  --evaluation-split test \
  --out "$INFRARL_OUT"
echo "[run] done at $(date)"
