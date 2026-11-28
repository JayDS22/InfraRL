#!/bin/bash
# Lagrangian PPO ablations on the recalibrated simulator, 5 seeds each.
# Rebuilds Table 2 of the final report so it sits on the same simulator as
# Table 1 (full battery, Zaratan 24318423). No cross-version comparison.
#
# Submit from the repo root on Zaratan:
#   sbatch scripts/zaratan/run_ablations_recalibrated.sbatch

#SBATCH --job-name=infrarl-ablate-5s
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=standard

set -euo pipefail

ENV_NAME="${INFRARL_ENV:-infrarl}"
source "$HOME/miniforge3/bin/activate"
conda activate "$ENV_NAME"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export TOKENIZERS_PARALLELISM=false

mkdir -p logs results
echo "[run] host=$(hostname) env=$CONDA_DEFAULT_ENV cpus=${SLURM_CPUS_PER_TASK:-1}"
echo "[run] git sha=$(git rev-parse --short HEAD 2>/dev/null || echo none)"

: "${INFRARL_OUT:=results/ablations_5s_recalibrated}"
python -m infrarl.evaluation.run_experiment \
  --agents lagrangian_ppo,heuristic \
  --ablate lagrangian_ppo \
  --seeds 5 \
  --evaluation-split test \
  --out "$INFRARL_OUT"
echo "[run] done at $(date)"
