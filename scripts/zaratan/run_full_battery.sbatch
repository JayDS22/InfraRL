#!/bin/bash
# Full 8-agent battery, 5 seeds each, on the recalibrated simulator.
# Runs the complete agent registry so the Pareto, ranking, and Friedman
# comparisons all sit on the post-recalibration numbers.
#
# Submit from the repo root on Zaratan:
#   sbatch scripts/zaratan/run_full_battery.sbatch

#SBATCH --job-name=infrarl-full8-5s
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=04:00:00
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

: "${INFRARL_OUT:=results/full_battery_8x5_recalibrated}"
python -m infrarl.evaluation.run_experiment \
  --agents random,heuristic,bandit_context_free,bandit_contextual,bandit_discounted,q_learning,ppo,lagrangian_ppo \
  --seeds 5 \
  --evaluation-split test \
  --out "$INFRARL_OUT"
echo "[run] done at $(date)"
