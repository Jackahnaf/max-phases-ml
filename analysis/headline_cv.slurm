#!/bin/bash
#SBATCH --job-name=ehull_headline_cv
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#SBATCH --output=headline_cv_%A_%a.out
#SBATCH --error=headline_cv_%A_%a.err
# Tasks 0-3 = formula-grouped vs random CV for gpr, rf, xgb, nn
# Task 4    = xgb_cap.py (raise 5,000-tree cap + re-search), then headline CV for xgb_retuned

set -euo pipefail
module purge
module load python/3.12.4

PROJ="${SLURM_SUBMIT_DIR}"
DATA="$PROJ/data"
OUT="$PROJ/analysis_out"
source "$PROJ/venv/bin/activate"
mkdir -p "$OUT"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export GPR_RESTARTS=3 NN_ENSEMBLE=5 RF_TREES=500   # same refit settings as analysis_array.slurm
export CV_REPEATS=3 CV_FOLDS=5
export XGB_CAP=20000 N_ITER=200 PATIENCE=200

MODELS=(gpr rf xgb nn)
cd "$PROJ/analysis"
echo "Host: $(hostname)  Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
if [ "$SLURM_ARRAY_TASK_ID" -eq 4 ]; then
    python xgb_cap.py "$DATA" "$OUT"
    python headline_cv.py "$DATA" "$OUT" xgb_retuned
else
    python headline_cv.py "$DATA" "$OUT" "${MODELS[$SLURM_ARRAY_TASK_ID]}"
fi
