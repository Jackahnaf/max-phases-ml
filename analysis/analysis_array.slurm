#!/bin/bash
#SBATCH --job-name=ehull_analysis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --array=0-16
#SBATCH --output=analysis_%A_%a.out
#SBATCH --error=analysis_%A_%a.err
# Tasks 0-15 = {fit_final, grouped_splits, importance, learning_curves} x {gpr, rf, xgb, nn}
# Task 16    = smoothness (all four models)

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
export GPR_RESTARTS=3 GPR_RESTARTS_FINAL=40   # refits inside CV / final fits
export NN_ENSEMBLE=5  NN_ENSEMBLE_FINAL=10
export RF_TREES=500   RF_TREES_FINAL=1000
export LC_REPEATS=3 N_PERM=10 N_PATHS=300

ANALYSES=(fit_final grouped_splits importance learning_curves)
MODELS=(gpr rf xgb nn)
cd "$PROJ/analysis"
echo "Host: $(hostname)  Job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
if [ "$SLURM_ARRAY_TASK_ID" -eq 16 ]; then
    python smoothness.py "$DATA" "$OUT"
else
    A=${ANALYSES[$((SLURM_ARRAY_TASK_ID / 4))]}
    M=${MODELS[$((SLURM_ARRAY_TASK_ID % 4))]}
    echo "Running $A for $M"
    python "$A.py" "$DATA" "$OUT" "$M"
fi
