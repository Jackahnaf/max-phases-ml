#!/bin/bash
#SBATCH --job-name=xgb_ehull
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=xgb_ehull_%j.out
#SBATCH --error=xgb_ehull_%j.err

set -euo pipefail
module purge
module load python/3.12.4

PROJ="${SLURM_SUBMIT_DIR}"
DATA="$PROJ/data"
OUT="$PROJ/results_${SLURM_JOB_ID}"
VENV="$PROJ/venv"

if [ ! -d "$VENV" ]; then
    python -m venv "$VENV"
    source "$VENV/bin/activate"
    pip install --upgrade pip
    pip install numpy pandas scipy scikit-learn matplotlib xgboost
else
    source "$VENV/bin/activate"
    python -c "import xgboost" 2>/dev/null || pip install xgboost
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export N_ITER=200

mkdir -p "$OUT"
python "$PROJ/xgb_ehull.py" "$DATA" "$OUT"
echo "Done. Results in $OUT"
