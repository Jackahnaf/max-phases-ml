#!/bin/bash
#SBATCH --job-name=nn_ehull
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=nn_ehull_%j.out
#SBATCH --error=nn_ehull_%j.err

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
    pip install numpy pandas scipy scikit-learn matplotlib
else
    source "$VENV/bin/activate"
fi
# CPU-only PyTorch (small, no CUDA download) and Optuna, installed once
python -c "import torch" 2>/dev/null || pip install torch --index-url https://download.pytorch.org/whl/cpu
python -c "import optuna" 2>/dev/null || pip install optuna

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export N_TRIALS=150      # Optuna trials (each = 5-fold CV with early stopping)
export N_ENSEMBLE=10     # networks in the final ensemble

echo "Host: $(hostname)   Job: ${SLURM_JOB_ID}   CPUs: ${SLURM_CPUS_PER_TASK}"
python -c "import torch, optuna; print('torch', torch.__version__, '| optuna', optuna.__version__)"

mkdir -p "$OUT"
python "$PROJ/nn_ehull.py" "$DATA" "$OUT"
echo "Done. Results in $OUT"
