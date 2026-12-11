#!/bin/bash
#SBATCH --job-name=rf_ehull
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=rf_ehull_%j.out
#SBATCH --error=rf_ehull_%j.err

set -euo pipefail

# Load a Python module. Check the exact name with: module avail python
module purge
module load python/3.12.4

PROJ="${SLURM_SUBMIT_DIR}"             # the folder you run sbatch from (RFR)
DATA="$PROJ/data"
OUT="$PROJ/results_${SLURM_JOB_ID}"
VENV="$PROJ/venv"

# One-time environment setup (reused by later jobs)
if [ ! -d "$VENV" ]; then
    python -m venv "$VENV"
    source "$VENV/bin/activate"
    pip install --upgrade pip
    pip install numpy pandas scipy scikit-learn matplotlib
else
    source "$VENV/bin/activate"
fi

# Keep BLAS/OpenMP threads within the cores Slurm gave this job
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

echo "Host: $(hostname)   Job: ${SLURM_JOB_ID}   CPUs: ${SLURM_CPUS_PER_TASK}"
python -c "import sklearn, pandas, matplotlib, scipy; print('sklearn', sklearn.__version__, '| pandas', pandas.__version__)"

mkdir -p "$OUT"
python "$PROJ/tune_rf.py" "$DATA" "$OUT"

echo "Done. Results in $OUT"
