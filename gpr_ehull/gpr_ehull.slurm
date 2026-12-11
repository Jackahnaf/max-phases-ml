#!/bin/bash
#SBATCH --job-name=gpr_ehull
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=gpr_ehull_%j.out
#SBATCH --error=gpr_ehull_%j.err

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

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export N_RESTARTS=40    # optimizer restarts for the final fit (Park 2024 Table 1)
export CV_RESTARTS=5    # restarts for the 5-fold CV fits (parity plot only)

echo "Host: $(hostname)   Job: ${SLURM_JOB_ID}   CPUs: ${SLURM_CPUS_PER_TASK}"
mkdir -p "$OUT"
python "$PROJ/gpr_ehull.py" "$DATA" "$OUT"
echo "Done. Results in $OUT"
