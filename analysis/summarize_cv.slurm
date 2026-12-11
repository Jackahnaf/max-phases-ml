#!/bin/bash
#SBATCH --job-name=ehull_cv_summary
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=cv_summary_%j.out
#SBATCH --error=cv_summary_%j.err

set -euo pipefail
module purge
module load python/3.12.4
PROJ="${SLURM_SUBMIT_DIR}"
source "$PROJ/venv/bin/activate"
cd "$PROJ/analysis"
python summarize_cv.py "$PROJ/data" "$PROJ/analysis_out"
echo "Table and note in $PROJ/analysis_out/headline_cv (HEADLINE_CV.md)"
