#!/bin/bash
#SBATCH --job-name=ehull_summary
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=summary_%j.out
#SBATCH --error=summary_%j.err

set -euo pipefail
module purge
module load python/3.12.4
PROJ="${SLURM_SUBMIT_DIR}"
source "$PROJ/venv/bin/activate"
cd "$PROJ/analysis"
python summarize.py "$PROJ/data" "$PROJ/analysis_out"
echo "Figures and tables in $PROJ/analysis_out/summary"
