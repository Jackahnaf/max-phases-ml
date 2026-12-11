#!/bin/bash
# Run from ~/Vitali/RFR on the login node:  bash analysis/submit_cv.sh
# Submits the 5-task headline-CV array, then the summary job (starts when all tasks end).
set -euo pipefail
cd "$(dirname "$0")/.."
ARR=$(sbatch --parsable analysis/headline_cv.slurm)
SUM=$(sbatch --parsable --dependency=afterany:${ARR} analysis/summarize_cv.slurm)
echo "Headline CV array ${ARR} (5 tasks), summary job ${SUM}"
