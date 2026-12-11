#!/bin/bash
# Run from ~/Vitali/RFR on the login node:  bash analysis/submit_all.sh
# Installs any missing packages once (not inside the 17 parallel tasks), submits the
# array, then the summary job, which starts when every array task has ended.
set -euo pipefail
module purge
module load python/3.12.4
cd "$(dirname "$0")/.."
[ -d venv ] || python -m venv venv
source venv/bin/activate
python -c "import numpy, pandas, scipy, sklearn, matplotlib" 2>/dev/null || pip install numpy pandas scipy scikit-learn matplotlib
python -c "import xgboost" 2>/dev/null || pip install xgboost
python -c "import shap" 2>/dev/null || pip install shap
python -c "import torch" 2>/dev/null || pip install torch --index-url https://download.pytorch.org/whl/cpu
ARR=$(sbatch --parsable analysis/analysis_array.slurm)
SUM=$(sbatch --parsable --dependency=afterany:${ARR} analysis/summarize.slurm)
echo "Array job ${ARR} (17 tasks), summary job ${SUM}"
