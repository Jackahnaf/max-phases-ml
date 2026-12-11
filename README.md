# Ti3(A1,A2)C2 MAX phase stability: ML code and trained models

Code and trained neural-network weights for predicting the energy above the convex hull (E_hull, meV/atom) of Ti3(A1,A2)C2 MAX phases, comparing Gaussian process regression, a neural-network deep ensemble, XGBoost and random forest.

The training and test data are not included in this repository.

## Layout

- `analysis/`: stress tests (learning curves, grouped cross-validation, feature importance, smoothness, uncertainty calibration), the four-model screen, and the DFT request/evaluation loop. Launch with `analysis/submit_all.sh`.
- `gpr_ehull/`, `nn_ehull/`, `xgb_ehull/`, `rf_ehull/`, `lab_xgb/`: one folder per model family with its training script and Slurm job file.
- `results_11824681/`: 10 PyTorch ensemble members (`nn_member_0.pt` to `nn_member_9.pt`).
- `paper/`: figure generation and paper build scripts.

Scripts were written for the UNC Longleaf cluster and expect the data files in a `data/` folder next to them.
