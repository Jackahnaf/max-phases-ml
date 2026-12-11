# Leakage fix, XGBoost cap, and the DFT loop

All commands run from `~/Vitali/RFR` (data in `data/`, venv in `venv/`, scripts in `analysis/`).
Copy these files into `analysis/` next to `common.py`:
`headline_cv.py xgb_cap.py summarize_cv.py headline_cv.slurm summarize_cv.slurm submit_cv.sh dft_loop.py`

## 1. Formula-grouped CV (headline) + XGBoost past the 5,000-tree cap

```bash
cd ~/Vitali/RFR
bash analysis/submit_cv.sh          # 5-task array + summary job that waits for it
```

| Task | What |
|---|---|
| 0-3 | `headline_cv.py` for gpr, rf, xgb, nn: 5-fold x 3 repeats, random KFold vs GroupKFold by Formula, pooled 505 rows |
| 4 | `xgb_cap.py` (old params with cap 20,000 + early stopping; 200-config re-search with lr >= 0.01 tuned on grouped folds), then `headline_cv.py xgb_retuned` |
| summary | `summarize_cv.py` -> table, figure, markdown note |

Outputs in `analysis_out/headline_cv/`:
- `HEADLINE_CV.md` short write-up: grouped MAE/RMSE/R²/stable-acc mean ± std per model, random CV beside it, inflation ratio, fixed-test leak check, XGBoost cap section
- `headline_cv_summary.csv` all numbers; `<model>_folds.csv` per fold; `<model>_preds.csv` per row
- `fixed_test_leak.csv` 17 of the 40 test formulas also appear in training: MAE on those vs the 23 unseen
- `headline_cv.png`

Outputs in `analysis_out/xgb_cap/`: `xgb_cap_results.json`, `xgb_cap_compare.csv` (old 5,000 trees vs
early-stopped vs retuned, each scored on random CV, grouped CV and the fixed test), `xgb_cap_search.csv`,
`xgb_retuned_params.json`, `xgb_retuned_predict2020.csv`.

Knobs (env, set in `headline_cv.slurm`): `CV_REPEATS=3 CV_FOLDS=5 XGB_CAP=20000 N_ITER=200 PATIENCE=200`.
Quick functional test on a 120-row subset: `SMOKE=1 python analysis/xgb_cap.py data /tmp/t && SMOKE=1 python analysis/headline_cv.py data /tmp/t rf`.

## 2. Close the loop with DFT

Runs in seconds on the login node (no slurm needed). Needs `analysis_out/summary/` from `summarize.py`.

**Step 1: make the request sheet and freeze the predictions (do this before any DFT comes back).**
```bash
source venv/bin/activate
python analysis/dft_loop.py request analysis_out/summary analysis_out/dft data
#   --n 40               how many disagreement phases (default 40)
#   --one-per-formula    only the highest-spread arrangement of each formula (default 40 rows = 17 formulas)
#   --n-random 10        add random control phases (needed for an unbiased spread-vs-error test)
```
Writes to `analysis_out/dft/`:
- `dft_request.csv` for the lab: `request_id, No, Formula, A1, x_A1, A2, x_A2, cell_2x2, layer_imbalance, unlike_inplane, unlike_interlayer`. No predictions on it (blinded).
- `dft_results_TEMPLATE.csv` for the lab to fill in: `No, Formula, DFT_Ehull, Notes`
- `frozen_predictions.csv` + `frozen_meta.json` (time stamp, checksums, sigma scale factors). Do not regenerate after DFT starts.

**Step 2: the lab fills in the results file.** Required columns: `No` (as in the request) and
`DFT_Ehull` in **meV/atom** (same units as `max_465_train.csv`). Blank = not done yet; partial files work.
`Formula` is optional and checked against the request if present.

**Step 3: evaluate.**
```bash
python analysis/dft_loop.py evaluate analysis_out/dft/frozen_predictions.csv dft_results_filled.csv analysis_out/dft/eval
```
Writes `DFT_EVAL.md` (the readable summary), `dft_eval.png`, `dft_eval_models.csv` (MAE, RMSE, bias,
stable/unstable accuracy for each model and the consensus, p-value against a random-model-pick
baseline), `dft_eval_uncertainty.csv` (Spearman with bootstrap 95% CI and AUROC for: model spread vs
consensus error, each model's sigma vs its error with 1σ/2σ coverage raw and recalibrated, each
model's distance from consensus vs its error), `dft_eval_per_phase.csv`, `dft_eval_summary.json`.

**Proof it runs (dummy values, NOT DFT):**
```bash
python analysis/dft_loop.py dummy analysis_out/dft/frozen_predictions.csv analysis_out/dft/dummy_test/dft_results_DUMMY.csv
python analysis/dft_loop.py evaluate analysis_out/dft/frozen_predictions.csv analysis_out/dft/dummy_test/dft_results_DUMMY.csv analysis_out/dft/dummy_test
```

Caveat: the disagreement phases all have high spread, so spread-vs-error correlations among them are
range-restricted and the errors will be larger than CV errors by design. Adding `--n-random` controls
gives an unbiased comparison sample.
