# XGBoost E_hull model for Ti3(A1,A2)C2 MAX phases (lab copy)

Original single-model XGBoost run (Longleaf job 11799051, Dec 4). Same script, same outputs.

**Data:** 465 training phases, 40 held-out test phases, 2,020 new phases screened. 50 descriptors.
**Model:** XGBoost regressor; 200-setting random search scored by 5-fold CV on the training set only; test set scored once.
Best settings: learning_rate 0.0081, max_depth 3, min_child_weight 6.4, reg_alpha 1.49, reg_lambda 0.084, subsample 0.57, colsample_bytree 0.82, 5000 trees.

## Results (meV/atom)

| | MAE | RMSE | R² |
|---|---|---|---|
| 5-fold CV on training set | 9.8 | 14.1 | 0.898 |
| 40-phase test set | 8.4 | 12.2 | 0.905 |

Stability call on the test set (E_hull ≤ 50 meV/atom = stable/metastable): 23 of 24 stable phases correct, 16 of 16 unstable correct, 0 false stable.

2,020-phase screen: 1,162 predicted stable/metastable (≤ 50), 253 predicted ≤ 0.

Top features by gain: Y, V, PC1, Cr, Au, PC3, Mg, PC4, As, Zn.

## Files
- `xgb_test_predictions.csv`: test phases, DFT vs XGBoost E_hull, absolute error
- `xgb_predict_2020.csv`: all 2,020 predictions, sorted most stable first, with stable flag
- `xgb_feature_importances.csv`: gain share for all 50 features
- `xgb_results.json`: full metrics and settings
- `xgb_parity.png`, `xgb_feature_importance.png`, `xgb_learning_curve.png`: plots
- `xgb_ehull.py`, `xgb_ehull.slurm`: code to rerun (`sbatch xgb_ehull.slurm`, data in `data/`)

## What the figures show
- **Parity (`xgb_parity.png`)**: predicted vs DFT E_hull. Points on the dashed line are perfect. Test points (orange) hug the line; the biggest misses are Ti3Al0.75Bi0.25C2 (DFT −31, predicted 8), Ti3Sc0.5Sn0.5C2 (DFT 7, predicted 41) and Ti3Mg0.5Sb0.5C2 (DFT 28, predicted −6). The model squeezes extreme values toward the middle (very stable phases predicted too high, very unstable ones too low).
- **Learning curve (`xgb_learning_curve.png`)**: error vs number of trees. Validation error drops fast, then flattens near 10 meV/atom after ~4,000 trees, while training error keeps falling toward 0. The gap means the model memorizes the training set somewhat, but more trees don't hurt validation, so 5,000 is fine.
- **Feature importance (`xgb_feature_importance.png`)**: which inputs the trees relied on most. Specific A elements (Y, V, Cr, Au, Mg) and the first few PCA descriptors (PC1, PC3, PC4) carry most of the signal. In plain terms, which element sits on the A site matters most.
