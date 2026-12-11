# Random forest E_hull model (slide 7)

Run: `python rf_ehull.py /mnt/project-files /mnt/project-files/rf_ehull` (needs scikit-learn, pandas, matplotlib, scipy).

Model: RandomForestRegressor, 1000 trees, max_features=0.5, min_samples_leaf=1, no depth limit
(picked by 5-fold CV grid search on the 465 training rows only; seed 0).

| Metric | RF test (40) | GPR test (40) |
|---|---|---|
| MAE (meV/atom) | 11.1 | 5.1 |
| RMSE (meV/atom) | 15.6 | 7.5 |
| R² | 0.843 | 0.964 |
| Stable/metastable (E_hull ≤ 50) correct | 22/24 | 24/24 |
| Unstable correct | 15/16 | – |

5-fold CV on train: MAE 12.5, RMSE 17.6, R² 0.84. OOB R² 0.87.

Misclassified test structures: Ti3Sc0.5Sn0.5C2 (DFT 6.6, RF 54.2), Ti3Y0.5In0.5C2 (DFT 47.0, RF 56.1),
and false-stable Ti3Sc0.5Au0.5C2 (DFT 62.0, RF 49.5).

Uncertainty (std across trees) on the test set: Spearman ρ = 0.63 with |error| (p = 1e-5), so it ranks
risky predictions well, but it is too wide: 88% of errors fall within 1σ (68% expected) and mean σ is
19.9 vs MAE 11.1.

Importances: PC1 (0.22) and PC3 (0.20) dominate, then PC4, the Y flag, PC8. The 4 arrangement
features are not in the top 20.

2,020 uncomputed structures: `rf_predict_2020.csv` (sorted by predicted E_hull, with σ).
1,161 predicted ≤ 50 meV/atom, 128 predicted ≤ 0.

Files: `rf_results.json`, `rf_test_predictions.csv`, `rf_feature_importances.csv`, `rf_parity.png`,
`rf_feature_importance.png`, `rf_uncertainty.png`.
