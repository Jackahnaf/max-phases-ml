"""RandomizedSearchCV for the E_hull random forest.

Tunes on the 465 training rows only (5-fold CV), then scores the single best
model once on the 40-row test set.

Run: python tune_rf.py <data_dir> <out_dir>      (N_ITER env var sets the number of samples)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
N_ITER = int(os.environ.get("N_ITER", 150))
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
SEED = 0
THRESH = 50.0

train = pd.read_csv(DATA / "max_465_train.csv")
test = pd.read_csv(DATA / "max_40_test.csv")
FEATS = [c for c in train.columns if c not in ("No", "Formula", "E_hull")]
Xtr, ytr = train[FEATS].values, train.E_hull.values
Xte, yte = test[FEATS].values, test.E_hull.values

space = {
    "n_estimators": randint(300, 1501),
    "max_features": uniform(0.1, 0.9),      # fraction of the 50 descriptors, 0.1 to 1.0
    "min_samples_leaf": randint(1, 11),
    "min_samples_split": randint(2, 11),
    "max_depth": [None, 10, 15, 20, 30],
    "bootstrap": [True, False],
}

search = RandomizedSearchCV(
    RandomForestRegressor(random_state=SEED, n_jobs=1),
    space,
    n_iter=N_ITER,
    cv=KFold(5, shuffle=True, random_state=SEED),
    scoring="neg_mean_absolute_error",
    refit=True,                              # refits the best setting on all 465 rows
    n_jobs=N_JOBS,
    random_state=SEED,
    verbose=1,
)
search.fit(Xtr, ytr)
best = search.best_estimator_


def metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


p = best.predict(Xte)
stable = yte <= THRESH
pred_stable = p <= THRESH

best_params = {k: (v.item() if isinstance(v, np.generic) else v)
               for k, v in search.best_params_.items()}
res = {
    "n_iter": N_ITER,
    "best_params": best_params,
    "cv5_MAE_train": float(-search.best_score_),
    "test": metrics(yte, p),
    "stable_correct_test": f"{int((stable & pred_stable).sum())}/{int(stable.sum())}",
    "unstable_correct_test": f"{int((~stable & ~pred_stable).sum())}/{int((~stable).sum())}",
    "gpr_test_reference": {"MAE": 5.1, "RMSE": 7.5, "R2": 0.964, "stable_correct": "24/24"},
}
(OUT / "tune_results.json").write_text(json.dumps(res, indent=2))
pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(
    OUT / "tune_all_trials.csv", index=False)
pd.DataFrame({"No": test.No, "Formula": test.Formula, "E_hull_DFT": yte,
              "E_hull_RF_tuned": p.round(2)}).to_csv(OUT / "tune_test_predictions.csv", index=False)
print(json.dumps(res, indent=2))
