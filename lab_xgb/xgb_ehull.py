"""XGBoost regressor for E_hull (meV/atom) of Ti3(A1,A2)C2 MAX phases.

Tuning uses the 465 training rows only: a random search over hyperparameters,
each scored by 5-fold CV with early stopping on the validation folds (which
also picks the number of trees). The 40-row test set is scored once at the end.

Run: python xgb_ehull.py <data_dir> <out_dir>    (N_ITER env var = search size)
"""
import json, os, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
N_ITER = int(os.environ.get("N_ITER", 200))
NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
SEED, THRESH, MAX_ROUNDS, PATIENCE = 0, 50.0, 5000, 200
REF = {"GPR": (5.1, 7.5, 0.964, 24), "RF": (11.1, 15.6, 0.843, 22)}

train = pd.read_csv(DATA / "max_465_train.csv")
test = pd.read_csv(DATA / "max_40_test.csv")
new = pd.read_csv(DATA / "max_2020_predict.csv")
FEATS = [c for c in train.columns if c not in ("No", "Formula", "E_hull")]
assert len(FEATS) == 50 and not set(train.No) & set(test.No)
Xtr, ytr = train[FEATS].values, train.E_hull.values
Xte, yte = test[FEATS].values, test.E_hull.values
dtr = xgb.DMatrix(Xtr, ytr, feature_names=FEATS)
folds = list(KFold(5, shuffle=True, random_state=SEED).split(Xtr))
rng = np.random.default_rng(SEED)
logu = lambda a, b: float(10 ** rng.uniform(np.log10(a), np.log10(b)))


def sample():
    return {"learning_rate": logu(0.005, 0.3),
            "max_depth": int(rng.integers(2, 11)),
            "min_child_weight": logu(0.5, 30),
            "reg_alpha": 0.0 if rng.random() < 0.2 else logu(1e-3, 30),
            "reg_lambda": logu(1e-2, 100),
            "subsample": float(rng.uniform(0.5, 1.0)),
            "colsample_bytree": float(rng.uniform(0.3, 1.0))}


def cv(p):
    params = {**p, "objective": "reg:squarederror", "eval_metric": "mae",
              "tree_method": "hist", "nthread": NJ, "seed": SEED}
    h = xgb.cv(params, dtr, MAX_ROUNDS, folds=folds,
               early_stopping_rounds=PATIENCE, seed=SEED)
    return h  # truncated at the early-stopping point


# --- Random search (training data only) ----------------------------------
rows = []
for i in range(N_ITER):
    p = sample()
    h = cv(p)
    rows.append({**p, "n_trees": len(h), "cv_mae": h["test-mae-mean"].iloc[-1],
                 "cv_mae_std": h["test-mae-std"].iloc[-1]})
    print(f"{i+1:3d}/{N_ITER}  cv MAE {rows[-1]['cv_mae']:.2f}  trees {len(h)}", flush=True)
search = pd.DataFrame(rows).sort_values("cv_mae")
search.to_csv(OUT / "xgb_search.csv", index=False)
best = search.iloc[0].to_dict()
n_trees = int(best.pop("n_trees")); best.pop("cv_mae"); best.pop("cv_mae_std")
best["max_depth"] = int(best["max_depth"])
params = {**best, "objective": "reg:squarederror", "tree_method": "hist",
          "nthread": NJ, "seed": SEED}

# Learning curve for the best settings, run past the stopping point
curve = xgb.cv({**params, "eval_metric": "mae"}, dtr, int(n_trees * 2.5) + 200,
               folds=folds, seed=SEED)

# Out-of-fold predictions on the training set (same n_trees)
cv_pred = np.zeros_like(ytr)
for tr, va in folds:
    m = xgb.train(params, xgb.DMatrix(Xtr[tr], ytr[tr], feature_names=FEATS), n_trees)
    cv_pred[va] = m.predict(xgb.DMatrix(Xtr[va], feature_names=FEATS))

# Final model on all 465 training rows, then the one test score
model = xgb.train(params, dtr, n_trees)
pred = lambda X: model.predict(xgb.DMatrix(X, feature_names=FEATS))
p_te = pred(Xte)


def metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


ts, ps = yte <= THRESH, p_te <= THRESH
cls = {"n_stable_true": int(ts.sum()), "stable_correct": int((ts & ps).sum()),
       "unstable_true": int((~ts).sum()), "unstable_correct": int((~ts & ~ps).sum()),
       "false_stable": int((~ts & ps).sum())}
gain = model.get_score(importance_type="gain")
imp = pd.Series({f: gain.get(f, 0.0) for f in FEATS})
imp = (imp / imp.sum()).sort_values(ascending=False)

p_new = pred(new[FEATS].values)
res = {"best_params": best, "n_trees_early_stopped": n_trees, "n_search": N_ITER,
       "cv5_train": metrics(ytr, cv_pred), "test": metrics(yte, p_te),
       "stability_classification_test": cls, "reference": REF,
       "top10_importances_gain": imp.head(10).round(4).to_dict(),
       "predict_2020": {"n": len(new), "n_pred_le_50": int((p_new <= THRESH).sum()),
                        "n_pred_le_0": int((p_new <= 0).sum())}}
(OUT / "xgb_results.json").write_text(json.dumps(res, indent=2))
imp.rename("gain_importance").to_csv(OUT / "xgb_feature_importances.csv")
pd.DataFrame({"No": test.No, "Formula": test.Formula, "E_hull_DFT": yte,
              "E_hull_XGB": p_te.round(2), "abs_error": np.abs(yte - p_te).round(2)}
             ).to_csv(OUT / "xgb_test_predictions.csv", index=False)
pd.DataFrame({"No": new.No, "Formula": new.Formula, "E_hull_XGB": p_new.round(2),
              "stable_or_metastable": p_new <= THRESH}
             ).sort_values("E_hull_XGB").to_csv(OUT / "xgb_predict_2020.csv", index=False)

# --- Plots -----------------------------------------------------------------
BLUE, ORANGE, MUTED = "#257de0", "#f47230", "#6b6b6b"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "figure.dpi": 150})
m = res["test"]
lo, hi = min(ytr.min(), cv_pred.min()) - 10, max(ytr.max(), cv_pred.max()) + 10
fig, ax = plt.subplots(figsize=(5.2, 5))
ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--")
ax.scatter(ytr, cv_pred, s=14, color=BLUE, alpha=0.45, lw=0, label="Train (5-fold CV)")
ax.scatter(yte, p_te, s=30, color=ORANGE, edgecolor="white", label="Test")
ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal",
       xlabel="DFT E$_{hull}$ (meV/atom)", ylabel="XGBoost E$_{hull}$ (meV/atom)")
ax.set_title("XGBoost parity", loc="left")
ax.text(0.97, 0.04, f"Test: MAE {m['MAE']:.1f}  RMSE {m['RMSE']:.1f}  R² {m['R2']:.3f}\n"
        f"GPR:  MAE 5.1  RMSE 7.5  R² 0.964", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=8.5, family="monospace")
ax.legend(loc="upper left", frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / "xgb_parity.png"); plt.close(fig)

top = imp.head(20)[::-1]
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.barh(top.index, top.values, color=BLUE, height=0.7); ax.grid(axis="y", visible=False)
ax.set_xlabel("Share of total gain"); ax.set_title("XGBoost feature importances (top 20)", loc="left")
fig.tight_layout(); fig.savefig(OUT / "xgb_feature_importance.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot(curve["train-mae-mean"], color=BLUE, label="Train folds")
ax.plot(curve["test-mae-mean"], color=ORANGE, label="Validation folds")
ax.axvline(n_trees, color=MUTED, ls="--", lw=1)
ax.text(n_trees, ax.get_ylim()[1] * 0.9, f"  early stop: {n_trees} trees", fontsize=8)
ax.set(xlabel="Boosting rounds (trees)", ylabel="MAE (meV/atom)")
ax.set_title("5-fold CV learning curve, best settings", loc="left")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT / "xgb_learning_curve.png"); plt.close(fig)

print(json.dumps(res, indent=2))
