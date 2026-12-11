"""Random forest regressor for E_hull (meV/atom) of Ti3(A1,A2)C2 MAX phases.

Slide 7 of "MAX Phase ML Project": benchmark against the GPR baseline
(test MAE 5.1, RMSE 7.5, R2 0.964, 24/24 stable/metastable correct).

Inputs (same folder as the CSVs):
  max_465_train.csv  - 465 training structures, 50 descriptors + E_hull
  max_40_test.csv    - fixed 40-structure test set
  max_2020_predict.csv - 2,020 uncomputed structures (no E_hull)

Run:  python rf_ehull.py [data_dir] [out_dir]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/mnt/project-files")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else DATA / "rf_ehull"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 0
THRESH = 50.0  # meV/atom: stable or metastable if E_hull <= 50
GPR = {"MAE": 5.1, "RMSE": 7.5, "R2": 0.964}

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
})

train = pd.read_csv(DATA / "max_465_train.csv")
test = pd.read_csv(DATA / "max_40_test.csv")
pred_set = pd.read_csv(DATA / "max_2020_predict.csv")
FEATS = [c for c in train.columns if c not in ("No", "Formula", "E_hull")]
assert len(FEATS) == 50, len(FEATS)
assert not set(train.No) & set(test.No), "train/test overlap"
Xtr, ytr = train[FEATS].values, train.E_hull.values
Xte, yte = test[FEATS].values, test.E_hull.values

# --- Hyperparameter search: 5-fold CV on the training set only ----------
cv = KFold(5, shuffle=True, random_state=SEED)
grid = GridSearchCV(
    RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
    {"max_features": [0.2, 0.33, 0.5, 0.7, 1.0],
     "min_samples_leaf": [1, 2, 3, 5],
     "max_depth": [None, 20]},
    cv=cv, scoring="neg_mean_absolute_error", n_jobs=1,
)
grid.fit(Xtr, ytr)
best = grid.best_params_
rf = RandomForestRegressor(n_estimators=1000, random_state=SEED, n_jobs=-1,
                           oob_score=True, **best)
rf.fit(Xtr, ytr)


def metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


def tree_stats(model, X):
    allp = np.stack([t.predict(X) for t in model.estimators_])
    return allp.mean(0), allp.std(0)


cv_pred = cross_val_predict(
    RandomForestRegressor(n_estimators=1000, random_state=SEED, n_jobs=-1, **best),
    Xtr, ytr, cv=cv)
p_te, s_te = tree_stats(rf, Xte)

# Stability classification on the test set
true_stab = yte <= THRESH
pred_stab = p_te <= THRESH
cls = {"n_stable_true": int(true_stab.sum()),
       "stable_correct": int((true_stab & pred_stab).sum()),
       "unstable_true": int((~true_stab).sum()),
       "unstable_correct": int((~true_stab & ~pred_stab).sum()),
       "false_stable": int((~true_stab & pred_stab).sum())}

# Uncertainty: tree spread vs actual |error|
err = np.abs(yte - p_te)
rho, rho_p = spearmanr(s_te, err)
unc = {"spearman_rho_sigma_vs_abs_error": float(rho), "p_value": float(rho_p),
       "frac_within_1sigma": float((err <= s_te).mean()),
       "frac_within_2sigma": float((err <= 2 * s_te).mean()),
       "mean_sigma": float(s_te.mean()), "mean_abs_error": float(err.mean())}

imp = pd.Series(rf.feature_importances_, index=FEATS).sort_values(ascending=False)

results = {
    "best_params": best, "n_estimators": 1000,
    "cv5_train": metrics(ytr, cv_pred), "oob_R2": float(rf.oob_score_),
    "test": metrics(yte, p_te), "gpr_test_reference": GPR,
    "stability_classification_test": cls, "uncertainty_test": unc,
    "top10_importances": imp.head(10).round(4).to_dict(),
}
(OUT / "rf_results.json").write_text(json.dumps(results, indent=2))
imp.rename("importance").to_csv(OUT / "rf_feature_importances.csv")
pd.DataFrame({"No": test.No, "Formula": test.Formula, "E_hull_DFT": yte,
              "E_hull_RF": p_te.round(2), "sigma_trees": s_te.round(2),
              "abs_error": err.round(2)}).to_csv(OUT / "rf_test_predictions.csv", index=False)

# 2,020 uncomputed structures
p_new, s_new = tree_stats(rf, pred_set[FEATS].values)
newdf = pd.DataFrame({"No": pred_set.No, "Formula": pred_set.Formula,
                      "E_hull_RF": p_new.round(2), "sigma_trees": s_new.round(2),
                      "stable_or_metastable": p_new <= THRESH})
newdf.sort_values("E_hull_RF").to_csv(OUT / "rf_predict_2020.csv", index=False)
results["predict_2020"] = {"n": len(newdf),
                           "n_pred_le_50": int((p_new <= THRESH).sum()),
                           "n_pred_le_0": int((p_new <= 0).sum())}
(OUT / "rf_results.json").write_text(json.dumps(results, indent=2))

# --- Plots ----------------------------------------------------------------
m = results["test"]
lo = min(ytr.min(), yte.min(), cv_pred.min()) - 10
hi = max(ytr.max(), yte.max(), cv_pred.max()) + 10
fig, ax = plt.subplots(figsize=(5.2, 5))
ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--", zorder=1)
ax.axhline(THRESH, color=GRID, lw=1, zorder=0); ax.axvline(THRESH, color=GRID, lw=1, zorder=0)
ax.scatter(ytr, cv_pred, s=14, color=BLUE, alpha=0.45, lw=0, label="Train (5-fold CV)")
ax.errorbar(yte, p_te, yerr=s_te, fmt="o", ms=5, color=ORANGE, ecolor=ORANGE,
            elinewidth=1, alpha=0.95, mec="white", mew=0.8,
            label="Test (±1σ tree spread)")
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
ax.set_xlabel("DFT E$_{hull}$ (meV/atom)"); ax.set_ylabel("RF predicted E$_{hull}$ (meV/atom)")
ax.set_title("Random forest parity", color=INK, loc="left", fontsize=11)
ax.text(0.97, 0.04, f"Test: MAE {m['MAE']:.1f}  RMSE {m['RMSE']:.1f}  R² {m['R2']:.3f}\n"
        f"GPR:  MAE {GPR['MAE']}  RMSE {GPR['RMSE']}  R² {GPR['R2']}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK,
        family="monospace")
ax.legend(loc="upper left", frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / "rf_parity.png"); plt.close(fig)

top = imp.head(20)[::-1]
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.barh(top.index, top.values, color=BLUE, height=0.7)
ax.set_xlabel("Mean decrease in impurity"); ax.grid(axis="y", visible=False)
ax.set_title("Random forest feature importances (top 20 of 50)", color=INK, loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "rf_feature_importance.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4.5))
mx = max(s_te.max(), err.max()) * 1.08
xs = np.linspace(0, mx, 50)
ax.fill_between(xs, 0, xs, color=GRID, alpha=0.6, lw=0)
ax.plot(xs, xs, color=MUTED, lw=1, ls="--"); ax.plot(xs, 2 * xs, color=MUTED, lw=1, ls=":")
ax.scatter(s_te, err, s=30, color=ORANGE, lw=0.8, edgecolor="white")
ax.text(mx * 0.97, mx * 0.86, "|error| = σ", ha="right", va="top", fontsize=8, color=MUTED)
ax.text(mx * 0.40, mx * 0.93, "|error| = 2σ", ha="right", va="top", fontsize=8, color=MUTED)
ax.set_xlim(0, mx); ax.set_ylim(0, mx)
ax.set_xlabel("Tree-spread σ (meV/atom)"); ax.set_ylabel("|Actual error| on test (meV/atom)")
ax.set_title(f"Uncertainty vs error (test, Spearman ρ = {rho:.2f})", color=INK, loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "rf_uncertainty.png"); plt.close(fig)

print(json.dumps(results, indent=2))
