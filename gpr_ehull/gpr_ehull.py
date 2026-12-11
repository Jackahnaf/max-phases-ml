"""Gaussian process regression for E_hull (meV/atom) of Ti3(A1,A2)C2 MAX phases.

Recreates the GPR baseline from "MAX Phase ML Project" (slides 5-6), using the
GPR settings in Park et al., ACS Nano 18, 29678 (2024), Table 1:
  GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=40,
                           normalize_y=False, random_state=10)
  kernel = ConstantKernel(1.0, (1e-3, 1e3))
           * Matern([1.0]*D, [(1e-3, 1e3)]*D, nu=1.5)     # ARD
           + WhiteKernel(1.0, (1e-3, 1e3))
Inputs are the 50 descriptors as given (PCA components + one-hots + arrangement
features); the paper describes no extra feature scaling, so none is applied.
Deck reports test MAE 5.1, RMSE 7.5, R2 0.964, 24/24 stable correct.

Inputs (data_dir): max_465_train.csv, max_40_test.csv, max_2020_predict.csv
Run:  python gpr_ehull.py [data_dir] [out_dir]
Env:  N_RESTARTS     final-fit optimizer restarts (default 40, as in the paper)
      CV_RESTARTS    restarts for the 5-fold CV fits used in the parity plot (default 5)
      SCALE_X=1      standardize features first (off by default; paper has none)
      NORMALIZE_Y=1  normalize_y=True (off by default; paper has False)
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (RBF, ConstantKernel as C, Matern,
                                              RationalQuadratic, WhiteKernel)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/mnt/project-files")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else DATA / "gpr_ehull"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 0
THRESH = 50.0  # meV/atom: stable or metastable if E_hull <= 50
N_RESTARTS = int(os.environ.get("N_RESTARTS", 40))
CV_RESTARTS = int(os.environ.get("CV_RESTARTS", 5))
SCALE_X = os.environ.get("SCALE_X", "0") == "1"
NORMALIZE_Y = os.environ.get("NORMALIZE_Y", "0") == "1"
PAPER_SEED = 10
GPR_DECK = {"MAE": 5.1, "RMSE": 7.5, "R2": 0.964}
t0 = time.time()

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
Xtr_raw, ytr = train[FEATS].values.astype(float), train.E_hull.values.astype(float)
Xte_raw, yte = test[FEATS].values.astype(float), test.E_hull.values.astype(float)
D = len(FEATS)


def make_kernel():
    return (C(1.0, (1e-3, 1e3)) * Matern(np.ones(D), (1e-3, 1e3), nu=1.5)
            + WhiteKernel(1.0, (1e-3, 1e3)))


def make_gpr(restarts):
    return GaussianProcessRegressor(kernel=make_kernel(), n_restarts_optimizer=restarts,
                                    normalize_y=NORMALIZE_Y, random_state=PAPER_SEED)


def prep(fit_X, *others):
    if not SCALE_X:
        return (fit_X, *others)
    sc = StandardScaler().fit(fit_X)
    return tuple(sc.transform(x) for x in (fit_X, *others))


def metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


# --- 5-fold CV on the training set (only for the train points in the parity plot)
cv_pred = np.zeros_like(ytr)
for k, (tr, va) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(Xtr_raw)):
    a_, b_ = prep(Xtr_raw[tr], Xtr_raw[va])
    cv_pred[va] = make_gpr(CV_RESTARTS).fit(a_, ytr[tr]).predict(b_)
    print(f"[{time.time() - t0:6.0f}s] CV fold {k + 1}/5 done", flush=True)

# --- Final fit on all 465 (paper settings) -----------------------------------
Xtr, Xte, Xnew = prep(Xtr_raw, Xte_raw, pred_set[FEATS].values.astype(float))
gpr = make_gpr(N_RESTARTS).fit(Xtr, ytr)
print(f"[{time.time() - t0:6.0f}s] final fit done: {gpr.kernel_}", flush=True)
p_te, s_te = gpr.predict(Xte, return_std=True)

true_stab, pred_stab = yte <= THRESH, p_te <= THRESH
cls = {"n_stable_true": int(true_stab.sum()),
       "stable_correct": int((true_stab & pred_stab).sum()),
       "unstable_true": int((~true_stab).sum()),
       "unstable_correct": int((~true_stab & ~pred_stab).sum()),
       "false_stable": int((~true_stab & pred_stab).sum())}

err = np.abs(yte - p_te)
rho, rho_p = spearmanr(s_te, err)
unc = {"spearman_rho_sigma_vs_abs_error": float(rho), "p_value": float(rho_p),
       "frac_within_1sigma": float((err <= s_te).mean()),
       "frac_within_2sigma": float((err <= 2 * s_te).mean()),
       "mean_sigma": float(s_te.mean()), "mean_abs_error": float(err.mean())}

# ARD relevance = 1 / length scale (kernel_ = Constant*Matern + White)
ls = np.atleast_1d(gpr.kernel_.k1.k2.length_scale)
imp = pd.Series(1.0 / ls, index=FEATS).sort_values(ascending=False)
imp.rename("inverse_length_scale").to_csv(OUT / "gpr_feature_importances.csv")

results = {
    "kernel": "Constant * Matern(nu=1.5, ARD) + White  (Park 2024, Table 1)",
    "scale_X": SCALE_X, "normalize_y": NORMALIZE_Y, "random_state": PAPER_SEED,
    "fitted_kernel": str(gpr.kernel_),
    "log_marginal_likelihood": float(gpr.log_marginal_likelihood_value_),
    "noise_std_meV": float(np.sqrt(gpr.kernel_.k2.noise_level)),
    "n_restarts": N_RESTARTS, "cv_restarts": CV_RESTARTS,
    "cv5_train": metrics(ytr, cv_pred), "test": metrics(yte, p_te),
    "gpr_deck_reference": GPR_DECK,
    "stability_classification_test": cls, "uncertainty_test": unc,
}
results["top10_inverse_length_scales"] = imp.head(10).round(4).to_dict()

pd.DataFrame({"No": test.No, "Formula": test.Formula, "E_hull_DFT": yte,
              "E_hull_GPR": p_te.round(2), "sigma_gpr": s_te.round(2),
              "abs_error": err.round(2)}).to_csv(OUT / "gpr_test_predictions.csv", index=False)

# --- 2,020 uncomputed structures ------------------------------------------
p_new, s_new = gpr.predict(Xnew, return_std=True)
newdf = pd.DataFrame({"No": pred_set.No, "Formula": pred_set.Formula,
                      "E_hull_GPR": p_new.round(2), "sigma_gpr": s_new.round(2),
                      "stable_or_metastable": p_new <= THRESH})
newdf.sort_values("E_hull_GPR").to_csv(OUT / "gpr_predict_2020.csv", index=False)
# Active-learning step 3 from slide 5: next 40 by highest sigma
newdf.sort_values("sigma_gpr", ascending=False).head(40).to_csv(
    OUT / "gpr_next40_by_sigma.csv", index=False)
results["predict_2020"] = {"n": len(newdf),
                           "n_pred_le_50": int((p_new <= THRESH).sum()),
                           "n_pred_le_0": int((p_new <= 0).sum()),
                           "mean_sigma": float(s_new.mean())}
results["runtime_min"] = round((time.time() - t0) / 60, 2)
(OUT / "gpr_results.json").write_text(json.dumps(results, indent=2))

# --- Plots ----------------------------------------------------------------
m = results["test"]
lo = min(ytr.min(), yte.min(), cv_pred.min()) - 10
hi = max(ytr.max(), yte.max(), cv_pred.max()) + 10
fig, ax = plt.subplots(figsize=(5.2, 5))
ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--", zorder=1)
ax.axhline(THRESH, color=GRID, lw=1, zorder=0); ax.axvline(THRESH, color=GRID, lw=1, zorder=0)
ax.scatter(ytr, cv_pred, s=14, color=BLUE, alpha=0.45, lw=0, label="Train (5-fold CV)")
ax.errorbar(yte, p_te, yerr=s_te, fmt="o", ms=5, color=ORANGE, ecolor=ORANGE,
            elinewidth=1, alpha=0.95, mec="white", mew=0.8, label="Test (±1σ GPR)")
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
ax.set_xlabel("DFT E$_{hull}$ (meV/atom)"); ax.set_ylabel("GPR predicted E$_{hull}$ (meV/atom)")
ax.set_title(f"GPR parity (Matern 1.5 ARD)", color=INK, loc="left", fontsize=11)
ax.text(0.97, 0.04, f"Test: MAE {m['MAE']:.1f}  RMSE {m['RMSE']:.1f}  R² {m['R2']:.3f}\n"
        f"Deck: MAE {GPR_DECK['MAE']}  RMSE {GPR_DECK['RMSE']}  R² {GPR_DECK['R2']}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK,
        family="monospace")
ax.legend(loc="upper left", frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / "gpr_parity.png"); plt.close(fig)

top = imp.head(20)[::-1]
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.barh(top.index, top.values, color=BLUE, height=0.7)
ax.set_xlabel("1 / ARD length scale")
ax.grid(axis="y", visible=False)
ax.set_title("GPR feature relevance (top 20 of 50)", color=INK, loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "gpr_feature_importance.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4.5))
mx = max(s_te.max(), err.max()) * 1.08
xs = np.linspace(0, mx, 50)
ax.fill_between(xs, 0, xs, color=GRID, alpha=0.6, lw=0)
ax.plot(xs, xs, color=MUTED, lw=1, ls="--"); ax.plot(xs, 2 * xs, color=MUTED, lw=1, ls=":")
ax.scatter(s_te, err, s=30, color=ORANGE, lw=0.8, edgecolor="white")
ax.text(mx * 0.97, mx * 0.86, "|error| = σ", ha="right", va="top", fontsize=8, color=MUTED)
ax.text(mx * 0.40, mx * 0.93, "|error| = 2σ", ha="right", va="top", fontsize=8, color=MUTED)
ax.set_xlim(0, mx); ax.set_ylim(0, mx)
ax.set_xlabel("GPR predictive σ (meV/atom)"); ax.set_ylabel("|Actual error| on test (meV/atom)")
ax.set_title(f"Uncertainty vs error (test, Spearman ρ = {rho:.2f})", color=INK, loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "gpr_uncertainty.png"); plt.close(fig)

print(json.dumps(results, indent=2))
