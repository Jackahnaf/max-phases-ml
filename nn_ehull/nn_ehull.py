"""PyTorch neural network (MLP) for E_hull (meV/atom) of Ti3(A1,A2)C2 MAX phases.

Same task as rf_ehull.py / xgb_ehull.py:
  train on max_465_train.csv, score ONCE on max_40_test.csv, predict max_2020_predict.csv.

Tuning (training rows only):
  Optuna TPE search over layers, width, activation, dropout, learning rate,
  weight decay, batch size. Each trial is scored by 5-fold CV. Inside every
  fold the feature/target scalers are fit on the training part of that fold
  only, and training early-stops on the fold's validation MAE (this also picks
  the number of epochs, like early stopping picks n_trees in xgb_ehull.py).
  Unpromising trials are pruned after each fold.

Final model:
  Deep ensemble of N_ENSEMBLE networks (different seeds) trained on all 465
  rows for the CV-chosen number of epochs. Prediction = ensemble mean,
  uncertainty sigma = ensemble std.

Run: python nn_ehull.py <data_dir> <out_dir>
Env: N_TRIALS (default 150), N_ENSEMBLE (default 10), SLURM_CPUS_PER_TASK.
"""
import copy, json, os, sys, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
N_TRIALS = int(os.environ.get("N_TRIALS", 150))
N_ENSEMBLE = int(os.environ.get("N_ENSEMBLE", 10))
NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
SEED, THRESH, PATIENCE = 0, 50.0, 150
MAX_EPOCHS = int(os.environ.get("MAX_EPOCHS", 3000))
REF = {"GPR": (5.1, 7.5, 0.964, 24), "RF": (11.1, 15.6, 0.843, 22)}
torch.set_num_threads(NJ)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ACTS = {"relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU, "tanh": nn.Tanh}

train = pd.read_csv(DATA / "max_465_train.csv")
test = pd.read_csv(DATA / "max_40_test.csv")
new = pd.read_csv(DATA / "max_2020_predict.csv")
FEATS = [c for c in train.columns if c not in ("No", "Formula", "E_hull")]
assert len(FEATS) == 50 and not set(train.No) & set(test.No)
Xtr, ytr = train[FEATS].values.astype(np.float32), train.E_hull.values.astype(np.float32)
Xte, yte = test[FEATS].values.astype(np.float32), test.E_hull.values.astype(np.float32)
Xnew = new[FEATS].values.astype(np.float32)
folds = list(KFold(5, shuffle=True, random_state=SEED).split(Xtr))


# --- Model and training ----------------------------------------------------
def make_net(p, n_in):
    layers, d = [], n_in
    for i in range(p["n_layers"]):
        w = max(8, int(round(p["width"] * p["shrink"] ** i)))  # optional funnel
        layers += [nn.Linear(d, w), ACTS[p["activation"]]()]
        if p["dropout"] > 0:
            layers.append(nn.Dropout(p["dropout"]))
        d = w
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


class Scaled:
    """Scalers fit on the given training rows only (X and y standardized)."""
    def __init__(self, X, y):
        self.sx = StandardScaler().fit(X)
        self.mu, self.sd = float(y.mean()), float(y.std() + 1e-8)

    def x(self, X):
        return torch.tensor(self.sx.transform(X), dtype=torch.float32, device=DEV)

    def y(self, y):
        return torch.tensor((y - self.mu) / self.sd, dtype=torch.float32, device=DEV)

    def inv(self, t):
        return t.detach().cpu().numpy().ravel() * self.sd + self.mu


def fit(p, X, y, seed, Xval=None, yval=None, epochs=MAX_EPOCHS):
    """Train one net. With a validation set: early stopping on val MAE,
    returns (model, scaler, best_epoch, best_val_mae). Without: fixed epochs."""
    torch.manual_seed(seed); np.random.seed(seed)
    sc = Scaled(X, y)
    Xt, yt = sc.x(X), sc.y(y)
    net = make_net(p, X.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    lossf = nn.HuberLoss(delta=p["huber_delta"]) if p["loss"] == "huber" else nn.MSELoss()
    n, bs = len(Xt), p["batch_size"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    if Xval is not None:
        Xv = sc.x(Xval)
    best, best_ep, best_state = np.inf, 0, None
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n, generator=g).to(DEV)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = lossf(net(Xt[idx]).squeeze(1), yt[idx])
            loss.backward()
            opt.step()
        if Xval is not None:
            net.eval()
            with torch.no_grad():
                mae = float(np.abs(sc.inv(net(Xv)) - yval).mean())
            if mae < best - 1e-4:
                best, best_ep, best_state = mae, ep, copy.deepcopy(net.state_dict())
            elif ep - best_ep >= PATIENCE:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net, sc, best_ep, best


def predict(net, sc, X):
    with torch.no_grad():
        return sc.inv(net(sc.x(X)))


# --- Optuna search (training data only) -------------------------------------
def suggest(trial):
    p = {"n_layers": trial.suggest_int("n_layers", 1, 4),
         "width": trial.suggest_int("width", 16, 512, log=True),
         "shrink": trial.suggest_categorical("shrink", [1.0, 0.75, 0.5]),
         "activation": trial.suggest_categorical("activation", list(ACTS)),
         "dropout": trial.suggest_float("dropout", 0.0, 0.5),
         "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
         "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True),
         "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64, 128]),
         "loss": trial.suggest_categorical("loss", ["mse", "huber"])}
    p["huber_delta"] = (trial.suggest_float("huber_delta", 0.1, 2.0, log=True)
                        if p["loss"] == "huber" else 1.0)
    return p


def objective(trial):
    p = suggest(trial)
    maes, eps = [], []
    for k, (tr, va) in enumerate(folds):
        _, _, ep, mae = fit(p, Xtr[tr], ytr[tr], SEED + k, Xtr[va], ytr[va])
        maes.append(mae); eps.append(ep)
        trial.report(float(np.mean(maes)), k)
        if trial.should_prune():
            raise optuna.TrialPruned()
    trial.set_user_attr("cv_mae_std", float(np.std(maes)))
    trial.set_user_attr("epochs", int(np.median(eps)))
    return float(np.mean(maes))


t0 = time.time()
optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(
    direction="minimize",
    sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=25),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=15, n_warmup_steps=1))


def log(study, trial):
    v = "pruned" if trial.value is None else f"cv MAE {trial.value:6.2f}"
    print(f"{trial.number + 1:3d}/{N_TRIALS}  {v}  best {study.best_value:6.2f}  "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)


study.optimize(objective, n_trials=N_TRIALS, callbacks=[log])
study.trials_dataframe().sort_values("value").to_csv(OUT / "nn_search.csv", index=False)
bt = study.best_trial
best = {**bt.params}
best.setdefault("huber_delta", 1.0)
n_epochs = int(bt.user_attrs["epochs"])
print("Best:", best, "epochs", n_epochs, flush=True)

# --- Out-of-fold predictions + learning curve with best settings ------------
cv_pred = np.zeros_like(ytr)
for k, (tr, va) in enumerate(folds):
    preds = [predict(*fit(best, Xtr[tr], ytr[tr], 1000 + 37 * k + s, epochs=n_epochs)[:2], Xtr[va])
             for s in range(min(N_ENSEMBLE, 5))]
    cv_pred[va] = np.mean(preds, axis=0)


def curve_run(tr, va, seed, epochs):
    """Per-epoch train/val MAE for the learning-curve plot."""
    torch.manual_seed(seed)
    sc = Scaled(Xtr[tr], ytr[tr]); Xt, yt, Xv = sc.x(Xtr[tr]), sc.y(ytr[tr]), sc.x(Xtr[va])
    net = make_net(best, Xtr.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=best["lr"], weight_decay=best["weight_decay"])
    lossf = nn.HuberLoss(delta=best["huber_delta"]) if best["loss"] == "huber" else nn.MSELoss()
    g = torch.Generator(device="cpu").manual_seed(seed)
    trc, vac = [], []
    for _ in range(epochs):
        net.train(); perm = torch.randperm(len(Xt), generator=g).to(DEV)
        for i in range(0, len(Xt), best["batch_size"]):
            idx = perm[i:i + best["batch_size"]]
            if len(idx) < 2:
                continue
            opt.zero_grad(); lossf(net(Xt[idx]).squeeze(1), yt[idx]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            trc.append(np.abs(sc.inv(net(Xt)) - ytr[tr]).mean())
            vac.append(np.abs(sc.inv(net(Xv)) - ytr[va]).mean())
    return np.array(trc), np.array(vac)


curve_ep = int(n_epochs * 2) + 100
cur = [curve_run(tr, va, SEED + k, curve_ep) for k, (tr, va) in enumerate(folds)]
curve_tr = np.mean([c[0] for c in cur], 0); curve_va = np.mean([c[1] for c in cur], 0)

# --- Final ensemble on all 465 rows, then the one test score ----------------
ens = [fit(best, Xtr, ytr, 5000 + s, epochs=n_epochs)[:2] for s in range(N_ENSEMBLE)]


def ens_stats(X):
    allp = np.stack([predict(n, s, X) for n, s in ens])
    return allp.mean(0), allp.std(0)


p_te, s_te = ens_stats(Xte)
p_new, s_new = ens_stats(Xnew)


def metrics(y, p):
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": float(r2_score(y, p))}


ts, ps = yte <= THRESH, p_te <= THRESH
cls = {"n_stable_true": int(ts.sum()), "stable_correct": int((ts & ps).sum()),
       "unstable_true": int((~ts).sum()), "unstable_correct": int((~ts & ~ps).sum()),
       "false_stable": int((~ts & ps).sum())}
err = np.abs(yte - p_te)
rho, rho_p = spearmanr(s_te, err)
unc = {"spearman_rho_sigma_vs_abs_error": float(rho), "p_value": float(rho_p),
       "frac_within_1sigma": float((err <= s_te).mean()),
       "frac_within_2sigma": float((err <= 2 * s_te).mean()),
       "mean_sigma": float(s_te.mean()), "mean_abs_error": float(err.mean())}

res = {"best_params": best, "epochs": n_epochs, "n_trials": N_TRIALS,
       "n_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
       "best_cv5_mae_search": float(bt.value), "n_ensemble": N_ENSEMBLE,
       "cv5_train": metrics(ytr, cv_pred), "test": metrics(yte, p_te),
       "stability_classification_test": cls, "uncertainty_test": unc,
       "reference": REF, "device": str(DEV), "runtime_min": round((time.time() - t0) / 60, 1),
       "predict_2020": {"n": len(new), "n_pred_le_50": int((p_new <= THRESH).sum()),
                        "n_pred_le_0": int((p_new <= 0).sum())}}
(OUT / "nn_results.json").write_text(json.dumps(res, indent=2))
pd.DataFrame({"No": test.No, "Formula": test.Formula, "E_hull_DFT": yte,
              "E_hull_NN": p_te.round(2), "sigma_ensemble": s_te.round(2),
              "abs_error": err.round(2)}).to_csv(OUT / "nn_test_predictions.csv", index=False)
pd.DataFrame({"No": new.No, "Formula": new.Formula, "E_hull_NN": p_new.round(2),
              "sigma_ensemble": s_new.round(2), "stable_or_metastable": p_new <= THRESH}
             ).sort_values("E_hull_NN").to_csv(OUT / "nn_predict_2020.csv", index=False)
for i, (n, s) in enumerate(ens):  # saved so the ensemble can be reused without retraining
    torch.save({"state_dict": n.state_dict(), "params": best, "x_mean": s.sx.mean_,
                "x_scale": s.sx.scale_, "y_mu": s.mu, "y_sd": s.sd, "feats": FEATS},
               OUT / f"nn_member_{i}.pt")

# --- Plots -------------------------------------------------------------------
BLUE, ORANGE, MUTED, GRID = "#257de0", "#f47230", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "figure.dpi": 150})
m = res["test"]
lo = min(ytr.min(), yte.min(), cv_pred.min()) - 10
hi = max(ytr.max(), yte.max(), cv_pred.max()) + 10
fig, ax = plt.subplots(figsize=(5.2, 5))
ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--")
ax.axhline(THRESH, color=GRID, lw=1, zorder=0); ax.axvline(THRESH, color=GRID, lw=1, zorder=0)
ax.scatter(ytr, cv_pred, s=14, color=BLUE, alpha=0.45, lw=0, label="Train (5-fold CV)")
ax.errorbar(yte, p_te, yerr=s_te, fmt="o", ms=5, color=ORANGE, ecolor=ORANGE, elinewidth=1,
            mec="white", mew=0.8, label="Test (±1σ ensemble)")
ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal",
       xlabel="DFT E$_{hull}$ (meV/atom)", ylabel="NN predicted E$_{hull}$ (meV/atom)")
ax.set_title("Neural network parity", loc="left")
ax.text(0.97, 0.04, f"Test: MAE {m['MAE']:.1f}  RMSE {m['RMSE']:.1f}  R² {m['R2']:.3f}\n"
        f"GPR:  MAE 5.1  RMSE 7.5  R² 0.964", transform=ax.transAxes,
        ha="right", va="bottom", fontsize=8.5, family="monospace")
ax.legend(loc="upper left", frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / "nn_parity.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4.5))
mx = max(s_te.max(), err.max()) * 1.08
xs = np.linspace(0, mx, 50)
ax.fill_between(xs, 0, xs, color=GRID, alpha=0.6, lw=0)
ax.plot(xs, xs, color=MUTED, lw=1, ls="--"); ax.plot(xs, 2 * xs, color=MUTED, lw=1, ls=":")
ax.scatter(s_te, err, s=30, color=ORANGE, lw=0.8, edgecolor="white")
ax.set(xlim=(0, mx), ylim=(0, mx), xlabel="Ensemble σ (meV/atom)",
       ylabel="|Actual error| on test (meV/atom)")
ax.set_title(f"Uncertainty vs error (test, Spearman ρ = {rho:.2f})", loc="left")
fig.tight_layout(); fig.savefig(OUT / "nn_uncertainty.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot(np.arange(1, curve_ep + 1), curve_tr, color=BLUE, label="Train folds")
ax.plot(np.arange(1, curve_ep + 1), curve_va, color=ORANGE, label="Validation folds")
ax.axvline(n_epochs, color=MUTED, ls="--", lw=1)
ax.text(n_epochs, ax.get_ylim()[1] * 0.9, f"  early stop: {n_epochs} epochs", fontsize=8)
ax.set(xlabel="Epoch", ylabel="MAE (meV/atom)")
ax.set_title("5-fold CV learning curve, best settings", loc="left")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT / "nn_learning_curve.png"); plt.close(fig)

print(json.dumps(res, indent=2))
