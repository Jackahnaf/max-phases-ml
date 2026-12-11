"""Shared data loading and FIXED-hyperparameter models for the comparison suite.

Hyperparameters come from the earlier Longleaf searches (no re-search here):
  GPR  Park 2024 Table 1: Const(1,(1e-3,1e3)) x Matern(ARD, nu=1.5) + White, no scaling,
       normalize_y=False, random_state=10; 40 restarts for final fits (results_12144026)
  RF   max_features=0.5, min_samples_leaf=1, max_depth=None (results_11789004)
  XGB  best row of xgb_search.csv, 5000 trees (results_11799051)
  NN   Optuna best (results_11824681): 4 layers, width 207, shrink 0.75, GELU, dropout 0.111,
       AdamW lr 1.05e-3, wd 0.0933, batch 16, Huber(0.1195), 131 epochs, deep ensemble
Every model: m.fit(X, y); mu, sigma = m.predict(X)   (sigma is None for XGB)

Env knobs (refit = the many fits inside CV / learning curves; final = fits on all 465):
  GPR_RESTARTS (refit, default 3)     GPR_RESTARTS_FINAL (default 40)
  NN_ENSEMBLE  (refit, default 5)     NN_ENSEMBLE_FINAL  (default 10)
  RF_TREES     (refit, default 500)   RF_TREES_FINAL     (default 1000)
  SMOKE=1      tiny settings for a quick functional test only
"""
import copy, os, re, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SMOKE = os.environ.get("SMOKE", "0") == "1"
NJ = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
THRESH = 50.0
SEED = 0
MODELS = ["gpr", "rf", "xgb", "nn"]
LABEL = {"gpr": "GPR", "rf": "RF", "xgb": "XGBoost", "nn": "NN ensemble"}
COLOR = {"gpr": "#257de0", "rf": "#2e9e5b", "xgb": "#f47230", "nn": "#8a4fd8"}
ENV = lambda k, d: int(os.environ.get(k, d))

XGB_PARAMS = dict(learning_rate=0.008137819571800873, max_depth=3,
                  min_child_weight=6.4247433841736825, reg_alpha=1.48606599177693,
                  reg_lambda=0.08388578664496979, subsample=0.5719126361354617,
                  colsample_bytree=0.8242298911419406)
XGB_TREES = 5000
NN_PARAMS = dict(n_layers=4, width=207, shrink=0.75, activation="gelu",
                 dropout=0.11086876844849278, lr=0.001051098230414813,
                 weight_decay=0.09329217982015374, batch_size=16, loss="huber",
                 huber_delta=0.11951302826073953)
NN_EPOCHS, NN_N_REF = 131, 465   # epochs chosen by CV at n = 465


# ----------------------------------------------------------------------------- data
def a_elements(formula):
    """Ti3A1xA2(1-x)C2 -> sorted tuple of A elements, e.g. ('Au', 'Sn')."""
    return tuple(sorted(set(re.findall(r"[A-Z][a-z]?", formula[3:-2]))))


def load(data_dir):
    d = Path(data_dir)
    tr = pd.read_csv(d / "max_465_train.csv")
    te = pd.read_csv(d / "max_40_test.csv")
    new = pd.read_csv(d / "max_2020_predict.csv")
    feats = [c for c in tr.columns if c not in ("No", "Formula", "E_hull")]
    assert len(feats) == 50 and not set(tr.No) & set(te.No)
    for df in (tr, te, new):
        df["A_set"] = df.Formula.map(a_elements)
        df["A_pair"] = df.A_set.map("-".join)
    if SMOKE:
        tr = tr.sample(120, random_state=0).reset_index(drop=True)
        new = new.sample(200, random_state=0).reset_index(drop=True)
    return tr, te, new, feats


def pooled(tr, te):
    """Train + test (505 rows) for CV-style analyses; is_test marks the fixed 40."""
    return pd.concat([tr.assign(is_test=False), te.assign(is_test=True)], ignore_index=True)


ONEHOTS = lambda feats: feats[17:46]
ARRANGE = lambda feats: feats[46:]
PCS = lambda feats: feats[:17]


def group_folds(groups, k, seed):
    """Balanced GroupKFold with shuffling (version independent)."""
    groups = np.asarray(groups)
    u, cnt = np.unique(groups, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(u))
    size, fold_of = np.zeros(k), {}
    for i in sorted(order, key=lambda i: -cnt[i]):   # biggest groups first
        f = int(np.argmin(size)); fold_of[u[i]] = f; size[f] += cnt[i]
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != j)[0], np.where(f == j)[0]) for j in range(k)]


def metrics(y, p):
    e = p - y
    ss = ((y - y.mean()) ** 2).sum()
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "R2": float(1 - (e ** 2).sum() / ss) if ss > 0 else float("nan"),
            "stable_acc": float(((y <= THRESH) == (p <= THRESH)).mean()), "n": int(len(y))}


# ----------------------------------------------------------------------------- models
class GPR:
    def __init__(self, restarts):
        self.restarts = restarts

    def fit(self, X, y):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel
        D = X.shape[1]
        k = C(1.0, (1e-3, 1e3)) * Matern(np.ones(D), (1e-3, 1e3), nu=1.5) + WhiteKernel(1.0, (1e-3, 1e3))
        self.m = GaussianProcessRegressor(k, n_restarts_optimizer=self.restarts,
                                          normalize_y=False, random_state=10).fit(X, y)
        return self

    def predict(self, X):
        out = [self.m.predict(X[i:i + 20000], return_std=True) for i in range(0, len(X), 20000)]
        return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])

    def native_importance(self, feats):
        ls = self.m.kernel_.k1.k2.length_scale
        return pd.Series(1.0 / np.asarray(ls), index=feats, name="inverse_length_scale")


class RF:
    def __init__(self, trees):
        self.trees = trees

    def fit(self, X, y):
        from sklearn.ensemble import RandomForestRegressor
        self.m = RandomForestRegressor(self.trees, max_features=0.5, min_samples_leaf=1,
                                       max_depth=None, random_state=SEED, n_jobs=NJ).fit(X, y)
        return self

    def predict(self, X):
        allp = np.stack([t.predict(X) for t in self.m.estimators_])
        return allp.mean(0), allp.std(0)

    def native_importance(self, feats):
        return pd.Series(self.m.feature_importances_, index=feats, name="impurity")


class XGB:
    def __init__(self, trees):
        self.trees = trees

    def fit(self, X, y):
        import xgboost as xgb
        self.m = xgb.XGBRegressor(n_estimators=self.trees, objective="reg:squarederror",
                                  tree_method="hist", n_jobs=NJ, random_state=SEED,
                                  **XGB_PARAMS).fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict(X).astype(float), None

    def native_importance(self, feats):
        g = self.m.get_booster().get_score(importance_type="gain")
        s = pd.Series({f: g.get(f"f{i}", g.get(f, 0.0)) for i, f in enumerate(feats)}, name="gain")
        return s / s.sum()


class NN:
    """Deep ensemble of MLPs with the tuned settings. Epochs are scaled so the number of
    optimizer steps matches the tuned run (131 epochs at n=465); capped at 3000."""
    def __init__(self, members, epochs=None):
        self.members, self.epochs = members, epochs

    def _net(self, n_in):
        import torch.nn as nn
        acts = {"relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU, "tanh": nn.Tanh}
        p, layers, d = NN_PARAMS, [], n_in
        for i in range(p["n_layers"]):
            w = max(8, int(round(p["width"] * p["shrink"] ** i)))
            layers += [nn.Linear(d, w), acts[p["activation"]]()]
            if p["dropout"] > 0:
                layers.append(nn.Dropout(p["dropout"]))
            d = w
        return nn.Sequential(*layers, nn.Linear(d, 1))

    def fit(self, X, y):
        import torch, torch.nn as nn
        torch.set_num_threads(NJ)
        p = NN_PARAMS
        self.mx, self.sx = X.mean(0), X.std(0)
        self.sx[self.sx < 1e-8] = 1.0   # constant column (e.g. held-out element one-hot)
        self.my, self.sy = float(y.mean()), float(y.std() + 1e-8)
        Xt = torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)
        yt = torch.tensor((y - self.my) / self.sy, dtype=torch.float32)
        epochs = self.epochs or min(3000, int(round(NN_EPOCHS * NN_N_REF / len(X))))
        lossf = nn.HuberLoss(delta=p["huber_delta"]) if p["loss"] == "huber" else nn.MSELoss()
        self.nets = []
        for s in range(self.members):
            torch.manual_seed(5000 + s)
            net = self._net(X.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
            g = torch.Generator().manual_seed(5000 + s)
            for _ in range(epochs):
                net.train()
                perm = torch.randperm(len(Xt), generator=g)
                for i in range(0, len(Xt), p["batch_size"]):
                    idx = perm[i:i + p["batch_size"]]
                    if len(idx) < 2:
                        continue
                    opt.zero_grad()
                    lossf(net(Xt[idx]).squeeze(1), yt[idx]).backward()
                    opt.step()
            net.eval(); self.nets.append(net)
        return self

    def predict(self, X):
        import torch
        Xt = torch.tensor((X - self.mx) / self.sx, dtype=torch.float32)
        with torch.no_grad():
            allp = np.stack([n(Xt).numpy().ravel() * self.sy + self.my for n in self.nets])
        return allp.mean(0), allp.std(0)

    def native_importance(self, feats):
        return None


def make_model(name, final=False):
    if SMOKE:
        return {"gpr": lambda: GPR(0), "rf": lambda: RF(50), "xgb": lambda: XGB(200),
                "nn": lambda: NN(2, epochs=5)}[name]()
    if name == "gpr":
        return GPR(ENV("GPR_RESTARTS_FINAL", 40) if final else ENV("GPR_RESTARTS", 3))
    if name == "rf":
        return RF(ENV("RF_TREES_FINAL", 1000) if final else ENV("RF_TREES", 500))
    if name == "xgb":
        return XGB(XGB_TREES)
    if name == "nn":
        return NN(ENV("NN_ENSEMBLE_FINAL", 10) if final else ENV("NN_ENSEMBLE", 5))
    raise ValueError(name)


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "figure.dpi": 150, "axes.edgecolor": "#6b6b6b"})
    return plt
