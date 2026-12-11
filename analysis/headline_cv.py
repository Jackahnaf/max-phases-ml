"""Headline CV: formula-grouped K-fold vs random K-fold on the pooled 505 rows.

Many formulas appear several times with different A-site arrangements (354 formulas in the
465 training rows; 17 of the 40 test formulas also appear in training). A random split puts
sibling arrangements of the same formula on both sides, so it measures interpolation between
near-duplicates. Grouping folds by Formula keeps every arrangement of a formula together, which
is the honest number for "predict a composition we have not computed".

  random  : KFold(5, shuffle) repeated R times (seeds 0..R-1)
  formula : GroupKFold(5) by Formula, balanced + shuffled, repeated R times (seeds 0..R-1)
Per-fold MAE/RMSE/R2/stable accuracy are written, so the summary reports mean +- std over folds.

Models: gpr rf xgb nn (fixed settings in common.py) and xgb_retuned (params + n_trees written
by xgb_cap.py to <out_root>/xgb_cap/xgb_retuned_params.json; run xgb_cap.py first).

Run: python headline_cv.py <data_dir> <out_root> <model>
Env: CV_REPEATS (default 3), CV_FOLDS (default 5), plus the knobs in common.py (SMOKE=1 for a test)
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from common import load, pooled, make_model, group_folds, metrics, XGB, NJ, SEED, SMOKE

data, root, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
out = root / "headline_cv"
out.mkdir(parents=True, exist_ok=True)
R = int(os.environ.get("CV_REPEATS", 1 if SMOKE else 3))
K = int(os.environ.get("CV_FOLDS", 5))


class XGBRetuned(XGB):
    """XGBoost with the params/n_trees chosen by xgb_cap.py (no early stopping at refit)."""
    def __init__(self, path):
        cfg = json.loads(Path(path).read_text())
        self.params, self.trees = cfg["params"], int(cfg["n_trees"])

    def fit(self, X, y):
        import xgboost as xgb
        self.m = xgb.XGBRegressor(n_estimators=self.trees, objective="reg:squarederror",
                                  tree_method="hist", n_jobs=NJ, random_state=SEED,
                                  **self.params).fit(X, y)
        return self


def build():
    if name == "xgb_retuned":
        return XGBRetuned(root / "xgb_cap" / "xgb_retuned_params.json")
    return make_model(name)


tr, te, _, F = load(data)
P = pooled(tr, te)
X, y = P[F].values.astype(float), P.E_hull.values
print(f"{name}: {len(P)} rows, {P.Formula.nunique()} formulas, {R} repeats x {K} folds", flush=True)

splits = []
for r in range(R):
    splits += [("random", r, k, a, b) for k, (a, b) in
               enumerate(KFold(K, shuffle=True, random_state=r).split(X))]
    splits += [("formula", r, k, a, b) for k, (a, b) in enumerate(group_folds(P.Formula, K, r))]

fold_rows, pred_rows, t0 = [], [], time.time()
for split, r, k, a, b in splits:
    if split == "formula":
        assert not set(P.Formula.values[a]) & set(P.Formula.values[b])   # no formula leaks
    mu, sd = build().fit(X[a], y[a]).predict(X[b])
    m = metrics(y[b], mu)
    seen = np.isin(P.Formula.values[b], P.Formula.values[a])            # sibling in train?
    fold_rows.append({"model": name, "split": split, "repeat": r, "fold": k, **m,
                      "frac_test_formula_seen_in_train": float(seen.mean())})
    pred_rows.append(pd.DataFrame({"model": name, "split": split, "repeat": r, "fold": k,
                                   "No": P.No.values[b], "Formula": P.Formula.values[b],
                                   "is_test": P.is_test.values[b], "y": y[b], "mu": mu,
                                   "sigma": np.nan if sd is None else sd,
                                   "formula_seen_in_train": seen}))
    print(f"{split:8s} rep {r} fold {k}  n {len(b):3d}  MAE {m['MAE']:6.2f}  RMSE {m['RMSE']:6.2f}"
          f"  seen {seen.mean():.2f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pd.DataFrame(fold_rows).to_csv(out / f"{name}_folds.csv", index=False)
    pd.concat(pred_rows).to_csv(out / f"{name}_preds.csv", index=False)

F_ = pd.DataFrame(fold_rows)
print(F_.groupby("split")[["MAE", "RMSE", "R2", "stable_acc"]].agg(["mean", "std"]).round(2))
