"""Random vs grouped cross-validation on the pooled 505 rows.
  random   : 5-fold KFold, 2 repeats (the usual, interpolation-friendly split)
  formula  : 5-fold grouped by composition (all arrangements of one formula together)
  pair     : 5-fold grouped by A-element pair (all fractions + arrangements of A1-A2)
  element  : leave-one-A-element-out (29 folds): test = every structure containing
             element E, train = every structure without E (E's one-hot is never 1 in
             training, so this is true extrapolation to unseen chemistry)
Saves per-row predictions with sigma for the uncertainty analysis.
Run: python grouped_splits.py <data_dir> <out_root> <model>"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from common import load, pooled, make_model, group_folds, ONEHOTS

data, out, name = sys.argv[1], Path(sys.argv[2]) / "grouped", sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
tr, te, _, F = load(data)
P = pooled(tr, te)
X, y = P[F].values.astype(float), P.E_hull.values

splits = []
for r in range(2):
    splits += [("random", r, k, "", a, b)
               for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=r).split(X))]
splits += [("formula", 0, k, "", a, b) for k, (a, b) in enumerate(group_folds(P.Formula, 5, 0))]
splits += [("pair", 0, k, "", a, b) for k, (a, b) in enumerate(group_folds(P.A_pair, 5, 0))]
for k, el in enumerate(ONEHOTS(F)):
    has = P.A_set.map(lambda s: el in s).values
    if has.sum() and (~has).sum():
        splits.append(("element", 0, k, el, np.where(~has)[0], np.where(has)[0]))

rows, t0 = [], time.time()
for split, r, k, held, a, b in splits:
    mu, sd = make_model(name).fit(X[a], y[a]).predict(X[b])
    rows.append(pd.DataFrame({"model": name, "split": split, "repeat": r, "fold": k,
                              "heldout": held, "No": P.No.values[b], "Formula": P.Formula.values[b],
                              "is_test": P.is_test.values[b], "y": y[b], "mu": mu,
                              "sigma": np.nan if sd is None else sd}))
    print(f"{split:8s} {held:3s} fold {k:2d}  n_test {len(b):3d}  MAE {np.abs(mu - y[b]).mean():6.2f}"
          f"  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    pd.concat(rows).to_csv(out / f"{name}_preds.csv", index=False)
