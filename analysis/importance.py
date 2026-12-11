"""Model-agnostic feature importance, computed the same way for every model.
1) Permutation importance on held-out folds: 5-fold CV on the 465 training rows; in
   each held-out fold, shuffle a feature (or a feature GROUP) N_PERM times and record
   the rise in MAE. Groups: all 29 A-element one-hots together (A identity) and the 4
   arrangement features together (shuffling one one-hot alone creates impossible rows).
2) SHAP (PermutationExplainer, identical for all four models): model fit on all 465,
   explaining the 40 test rows against 100 training rows as background.
Run: python importance.py <data_dir> <out_root> <model>     Env: N_PERM (default 10)"""
import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from common import load, make_model, ONEHOTS, ARRANGE, SMOKE

data, out, name = sys.argv[1], Path(sys.argv[2]) / "importance", sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
tr, te, _, F = load(data)
X, y = tr[F].values.astype(float), tr.E_hull.values
Xte = te[F].values.astype(float)
NP = int(os.environ.get("N_PERM", 2 if SMOKE else 10))
cols = {f: [i] for i, f in enumerate(F)}
cols["GROUP:A_element"] = [F.index(f) for f in ONEHOTS(F)]
cols["GROUP:arrangement"] = [F.index(f) for f in ARRANGE(F)]
t0 = time.time()

rows = []
for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=0).split(X)):
    m = make_model(name, final=True).fit(X[a], y[a])
    base = np.abs(m.predict(X[b])[0] - y[b]).mean()
    rng = np.random.default_rng(k)
    for f, idx in cols.items():
        d = []
        for _ in range(NP):
            Xp = X[b].copy()
            Xp[:, idx] = Xp[rng.permutation(len(b))][:, idx]   # rows shuffled jointly
            d.append(np.abs(m.predict(Xp)[0] - y[b]).mean() - base)
        rows.append({"model": name, "fold": k, "feature": f, "dMAE": np.mean(d)})
    print(f"perm fold {k} done  ({(time.time() - t0) / 60:.1f} min)", flush=True)
perm = pd.DataFrame(rows).groupby("feature").dMAE.agg(["mean", "std"])
perm.to_csv(out / f"{name}_perm.csv")

import shap
m = make_model(name, final=True).fit(X, y)
bg = X[np.random.default_rng(0).choice(len(X), min(100, len(X)), replace=False)]
expl = shap.PermutationExplainer(lambda Z: m.predict(Z)[0], shap.maskers.Independent(bg, max_samples=len(bg)))
sv = expl(Xte, max_evals=2 * len(F) + 1 if SMOKE else 10 * len(F) + 1, silent=True).values
pd.DataFrame(sv, columns=F, index=te.No).to_csv(out / f"{name}_shap_values.csv")
mean_abs = pd.Series(np.abs(sv).mean(0), index=F)
for g, idx in [("GROUP:A_element", cols["GROUP:A_element"]), ("GROUP:arrangement", cols["GROUP:arrangement"])]:
    mean_abs[g] = np.abs(sv[:, idx].sum(1)).mean()   # SHAP is additive: group = sum
mean_abs.rename("mean_abs_shap").to_csv(out / f"{name}_shap.csv")
print(f"done ({(time.time() - t0) / 60:.1f} min)")
