"""Learning curves with fixed hyperparameters.
Pool train+test (505). Outer loop: LC_REPEATS x 5-fold (~101 held out each time).
From each outer-train part (~404) take nested random subsets of size n (smaller sets
are prefixes of larger ones) and score on the held-out fold.
Run: python learning_curves.py <data_dir> <out_root> <model>
Env: LC_REPEATS (default 3), LC_SIZES (default 25,50,75,100,150,200,300,404)"""
import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from common import load, pooled, make_model, metrics, SMOKE

data, out, name = sys.argv[1], Path(sys.argv[2]) / "learning_curves", sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
tr, te, _, F = load(data)
P = pooled(tr, te)
X, y = P[F].values.astype(float), P.E_hull.values
reps = int(os.environ.get("LC_REPEATS", 1 if SMOKE else 3))
sizes = [int(s) for s in os.environ.get("LC_SIZES", "25,50,100" if SMOKE else
                                        "25,50,75,100,150,200,300,404").split(",")]
rows, t0 = [], time.time()
for r in range(reps):
    for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=r).split(X)):
        perm = np.random.default_rng(100 * r + k).permutation(a)
        for n in sizes:
            idx = perm[:min(n, len(perm))]
            mu, _ = make_model(name).fit(X[idx], y[idx]).predict(X[b])
            rows.append({"model": name, "repeat": r, "fold": k, "n_train": len(idx),
                         **metrics(y[b], mu)})
            print(f"rep {r} fold {k} n {len(idx):3d}  MAE {rows[-1]['MAE']:6.2f}  "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
