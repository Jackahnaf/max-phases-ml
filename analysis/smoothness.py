"""Why trees struggle: E_hull is a smooth function of the descriptors; trees fit steps.
All four models are fit on the 465 training rows (final settings), then probed:
 (a) 1-D slices: vary one PC across (and 15% beyond) its training range for three test
     structures, everything else fixed. Trees give staircases and go flat outside the
     data; GPR/NN give smooth curves.
 (b) Interpolation paths: N_PATHS pairs of training structures with the SAME A-element
     pair (one-hots fixed), joined by a straight line of 101 points. Per model:
       flat_frac  = share of steps where the prediction does not change (<1e-3 meV)
       tv_ratio   = total variation along the path / |end - start|  (1 = monotone)
       max_jump   = largest single step as a share of the total variation
 (c) Local steepness: gradient norm of the GPR mean w.r.t. the 17 PCs + 4 arrangement
     features at every pooled row (finite differences). summarize.py bins held-out
     errors of each model by this steepness.
Run: python smoothness.py <data_dir> <out_root>        Env: N_PATHS (default 300)"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from common import load, pooled, make_model, MODELS, LABEL, COLOR, PCS, ARRANGE, style, SMOKE

data, out = sys.argv[1], Path(sys.argv[2]) / "smoothness"
out.mkdir(parents=True, exist_ok=True)
tr, te, _, F = load(data)
X, y = tr[F].values.astype(float), tr.E_hull.values
models = {n: make_model(n, final=True).fit(X, y) for n in MODELS}
f = lambda n, Z: models[n].predict(Z)[0]
plt = style()

# (a) slices
SL = os.environ.get("SLICE_FEATS", "PC1,PC3,PC4").split(",")
pick = te.E_hull.argsort().values[[0, len(te) // 2, len(te) - 1]]
fig, axs = plt.subplots(len(SL), 3, figsize=(10, 2.7 * len(SL)), squeeze=False)
rows = []
for i, feat in enumerate(SL):
    j = F.index(feat); lo, hi = X[:, j].min(), X[:, j].max(); pad = 0.15 * (hi - lo)
    grid = np.linspace(lo - pad, hi + pad, 400)
    for c, t in enumerate(pick):
        Z = np.repeat(te[F].values[t:t + 1].astype(float), len(grid), 0); Z[:, j] = grid
        ax = axs[i, c]; ax.axvspan(lo - pad, lo, color="#f2f2f2"); ax.axvspan(hi, hi + pad, color="#f2f2f2")
        for n in MODELS:
            p = f(n, Z); ax.plot(grid, p, color=COLOR[n], lw=1.3, label=LABEL[n])
            rows += [{"feature": feat, "structure": te.Formula.iloc[t], "No": te.No.iloc[t],
                      "model": n, "x": g, "pred": v} for g, v in zip(grid[::4], p[::4])]
        ax.axvline(te[feat].iloc[t], color="#6b6b6b", ls=":", lw=1)
        ax.set_xlabel(feat); ax.set_title(f"{te.Formula.iloc[t]} (DFT {te.E_hull.iloc[t]:.0f})", fontsize=8.5, loc="left")
        if c == 0: ax.set_ylabel("Predicted E$_{hull}$ (meV/atom)")
axs[0, 0].legend(frameon=False, fontsize=7.5)
fig.suptitle("1-D slices through descriptor space (grey = outside training range)", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(out / "slices.png"); plt.close(fig)
pd.DataFrame(rows).to_csv(out / "slices.csv", index=False)

# (b) interpolation paths between same-pair training structures
rng = np.random.default_rng(0)
pairs = [(a, b) for g in tr.groupby("A_pair").indices.values() if len(g) > 1
         for a, b in [tuple(rng.choice(g, 2, replace=False))]]
extra = int(os.environ.get("N_PATHS", 30 if SMOKE else 300))
groups = [g for g in tr.groupby("A_pair").indices.values() if len(g) > 1]
while len(pairs) < extra:
    g = groups[rng.integers(len(groups))]; pairs.append(tuple(rng.choice(g, 2, replace=False)))
pairs = pairs[:extra]
t = np.linspace(0, 1, 101)[:, None]
stats, examples = [], {}
for pi, (a, b) in enumerate(pairs):
    Z = X[a] + t * (X[b] - X[a])
    for n in MODELS:
        p = f(n, Z); d = np.abs(np.diff(p)); tv = d.sum(); span = abs(p[-1] - p[0])
        stats.append({"path": pi, "model": n, "flat_frac": float((d < 1e-3).mean()),
                      "tv_ratio": tv / span if span > 5 else np.nan,
                      "max_jump": d.max() / tv if tv > 0 else np.nan, "tv": tv})
        if pi < 4: examples[(pi, n)] = p
S = pd.DataFrame(stats); S.to_csv(out / "path_stats.csv", index=False)
summ = S.groupby("model")[["flat_frac", "tv_ratio", "max_jump"]].median().loc[MODELS]
summ.to_csv(out / "path_summary.csv"); print(summ)
fig, axs = plt.subplots(1, 4, figsize=(11, 2.8))
for pi in range(4):
    for n in MODELS:
        axs[pi].plot(t.ravel(), examples[(pi, n)], color=COLOR[n], lw=1.3, label=LABEL[n])
    a, b = pairs[pi]; axs[pi].scatter([0, 1], [y[a], y[b]], color="k", s=18, zorder=5)
    axs[pi].set_title(f"{tr.Formula.iloc[a]} → {tr.Formula.iloc[b]}", fontsize=7.5, loc="left")
    axs[pi].set_xlabel("path position")
axs[0].set_ylabel("Predicted E$_{hull}$"); axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(out / "paths.png"); plt.close(fig)

# (c) GPR gradient norm (local steepness) at all pooled rows
P = pooled(tr, te); XP = P[F].values.astype(float)
cont = [F.index(c) for c in PCS(F) + ARRANGE(F)]
h = 1e-2 * X[:, cont].std(0)
G = np.zeros((len(XP), len(cont)))
for k, (j, hj) in enumerate(zip(cont, h)):
    Zp, Zm = XP.copy(), XP.copy(); Zp[:, j] += hj; Zm[:, j] -= hj
    G[:, k] = (f("gpr", Zp) - f("gpr", Zm)) / (2 * hj) * X[:, j].std()  # per 1 SD of feature
pd.DataFrame({"No": P.No, "grad_norm_gpr": np.linalg.norm(G, axis=1)}).to_csv(out / "grad_norm.csv", index=False)
print("done")
