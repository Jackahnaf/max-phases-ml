"""Summarize headline_cv.py + xgb_cap.py into one table, a figure and a short markdown note.
Also checks the fixed 40-row test set for the same leak (test formulas that also appear in
training) using analysis_out/final/*_test.csv if present.

Run: python summarize_cv.py <data_dir> <out_root>
Writes <out_root>/headline_cv/: headline_cv_summary.csv, fixed_test_leak.csv,
headline_cv.png, HEADLINE_CV.md
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from common import load, LABEL, COLOR, style

data, root = sys.argv[1], Path(sys.argv[2])
out = root / "headline_cv"
LABEL = {**LABEL, "xgb_retuned": "XGBoost (retuned)"}
COLOR = {**COLOR, "xgb_retuned": "#b5541c"}
order = [m for m in ["gpr", "rf", "xgb", "xgb_retuned", "nn"] if (out / f"{m}_folds.csv").exists()]
if not order:
    sys.exit(f"no *_folds.csv in {out}; run headline_cv.py first")
D = pd.concat([pd.read_csv(out / f"{m}_folds.csv") for m in order])

g = D.groupby(["model", "split"])
T = g[["MAE", "RMSE", "R2", "stable_acc"]].agg(["mean", "std"])
T.columns = [f"{a}_{b}" for a, b in T.columns]
T["n_folds"] = g.size()
T["frac_test_formula_seen_in_train"] = g.frac_test_formula_seen_in_train.mean()
T = T.reset_index()
T["model"] = pd.Categorical(T.model, order); T = T.sort_values(["model", "split"])
T.round(3).to_csv(out / "headline_cv_summary.csv", index=False)

W = T.pivot(index="model", columns="split", values="MAE_mean").reindex(order)
W["inflation_formula_vs_random"] = W["formula"] / W["random"]
rank = lambda s: ", ".join(LABEL[m] for m in s.sort_values().index)

# --- fixed 40 test: is it leaky too? ---------------------------------------------------------
tr, te, _, _ = load(data)
seen = te.Formula.isin(set(tr.Formula))
L = []
for m in ["gpr", "rf", "xgb", "nn"]:
    f = root / "final" / f"{m}_test.csv"
    if f.exists():
        d = pd.read_csv(f).merge(te[["No"]].assign(seen=seen.values), on="No")
        e = (d.mu - d.y).abs()
        L.append({"model": m, "n_seen": int(d.seen.sum()), "MAE_formula_seen_in_train": e[d.seen].mean(),
                  "n_unseen": int((~d.seen).sum()), "MAE_formula_unseen": e[~d.seen].mean()})
L = pd.DataFrame(L)
if len(L):
    L.round(3).to_csv(out / "fixed_test_leak.csv", index=False)

# --- figure ------------------------------------------------------------------------------------
plt = style()
fig, ax = plt.subplots(figsize=(6.2, 3.6))
x = np.arange(len(order))
for j, (s, hatch) in enumerate([("random", ""), ("formula", "//")]):
    r = T[T.split == s].set_index("model").reindex(order)
    ax.bar(x + (j - 0.5) * 0.38, r.MAE_mean, 0.36, yerr=r.MAE_std, capsize=3, hatch=hatch,
           color=[COLOR[m] for m in order], alpha=0.55 if s == "random" else 0.95,
           edgecolor="white", label=f"{s} {'K-fold' if s == 'random' else 'grouped K-fold'}")
ax.set_xticks(x, [LABEL[m] for m in order]); ax.set_ylabel("MAE (meV/atom), mean ± std over folds")
ax.set_title("Random vs formula-grouped CV (505 rows)", loc="left"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(out / "headline_cv.png"); plt.close(fig)

# --- markdown note -----------------------------------------------------------------------------
fmt = lambda r, k: f"{r[k + '_mean']:.2f} ± {r[k + '_std']:.2f}"
lines = ["# Headline CV: formula-grouped vs random", "",
         f"Pooled {len(tr) + len(te)} rows, {pd.concat([tr, te]).Formula.nunique()} distinct formulas. "
         f"Folds: {int(D.fold.max()) + 1}-fold x {int(D.repeat.max()) + 1} repeats. Mean ± std over folds.", "",
         "| Model | Grouped MAE | Grouped RMSE | Grouped R² | Grouped stable acc | Random MAE | Random RMSE | Inflation |",
         "|---|---|---|---|---|---|---|---|"]
for m in order:
    gr = T[(T.model == m) & (T.split == "formula")].iloc[0]
    ra = T[(T.model == m) & (T.split == "random")].iloc[0]
    lines.append(f"| {LABEL[m]} | {fmt(gr, 'MAE')} | {fmt(gr, 'RMSE')} | {fmt(gr, 'R2')} | "
                 f"{fmt(gr, 'stable_acc')} | {fmt(ra, 'MAE')} | {fmt(ra, 'RMSE')} | "
                 f"{W.loc[m, 'inflation_formula_vs_random']:.2f}x |")
rs = T[T.split == "random"].frac_test_formula_seen_in_train.mean()
lines += ["", f"Ranking by grouped MAE (best first): {rank(W['formula'])}.",
          f"Ranking by random MAE: {rank(W['random'])}.",
          f"In random folds, {rs:.0%} of held-out rows had a sibling arrangement of the same formula in training "
          "(0% by construction in grouped folds)."]
if len(L):
    lines += ["", f"**Fixed 40-row test set:** {int(seen.sum())} of 40 test rows share a formula with training.",
              "| Model | MAE (formula in train) | MAE (formula unseen) |", "|---|---|---|"]
    lines += [f"| {LABEL[r.model]} | {r.MAE_formula_seen_in_train:.2f} (n={r.n_seen}) | "
              f"{r.MAE_formula_unseen:.2f} (n={r.n_unseen}) |" for r in L.itertuples()]
cap = root / "xgb_cap" / "xgb_cap_results.json"
if cap.exists():
    c = json.loads(cap.read_text())
    A, B, ch = c["A_old_params_raised_cap"], c["B_retuned"], c["change_vs_old"]
    lines += ["", f"## XGBoost 5,000-tree cap (cap raised to {c['cap']:,})", "",
              f"- Old params, early stopping on random folds fired at {A['random']['best_n_trees']:,} trees "
              f"(hit cap: {A['random']['hit_cap']}); on grouped folds at {A['formula']['best_n_trees']:,} "
              f"(hit cap: {A['formula']['hit_cap']}).",
              f"- Re-search ({c['n_search']} configs, lr ≥ 0.01, tuned on grouped folds): best n_trees "
              f"{B['n_trees']:,}, lr {B['params']['learning_rate']:.4f}, max_depth {B['params']['max_depth']}; "
              f"{B['n_configs_hitting_cap']} configs still hit the cap.",
              f"- Change vs old (retuned minus old): grouped CV MAE {ch['grouped_cv_MAE']:+.2f}, random CV MAE "
              f"{ch['random_cv_MAE']:+.2f}, fixed-test MAE {ch['test_MAE']:+.2f} meV/atom. 2,020 screen: "
              f"{ch['n_2020_stable_old']} -> {ch['n_2020_stable_new']} predicted stable, "
              f"{ch['n_2020_class_flips']} class flips, Spearman {ch['spearman_2020_old_vs_new']:.3f}.", "",
              "| Config | Trees | Random CV MAE | Grouped CV MAE | Test MAE | Test RMSE |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['config']} | {r['n_trees']:,} | {r['cv_random_MAE']:.2f} | {r['cv_formula_MAE']:.2f} | "
              f"{r['test_MAE']:.2f} | {r['test_RMSE']:.2f} |" for r in c["C_compare"]]
(out / "HEADLINE_CV.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
