"""Re-run XGBoost where the old search hit the 5,000-tree cap (results_11799051: best
n_trees = 5000 = MAX_ROUNDS, so early stopping never fired and the tree count was not tuned).

A. Old best params (lr 0.0081), cap raised to XGB_CAP (default 20,000), early stopping
   (patience 200) on random 5-fold AND formula-grouped 5-fold of the 465 training rows.
   -> where does early stopping actually fire, and how much does CV MAE move past 5,000?
B. Fresh random search, N_ITER configs, learning rate floor raised to 0.01 (so the cap is
   reachable), cap XGB_CAP, early stopping on FORMULA-GROUPED folds (so tuning cannot reward
   formula leakage). Logs whether each config still hits the cap.
C. Score each configuration the same way: random-CV MAE, grouped-CV MAE (fixed tree count, no
   early stopping), and the fixed 40-row test set after refitting on all 465 rows.
   -> answers "does the tuned result change?"
Writes <out_root>/xgb_cap/: xgb_cap_results.json, xgb_cap_compare.csv, xgb_cap_search.csv,
xgb_retuned_params.json (used by headline_cv.py xgb_retuned), xgb_retuned_predict2020.csv.

Run: python xgb_cap.py <data_dir> <out_root>
Env: XGB_CAP (20000), N_ITER (200), PATIENCE (200), SMOKE=1 for a quick functional test
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold
from common import load, group_folds, metrics, XGB_PARAMS, XGB_TREES, NJ, SEED, SMOKE, THRESH

data, root = sys.argv[1], Path(sys.argv[2])
out = root / "xgb_cap"
out.mkdir(parents=True, exist_ok=True)
CAP = int(os.environ.get("XGB_CAP", 2000 if SMOKE else 20000))
N_ITER = int(os.environ.get("N_ITER", 4 if SMOKE else 200))
PATIENCE = int(os.environ.get("PATIENCE", 50 if SMOKE else 200))
OLD_TREES = min(XGB_TREES, CAP // 2) if SMOKE else XGB_TREES
t0 = time.time()
log = lambda s: print(f"[{(time.time() - t0) / 60:5.1f} min] {s}", flush=True)

tr, te, new, F = load(data)
Xtr, ytr = tr[F].values.astype(float), tr.E_hull.values
Xte, yte = te[F].values.astype(float), te.E_hull.values
dtr = xgb.DMatrix(Xtr, ytr, feature_names=F)
FOLDS = {"random": list(KFold(5, shuffle=True, random_state=SEED).split(Xtr)),
         "formula": group_folds(tr.Formula, 5, SEED)}
base = {"objective": "reg:squarederror", "eval_metric": "mae", "tree_method": "hist",
        "nthread": NJ, "seed": SEED}


def cv(p, folds, rounds, stop=True):
    h = xgb.cv({**base, **p}, dtr, rounds, folds=FOLDS[folds], seed=SEED,
               early_stopping_rounds=PATIENCE if stop else None)
    return h   # with stop=True it is truncated at the best iteration


def refit_test(p, n):
    m = xgb.XGBRegressor(n_estimators=n, objective="reg:squarederror", tree_method="hist",
                         n_jobs=NJ, random_state=SEED, **p).fit(Xtr, ytr)
    return m, metrics(yte, m.predict(Xte).astype(float))


def score(label, p, n):
    row = {"config": label, "n_trees": int(n), "learning_rate": p["learning_rate"]}
    for f in FOLDS:
        h = cv(p, f, n, stop=False)
        row[f"cv_{f}_MAE"] = float(h["test-mae-mean"].iloc[-1])
        row[f"cv_{f}_MAE_std"] = float(h["test-mae-std"].iloc[-1])
    m, t = refit_test(p, n)
    row.update({f"test_{k}": v for k, v in t.items() if k != "n"})
    log(f"{label:34s} trees {n:6d}  rand {row['cv_random_MAE']:.2f}  grouped {row['cv_formula_MAE']:.2f}"
        f"  test {t['MAE']:.2f}")
    return row, m


# --- A. old params, raised cap --------------------------------------------------------
A = {}
for f in FOLDS:
    h = cv(XGB_PARAMS, f, CAP)
    n = len(h)
    A[f] = {"best_n_trees": n, "hit_cap": n >= CAP, "cv_MAE_at_best": float(h["test-mae-mean"].iloc[-1]),
            "cv_MAE_at_5000": float(h["test-mae-mean"].iloc[min(OLD_TREES, n) - 1])}
    log(f"A old params, {f} folds: early stop at {n} trees (cap {CAP}), MAE {A[f]['cv_MAE_at_best']:.3f}"
        f" vs {A[f]['cv_MAE_at_5000']:.3f} at {OLD_TREES}")

# --- B. re-search with grouped folds ---------------------------------------------------
rng = np.random.default_rng(SEED)
logu = lambda a, b: float(10 ** rng.uniform(np.log10(a), np.log10(b)))
rows = []
for i in range(N_ITER):
    p = {"learning_rate": logu(0.01, 0.3), "max_depth": int(rng.integers(2, 11)),
         "min_child_weight": logu(0.5, 30),
         "reg_alpha": 0.0 if rng.random() < 0.2 else logu(1e-3, 30),
         "reg_lambda": logu(1e-2, 100), "subsample": float(rng.uniform(0.5, 1.0)),
         "colsample_bytree": float(rng.uniform(0.3, 1.0))}
    h = cv(p, "formula", CAP)
    rows.append({**p, "n_trees": len(h), "hit_cap": len(h) >= CAP,
                 "cv_formula_MAE": float(h["test-mae-mean"].iloc[-1]),
                 "cv_formula_MAE_std": float(h["test-mae-std"].iloc[-1])})
    log(f"B {i + 1:3d}/{N_ITER} grouped MAE {rows[-1]['cv_formula_MAE']:.2f} trees {len(h)}")
    pd.DataFrame(rows).sort_values("cv_formula_MAE").to_csv(out / "xgb_cap_search.csv", index=False)
S = pd.DataFrame(rows).sort_values("cv_formula_MAE")
best = S.iloc[0]
P_NEW = {k: (int(best[k]) if k == "max_depth" else float(best[k])) for k in XGB_PARAMS}
N_NEW = int(best.n_trees)
(out / "xgb_retuned_params.json").write_text(json.dumps({"params": P_NEW, "n_trees": N_NEW}, indent=2))

# --- C. same yardstick for every configuration -------------------------------------------
cmp_rows, models = [], {}
for label, p, n in [(f"old params, {OLD_TREES} trees (as before)", XGB_PARAMS, OLD_TREES),
                    ("old params, early-stopped (random)", XGB_PARAMS, A["random"]["best_n_trees"]),
                    ("old params, early-stopped (grouped)", XGB_PARAMS, A["formula"]["best_n_trees"]),
                    ("retuned on grouped CV", P_NEW, N_NEW)]:
    r, models[label] = score(label, p, n)
    cmp_rows.append(r)
C = pd.DataFrame(cmp_rows)
C.round(4).to_csv(out / "xgb_cap_compare.csv", index=False)

m_new = models["retuned on grouped CV"]
p_new = m_new.predict(new[F].values.astype(float)).astype(float)
pd.DataFrame({"No": new.No, "Formula": new.Formula, "A_pair": new.A_pair, "mu": p_new,
              "sigma": np.nan}).to_csv(out / "xgb_retuned_predict2020.csv", index=False)
p_old = models[f"old params, {OLD_TREES} trees (as before)"].predict(new[F].values.astype(float))
old_c, new_c = C.iloc[0], C.iloc[-1]
res = {"cap": CAP, "patience": PATIENCE, "n_search": N_ITER,
       "A_old_params_raised_cap": A,
       "B_retuned": {"params": P_NEW, "n_trees": N_NEW, "hit_cap": bool(best.hit_cap),
                     "n_configs_hitting_cap": int(S.hit_cap.sum())},
       "C_compare": C.round(4).to_dict("records"),
       "change_vs_old": {"grouped_cv_MAE": float(new_c.cv_formula_MAE - old_c.cv_formula_MAE),
                         "random_cv_MAE": float(new_c.cv_random_MAE - old_c.cv_random_MAE),
                         "test_MAE": float(new_c.test_MAE - old_c.test_MAE),
                         "n_2020_stable_old": int((p_old <= THRESH).sum()),
                         "n_2020_stable_new": int((p_new <= THRESH).sum()),
                         "n_2020_class_flips": int(((p_old <= THRESH) != (p_new <= THRESH)).sum()),
                         "spearman_2020_old_vs_new": float(pd.Series(p_old).corr(pd.Series(p_new), method="spearman"))},
       "minutes": (time.time() - t0) / 60}
(out / "xgb_cap_results.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res["change_vs_old"], indent=2))
