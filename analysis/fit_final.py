"""Fit one model on all 465 training rows (final settings); predict the 40 test rows
and the 2,020 uncomputed phases with sigma. Also saves native importances.
Run: python fit_final.py <data_dir> <out_root> <model>"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from common import load, make_model, metrics

data, out, name = sys.argv[1], Path(sys.argv[2]) / "final", sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
tr, te, new, F = load(data)
m = make_model(name, final=True).fit(tr[F].values.astype(float), tr.E_hull.values)
mu, sd = m.predict(te[F].values.astype(float))
pd.DataFrame({"No": te.No, "Formula": te.Formula, "y": te.E_hull, "mu": mu,
              "sigma": sd}).to_csv(out / f"{name}_test.csv", index=False)
mu2, sd2 = m.predict(new[F].values.astype(float))
pd.DataFrame({"No": new.No, "Formula": new.Formula, "A_pair": new.A_pair, "mu": mu2,
              "sigma": sd2}).to_csv(out / f"{name}_predict2020.csv", index=False)
ni = m.native_importance(F)
if ni is not None:
    ni.to_csv(out / f"{name}_native_importance.csv")
res = {"model": name, "test": metrics(te.E_hull.values, mu), "minutes": (time.time() - t0) / 60}
if name == "gpr":
    res["kernel"] = str(m.m.kernel_)
(out / f"{name}_metrics.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
