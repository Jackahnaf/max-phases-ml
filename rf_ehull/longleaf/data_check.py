"""Stdlib-only sanity check of the three CSVs. Run on the login node before sbatch:

    python3 data_check.py ~/rf_ehull/data
"""
import csv
import statistics
import sys
from collections import Counter
from pathlib import Path

d = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
ARR = ["cell_2x2", "layer_imbalance", "unlike_inplane", "unlike_interlayer"]


def load(name):
    with open(d / name, newline="") as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


ftr, train = load("max_465_train.csv")
fte, test = load("max_40_test.csv")
fpr, pred = load("max_2020_predict.csv")

FEAT = [c for c in ftr if c not in ("No", "Formula", "E_hull")]
PCS = [c for c in FEAT if c.startswith("PC")]
AFLAG = [c for c in FEAT if c not in PCS and c not in ARR]

print(f"Rows: train {len(train)} (expect 465), test {len(test)} (expect 40), predict {len(pred)} (expect 2020)")
print(f"Descriptors: {len(FEAT)} total (expect 50) = {len(PCS)} PCs (expect 17) + {len(AFLAG)} A-flags (expect 29) + {len(ARR)} arrangement")
print("Arrangement columns present:", all(c in FEAT for c in ARR))
print("Test and predict use the same descriptors:", [c for c in fte if c not in ("No", "Formula", "E_hull")] == FEAT
      and [c for c in fpr if c not in ("No", "Formula")] == FEAT)

for name, rows, cols in [("train", train, ftr), ("test", test, fte), ("predict", pred, fpr)]:
    empty = sum(1 for r in rows for c in cols if (r.get(c) or "").strip() == "")
    bad = 0
    for r in rows:
        for c in FEAT:
            try:
                float(r[c])
            except (ValueError, TypeError):
                bad += 1
    print(f"{name}: empty cells {empty}, non-numeric descriptor cells {bad}")

tr_no = {r["No"] for r in train}
te_no = {r["No"] for r in test}
tr_f = {r["Formula"] for r in train}
te_f = {r["Formula"] for r in test}
print(f"No overlap train/test: {len(tr_no & te_no)} (expect 0)")
print(f"Formula overlap train/test: {len(tr_f & te_f)} (expect 0)")
print(f"Duplicate No in train: {len(train) - len(tr_no)}, in test: {len(test) - len(te_no)}")

for name, rows in [("train", train), ("test", test)]:
    e = [float(r["E_hull"]) for r in rows]
    stable = sum(v <= 50 for v in e)
    print(f"{name} E_hull: min {min(e):.1f}, median {statistics.median(e):.1f}, "
          f"mean {statistics.mean(e):.1f}, max {max(e):.1f}; stable/metastable (<=50): {stable}")

sums = Counter(int(sum(float(r[c]) for c in AFLAG)) for r in train + test + pred)
print("A-element flags set per structure (count of structures):", dict(sorted(sums.items())))
print("  (a two-element A site should give 1 or 2 flags; check what dominates)")

for c in ARR:
    vals = sorted({round(float(r[c]), 4) for r in train})
    print(f"{c}: {len(vals)} distinct values in train, range {vals[0]} to {vals[-1]}")

print("\nFirst 5 train formulas:", [r["Formula"] for r in train[:5]])
