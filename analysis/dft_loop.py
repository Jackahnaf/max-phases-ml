"""Close the loop with DFT: a prospective test of the 2,020-phase screen.

Three steps (subcommands):

  request   Pick the top-N phases where the models disagree most (same rule as summarize.py:
            1..3 of the 4 models call it stable, sorted by model_spread), optionally plus
            random control phases, and write
              dft_request.csv          lab sheet: No, Formula, A1, x_A1, A2, x_A2 and the 4
                                       arrangement descriptors. Blinded: no predictions.
              dft_results_TEMPLATE.csv the file the lab fills in (No, Formula, DFT_Ehull, Notes)
              frozen_predictions.csv   every model's mu/sigma/P_stable for the picked phases,
                                       frozen NOW so the test stays prospective
              frozen_meta.json         time stamp, threshold, sigma scale factors, checksums
  dummy     Write a fake filled-in results file (to prove the pipeline runs). NOT DFT.
  evaluate  Merge the filled-in DFT file with the frozen predictions and test whether
            consensus, model spread, per-model sigma and distance-from-consensus predicted the
            errors. Writes dft_eval_* tables, dft_eval.png and DFT_EVAL.md.

DFT results file (CSV), required columns:
  No         structure id, exactly as in dft_request.csv
  DFT_Ehull  E_hull in meV/atom (same units as max_465_train.csv). Leave blank if not done;
             blank rows are skipped, so partial results can be evaluated.
  optional:  Formula (checked against the request), Notes

Run (from ~/Vitali/RFR):
  python analysis/dft_loop.py request  analysis_out/summary analysis_out/dft data [--n 40] [--n-random 0] [--one-per-formula]
  python analysis/dft_loop.py dummy    analysis_out/dft/frozen_predictions.csv analysis_out/dft/dft_results_DUMMY.csv
  python analysis/dft_loop.py evaluate analysis_out/dft/frozen_predictions.csv <filled_results.csv> analysis_out/dft/eval
"""
import argparse, datetime, hashlib, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu

THRESH = 50.0
ARR = ["cell_2x2", "layer_imbalance", "unlike_inplane", "unlike_interlayer"]
LABEL = {"gpr": "GPR", "rf": "RF", "xgb": "XGBoost", "nn": "NN ensemble", "consensus": "Consensus"}
COLOR = {"gpr": "#257de0", "rf": "#2e9e5b", "xgb": "#f47230", "nn": "#8a4fd8", "consensus": "#222222"}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def composition(formula):
    """Ti3Cr0.5Tl0.5C2 -> (Cr, 0.5, Tl, 0.5); Ti3ScC2 -> (Sc, 1.0, '', 0.0)."""
    parts = re.findall(r"([A-Z][a-z]?)([0-9.]*)", formula[3:-2])
    parts = [(e, float(x) if x else 1.0) for e, x in parts] + [("", 0.0)]
    return parts[0][0], parts[0][1], parts[1][0], parts[1][1]


# ============================================================================== request
def request(a):
    summ, out = Path(a.summary_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    N = pd.read_csv(summ / "screen_2020_all.csv")
    models = [c[3:] for c in N if c.startswith("mu_")]
    dis = N[(N.n_models_stable > 0) & (N.n_models_stable < len(models))]
    dis = dis.sort_values("model_spread", ascending=False)
    if a.one_per_formula:   # highest-spread arrangement of each formula -> more chemistries
        dis = dis.drop_duplicates("Formula")
    pick = dis.head(a.n).assign(pick="disagreement")
    pick["pick_rank"] = np.arange(1, len(pick) + 1)
    old = summ / "disagreement_top40_for_DFT.csv"
    if old.exists() and not a.one_per_formula:   # sanity: same phases as the list summarize.py wrote
        o = pd.read_csv(old).No.head(a.n)
        if set(o) != set(pick.No.head(len(o))):
            print("WARNING: picks differ from disagreement_top40_for_DFT.csv", file=sys.stderr)
    if a.n_random:
        rest = N[~N.No.isin(pick.No)].sample(a.n_random, random_state=a.seed)
        pick = pd.concat([pick, rest.assign(pick="random_control", pick_rank=0)])
    feats = pd.read_csv(Path(a.data_dir) / "max_2020_predict.csv")[["No", "Formula"] + ARR]
    req = pick[["No", "Formula"]].merge(feats, on=["No", "Formula"], how="left", validate="1:1")
    assert req[ARR].notna().all().all(), "some picked No not found in max_2020_predict.csv"
    comp = pd.DataFrame(req.Formula.map(composition).tolist(), columns=["A1", "x_A1", "A2", "x_A2"])
    req = pd.concat([req[["No", "Formula"]], comp, req[ARR]], axis=1).sort_values("No")
    req.insert(0, "request_id", np.arange(1, len(req) + 1))
    req.to_csv(out / "dft_request.csv", index=False)
    req[["No", "Formula"]].assign(DFT_Ehull="", Notes="").to_csv(out / "dft_results_TEMPLATE.csv", index=False)

    scale = {}
    sj = summ / "summary.json"
    if sj.exists():
        scale = json.loads(sj.read_text()).get("sigma_scale_factor", {})
    frozen = pick.copy()
    for m in models:
        if m in scale:
            frozen[f"sigma_{m}_recal"] = frozen[f"sigma_{m}"] * scale[m]
    frozen.to_csv(out / "frozen_predictions.csv", index=False)
    meta = {"frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "threshold_meV": THRESH, "models": models, "sigma_scale_factor": scale,
            "n_disagreement": int((pick.pick == "disagreement").sum()),
            "n_random_control": int((pick.pick == "random_control").sum()),
            "sha256_16": {"screen_2020_all.csv": sha(summ / "screen_2020_all.csv"),
                          "frozen_predictions.csv": sha(out / "frozen_predictions.csv")}}
    (out / "frozen_meta.json").write_text(json.dumps(meta, indent=2))
    n_formula = req.Formula.nunique()
    print(f"{len(req)} phases ({n_formula} distinct formulas) -> {out / 'dft_request.csv'}\n"
          f"Lab fills in {out / 'dft_results_TEMPLATE.csv'} (column DFT_Ehull, meV/atom).\n"
          f"Predictions frozen in {out / 'frozen_predictions.csv'} at {meta['frozen_at_utc']}.")


# ============================================================================== dummy
def dummy(a):
    F = pd.read_csv(a.frozen)
    rng = np.random.default_rng(a.seed)
    models = [c[3:] for c in F if c.startswith("mu_")]
    who = rng.integers(0, len(models), len(F))   # truth near a random model, plus noise
    y = np.array([F[f"mu_{models[w]}"].iat[i] for i, w in enumerate(who)]) + rng.normal(0, 10, len(F))
    d = F[["No", "Formula"]].assign(DFT_Ehull=np.round(y, 1), Notes="DUMMY - not real DFT")
    d.loc[d.index[:2], "DFT_Ehull"] = np.nan    # exercise the "not computed yet" path
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out_csv, index=False)
    print(f"wrote {a.out_csv} ({d.DFT_Ehull.notna().sum()} dummy values, 2 left blank)")


# ============================================================================== evaluate
def rho_ci(x, y, rng, B=2000):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return dict(n=int(len(x)), spearman=np.nan, p=np.nan, ci_lo=np.nan, ci_hi=np.nan)
    r, p = spearmanr(x, y)
    bs = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            bs.append(spearmanr(x[i], y[i])[0])
    return dict(n=int(len(x)), spearman=float(r), p=float(p),
                ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)))


def auc(score, bad):
    """P(score of a misclassified phase > score of a correct one); 0.5 = no signal."""
    s1, s0 = score[bad], score[~bad]
    if len(s1) == 0 or len(s0) == 0:
        return np.nan
    return float(mannwhitneyu(s1, s0).statistic / (len(s1) * len(s0)))


def evaluate(a):
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    F = pd.read_csv(a.frozen)
    D = pd.read_csv(a.dft)
    miss = {"No", "DFT_Ehull"} - set(D.columns)
    if miss:
        sys.exit(f"DFT file needs columns No, DFT_Ehull (missing {miss})")
    D["DFT_Ehull"] = pd.to_numeric(D.DFT_Ehull, errors="coerce")
    unknown = set(D.No) - set(F.No)
    if unknown:
        print(f"WARNING: {len(unknown)} No in DFT file not in frozen predictions (ignored): "
              f"{sorted(unknown)[:10]}", file=sys.stderr)
    cols = ["No", "DFT_Ehull"] + (["Formula"] if "Formula" in D else [])
    M = F.merge(D[cols], on="No", how="inner", suffixes=("", "_dft"))
    if "Formula_dft" in M:
        bad = M.Formula_dft.notna() & (M.Formula_dft != M.Formula)
        if bad.any():
            sys.exit(f"Formula mismatch for No {M.No[bad].tolist()}: check the DFT file")
    n_blank = int(M.DFT_Ehull.isna().sum())
    M = M[M.DFT_Ehull.notna()].reset_index(drop=True)
    if len(M) < 3:
        sys.exit(f"only {len(M)} phases with DFT values; need at least 3")
    meta_p = Path(a.frozen).with_name("frozen_meta.json")
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    models = [c[3:] for c in F if c.startswith("mu_")]
    y = M.DFT_Ehull.values
    stable = y <= THRESH
    rng = np.random.default_rng(0)

    # ---- per-phase table
    P = M[["No", "Formula", "pick", "DFT_Ehull", "consensus_mean", "model_spread", "n_models_stable"]].copy()
    P["DFT_stable"] = stable
    for m in models:
        P[f"err_{m}"] = M[f"mu_{m}"] - y
        P[f"correct_{m}"] = (M[f"mu_{m}"] <= THRESH) == stable
        P[f"dist_from_consensus_{m}"] = (M[f"mu_{m}"] - M.consensus_mean).abs()
    P["err_consensus"] = M.consensus_mean - y
    P["correct_consensus"] = (M.consensus_mean <= THRESH) == stable
    P["frac_models_correct"] = P[[f"correct_{m}" for m in models]].mean(axis=1)
    P["closest_model"] = [models[i] for i in np.argmin(np.abs(P[[f"err_{m}" for m in models]].values), 1)]
    P.round(3).to_csv(out / "dft_eval_per_phase.csv", index=False)

    # ---- accuracy: each model, consensus, random-pick baseline
    rows = []
    for m in models + ["consensus"]:
        e = P[f"err_{m}"].values; c = P[f"correct_{m}"].values
        pred_st = (y + e) <= THRESH
        rows.append({"model": m, "n": len(e), "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
                     "bias(pred-DFT)": e.mean(), "spearman_pred_vs_DFT": spearmanr(y + e, y)[0],
                     "stable_acc": c.mean(), "false_stable": int((pred_st & ~stable).sum()),
                     "missed_stable": int((~pred_st & stable).sum()),
                     "n_closest": int((P.closest_model == m).sum()) if m != "consensus" else np.nan})
    Acc = pd.DataFrame(rows)
    # random pick = for each phase, trust one model chosen at random. Expected accuracy is the
    # mean fraction of models that got it right; null distribution by simulation.
    fr = P.frac_models_correct.values
    sims = (rng.random((20000, len(fr))) < fr).mean(1)
    Acc["p_vs_random_pick(one-sided)"] = [float((sims >= r).mean()) for r in Acc.stable_acc]
    Acc.round(4).to_csv(out / "dft_eval_models.csv", index=False)
    baseline = {"random_model_pick_expected_acc": float(fr.mean()),
                "random_model_pick_95pct_range": [float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))],
                "coin_flip_at_DFT_base_rate_acc": float(stable.mean() ** 2 + (1 - stable.mean()) ** 2),
                "majority_class_acc": float(max(stable.mean(), 1 - stable.mean()))}

    # ---- does uncertainty predict error?
    U = []
    ae_c, wrong_c = np.abs(P.err_consensus.values), ~P.correct_consensus.values
    sigs = [("model_spread", M.model_spread.values)]
    if "P_stable_min" in M and M.P_stable_min.notna().all():   # closeness of P_stable_min to 0.5
        sigs.append(("P_stable_min closeness to 0.5", -np.abs(M.P_stable_min.values - 0.5)))
    for name, s in sigs:
        U.append({"signal": name, "target": "abs error, consensus", **rho_ci(s, ae_c, rng),
                  "AUROC_flags_misclass": auc(s, wrong_c)})
    for m in models:
        ae, wrong = np.abs(P[f"err_{m}"].values), ~P[f"correct_{m}"].values
        d = P[f"dist_from_consensus_{m}"].values
        U.append({"signal": f"{m} distance from consensus", "target": f"abs error, {m}", **rho_ci(d, ae, rng),
                  "AUROC_flags_misclass": auc(d, wrong)})
        U.append({"signal": "model_spread", "target": f"abs error, {m}", **rho_ci(M.model_spread.values, ae, rng),
                  "AUROC_flags_misclass": auc(M.model_spread.values, wrong)})
        sig = M.get(f"sigma_{m}")
        if sig is None or sig.isna().all():
            continue
        for kind, sg in [("raw", sig.values)] + ([("recal", M[f"sigma_{m}_recal"].values)]
                                                  if f"sigma_{m}_recal" in M else []):
            z = P[f"err_{m}"].values / sg
            r = {"signal": f"sigma_{m} ({kind})", "target": f"abs error, {m}", **rho_ci(sg, ae, rng),
                 "AUROC_flags_misclass": auc(sg, wrong),
                 "coverage_1sigma(expect 0.68)": float((np.abs(z) <= 1).mean()),
                 "coverage_2sigma(expect 0.95)": float((np.abs(z) <= 2).mean()),
                 "z_rms(1=calibrated)": float(np.sqrt((z ** 2).mean())), "mean_sigma": float(np.mean(sg))}
            if f"P_stable_{m}" in M and kind == "recal":
                ps = M[f"P_stable_{m}"].values
                r["brier_P_stable"] = float(((ps - stable) ** 2).mean())
            U.append(r)
    U = pd.DataFrame(U)
    U.round(4).to_csv(out / "dft_eval_uncertainty.csv", index=False)
    # which model is farthest from consensus, and was it the worst?
    dist = P[[f"dist_from_consensus_{m}" for m in models]].values
    err = np.abs(P[[f"err_{m}" for m in models]].values)
    outlier_is_worst = float((dist.argmax(1) == err.argmax(1)).mean())
    outlier_is_wrong_side = float((~P[[f"correct_{m}" for m in models]].values[np.arange(len(P)), dist.argmax(1)]).mean())

    S = {"n_requested": int(len(F)), "n_with_DFT": int(len(M)), "n_blank": n_blank,
         "n_DFT_stable": int(stable.sum()), "frozen_at_utc": meta.get("frozen_at_utc"),
         "accuracy": Acc.round(4).to_dict("records"), "baselines": baseline,
         "uncertainty": U.round(4).to_dict("records"),
         "outlier_model_is_worst_frac(chance=1/%d)" % len(models): outlier_is_worst,
         "outlier_model_misclassifies_frac": outlier_is_wrong_side,
         "closest_model_counts": P.closest_model.value_counts().to_dict()}
    if "pick" in P and P.pick.nunique() > 1:
        S["by_pick"] = {k: {"n": len(g), "consensus_MAE": float(g.err_consensus.abs().mean()),
                            "consensus_acc": float(g.correct_consensus.mean())} for k, g in P.groupby("pick")}
    (out / "dft_eval_summary.json").write_text(json.dumps(S, indent=2, default=float))

    # ---- figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "figure.dpi": 150})
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
    lo, hi = np.nanmin([y.min()] + [M[f"mu_{m}"].min() for m in models]) - 10, \
             np.nanmax([y.max()] + [M[f"mu_{m}"].max() for m in models]) + 10
    ax[0].plot([lo, hi], [lo, hi], "--", color="#6b6b6b", lw=1)
    ax[0].axhline(THRESH, color="#bbb", lw=0.8); ax[0].axvline(THRESH, color="#bbb", lw=0.8)
    for m in models:
        ax[0].scatter(y, M[f"mu_{m}"], s=14, alpha=0.7, color=COLOR.get(m), label=LABEL.get(m, m))
    ax[0].scatter(y, M.consensus_mean, s=26, marker="x", color="k", label="Consensus")
    ax[0].set(xlim=(lo, hi), ylim=(lo, hi), xlabel="DFT E$_{hull}$ (meV/atom)", ylabel="Predicted (frozen)",
              title="Prospective parity")
    ax[0].legend(frameon=False, fontsize=7)
    ax[1].scatter(M.model_spread, ae_c, c=np.where(wrong_c, "crimson", "#257de0"), s=18)
    r0 = U.iloc[0]
    ax[1].set(xlabel="Model spread (std of 4 predictions)", ylabel="|consensus − DFT|",
              title=f"Spread vs error: ρ={r0.spearman:.2f} [{r0.ci_lo:.2f}, {r0.ci_hi:.2f}]")
    ax[1].text(0.02, 0.97, "red = consensus misclassified", transform=ax[1].transAxes, va="top", fontsize=7)
    acc = Acc.set_index("model").stable_acc
    ax[2].bar(range(len(acc)), acc.values, color=[COLOR.get(m, "#888") for m in acc.index])
    ax[2].axhspan(*baseline["random_model_pick_95pct_range"], color="#ddd", zorder=0, label="random model pick (95%)")
    ax[2].axhline(baseline["random_model_pick_expected_acc"], color="#888", ls="--", lw=1)
    ax[2].set_xticks(range(len(acc)), [LABEL.get(m, m) for m in acc.index], rotation=20)
    ax[2].set(ylim=(0, 1), ylabel="Stable/unstable accuracy (≤50 meV)", title="Who was right?")
    ax[2].legend(frameon=False, fontsize=7); ax[2].grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(out / "dft_eval.png"); plt.close(fig)

    # ---- markdown
    L = [f"# Prospective DFT check ({len(M)} of {len(F)} requested phases have DFT values)", "",
         f"Predictions frozen {meta.get('frozen_at_utc', '?')}; DFT stable (≤{THRESH:.0f}): {int(stable.sum())}/{len(M)}.", "",
         "| Model | MAE | RMSE | Bias | Stable acc | p vs random pick | False stable | Missed stable | Closest |",
         "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {LABEL.get(r['model'], r['model'])} | {r['MAE']:.1f} | {r['RMSE']:.1f} | {r['bias(pred-DFT)']:+.1f} | "
          f"{r['stable_acc']:.2f} | {r['p_vs_random_pick(one-sided)']:.3f} | {r['false_stable']} | "
          f"{r['missed_stable']} | {'' if pd.isna(r['n_closest']) else int(r['n_closest'])} |"
          for r in Acc.to_dict("records")]
    L += ["", f"Random model pick: expected accuracy {baseline['random_model_pick_expected_acc']:.2f} "
          f"(95% range {baseline['random_model_pick_95pct_range'][0]:.2f}–{baseline['random_model_pick_95pct_range'][1]:.2f}); "
          f"majority class {baseline['majority_class_acc']:.2f}.", "",
          "| Signal | Target | ρ | 95% CI | p | AUROC (flags misclassification) | 1σ cov | 2σ cov |",
          "|---|---|---|---|---|---|---|---|"]
    for r in U.to_dict("records"):
        au = r["AUROC_flags_misclass"]
        c1, c2 = r.get("coverage_1sigma(expect 0.68)", np.nan), r.get("coverage_2sigma(expect 0.95)", np.nan)
        L.append(f"| {r['signal']} | {r['target']} | {r['spearman']:.2f} | [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}] | "
                 f"{r['p']:.3f} | {au:.2f} | {'' if pd.isna(c1) else f'{c1:.2f}'} | {'' if pd.isna(c2) else f'{c2:.2f}'} |")
    L += ["", f"Model farthest from consensus was also the worst model in {outlier_is_worst:.0%} of phases "
          f"(chance {1 / len(models):.0%}), and misclassified in {outlier_is_wrong_side:.0%}.", "",
          "Caveat: the disagreement picks all have high spread, so spread-vs-error correlations are range-"
          "restricted; random controls (--n-random) give the unrestricted comparison."]
    (out / "DFT_EVAL.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("request"); r.add_argument("summary_dir"); r.add_argument("out_dir"); r.add_argument("data_dir")
    r.add_argument("--n", type=int, default=40); r.add_argument("--n-random", type=int, default=0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--one-per-formula", action="store_true")
    d = sp.add_parser("dummy"); d.add_argument("frozen"); d.add_argument("out_csv"); d.add_argument("--seed", type=int, default=1)
    e = sp.add_parser("evaluate"); e.add_argument("frozen"); e.add_argument("dft"); e.add_argument("out_dir")
    a = ap.parse_args()
    {"request": request, "dummy": dummy, "evaluate": evaluate}[a.cmd](a)
