"""Combine all outputs into figures, tables and the 2,020-phase screen.
Run after the array job: python summarize.py <data_dir> <out_root>
Each section is skipped if its inputs are missing, so it can be rerun at any time."""
import json, sys
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm, spearmanr
from common import load, MODELS, LABEL, COLOR, THRESH, style

data, root = sys.argv[1], Path(sys.argv[2])
out = root / "summary"; out.mkdir(parents=True, exist_ok=True)
plt = style()
tr, te, new, F = load(data)
S, scale = {}, {}   # key numbers -> summary.json; sigma recalibration factors
UQ = ["gpr", "nn", "rf"]   # models with a predictive sigma (XGB has none)
have = lambda pat: [m for m in MODELS if (root / pat.format(m)).exists()]

# ============================================================ 1. learning curves
ms = have("learning_curves/{}.csv")
if ms:
    L = pd.concat([pd.read_csv(root / f"learning_curves/{m}.csv") for m in ms])
    g = L.groupby(["model", "n_train"]).MAE.agg(["mean", "std"]).reset_index()
    g.to_csv(out / "lc_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for m in ms:
        d = g[g.model == m]
        ax.plot(d.n_train, d["mean"], "-o", ms=3.5, color=COLOR[m], label=LABEL[m])
        ax.fill_between(d.n_train, d["mean"] - d["std"], d["mean"] + d["std"], color=COLOR[m], alpha=0.12, lw=0)
    ax.set_xscale("log"); ax.set_xlabel("Training structures"); ax.set_ylabel("Held-out MAE (meV/atom)")
    ax.set_title("Learning curves (repeated 5-fold, fixed hyperparameters)", loc="left")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(out / "learning_curves.png"); plt.close(fig)
    piv = g.pivot(index="n_train", columns="model", values="mean")
    cross = []
    for a, b in combinations(ms, 2):
        d = (piv[a] - piv[b]).dropna(); sgn = np.sign(d.values)
        for i in np.where(sgn[:-1] * sgn[1:] < 0)[0]:
            cross.append({"pair": f"{a} vs {b}", "between_n": f"{d.index[i]}-{d.index[i + 1]}",
                          "better_at_small_n": a if d.values[i] < 0 else b})
    pd.DataFrame(cross).to_csv(out / "lc_crossovers.csv", index=False)
    S["learning_curves"] = {"MAE_at_n": piv.round(2).to_dict(), "crossovers": cross}

# ============================================================ 2. grouped splits
msg = have("grouped/{}_preds.csv")
G = pd.concat([pd.read_csv(root / f"grouped/{m}_preds.csv") for m in msg]) if msg else None
if G is not None:
    G["ae"] = (G.mu - G.y).abs()
    tab = G.groupby(["model", "split"]).ae.mean().unstack().reindex(columns=["random", "formula", "pair", "element"])
    tab = tab.loc[[m for m in MODELS if m in tab.index]]
    infl = tab.div(tab["random"], axis=0)
    tab.round(2).to_csv(out / "grouped_mae.csv"); infl.round(2).to_csv(out / "grouped_inflation.csv")
    S["grouped_MAE"] = tab.round(2).to_dict(); S["grouped_inflation_vs_random"] = infl.round(2).to_dict()
    fig, ax = plt.subplots(figsize=(6.4, 3.8)); w = 0.8 / len(tab)
    for i, m in enumerate(tab.index):
        ax.bar(np.arange(4) + i * w, tab.loc[m], w, color=COLOR[m], label=LABEL[m])
    ax.set_xticks(np.arange(4) + 0.4 - w / 2,
                  ["Random 5-fold", "Group: formula", "Group: A pair", "Leave-one-A-out"])
    ax.set_ylabel("Held-out MAE (meV/atom)"); ax.grid(axis="x", visible=False)
    ax.set_title("Random vs grouped splits: how much is interpolation?", loc="left")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(out / "grouped_splits.png"); plt.close(fig)
    el = G[G.split == "element"].groupby(["model", "heldout"]).ae.mean().unstack()
    el = el.loc[[m for m in MODELS if m in el.index]]; el = el[el.mean().sort_values().index]
    el.round(2).to_csv(out / "loeo_mae_by_element.csv")
    fig, ax = plt.subplots(figsize=(11, 2.6))
    im = ax.imshow(el.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(el.shape[1]), el.columns, fontsize=7.5); ax.set_yticks(range(len(el)), [LABEL[m] for m in el.index])
    ax.grid(False); plt.colorbar(im, ax=ax, label="MAE"); ax.set_title("Leave-one-A-element-out MAE by held-out element", loc="left")
    fig.tight_layout(); fig.savefig(out / "loeo_by_element.png"); plt.close(fig)

# ============================================================ 3. importance agreement
vecs = {}
for m in MODELS:
    for kind, col in [("perm", "mean"), ("shap", "mean_abs_shap")]:
        p = root / f"importance/{m}_{kind}.csv"
        if p.exists():
            s = pd.read_csv(p, index_col=0)[col]; vecs[f"{LABEL[m]} | {kind.upper()}"] = s
    p = root / f"final/{m}_native_importance.csv"
    if p.exists():
        vecs[f"{LABEL[m]} | native"] = pd.read_csv(p, index_col=0).iloc[:, 0]
if vecs:
    V = pd.DataFrame(vecs)
    groups = V.loc[[i for i in V.index if str(i).startswith("GROUP:")]]
    V = V.loc[F]
    Vn = V / V.abs().sum()
    Vn.round(4).to_csv(out / "importance_all_normalized.csv"); groups.round(3).to_csv(out / "importance_groups.csv")
    rho = Vn.corr(method="spearman"); rho.round(2).to_csv(out / "importance_spearman.csv")
    top = {c: set(Vn[c].nlargest(10).index) for c in Vn}
    jac = pd.DataFrame({a: {b: len(top[a] & top[b]) / len(top[a] | top[b]) for b in top} for a in top})
    jac.round(2).to_csv(out / "importance_top10_jaccard.csv")
    fig, ax = plt.subplots(figsize=(1.2 + 0.55 * len(rho), 0.8 + 0.5 * len(rho)))
    im = ax.imshow(rho.values, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
    ax.set_xticks(range(len(rho)), rho.columns, rotation=60, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(rho)), rho.columns, fontsize=7.5)
    for i in range(len(rho)):
        for j in range(len(rho)):
            ax.text(j, i, f"{rho.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
    plt.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ over 50 features")
    ax.set_title("Do importance rankings agree?", loc="left"); fig.tight_layout()
    fig.savefig(out / "importance_agreement.png"); plt.close(fig)
    agn = [c for c in Vn if "native" not in c]
    order = Vn[agn].mean(1).nlargest(15).index[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    mk = {"PERM": "o", "SHAP": "s"}
    for c in agn:
        m = [k for k in MODELS if LABEL[k] == c.split(" | ")[0]][0]
        ax.scatter(Vn.loc[order, c], range(len(order)), color=COLOR[m], marker=mk[c.split(" | ")[1]],
                   s=22, alpha=0.85, label=c)
    ax.set_yticks(range(len(order)), order); ax.set_xlabel("Normalized importance")
    ax.set_title("Top 15 features (circles = permutation, squares = SHAP)", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=6.5, loc="lower right"); fig.tight_layout()
    fig.savefig(out / "importance_top15.png"); plt.close(fig)
    S["importance_top5"] = {c: list(Vn[c].nlargest(5).index) for c in Vn}
    S["importance_groups"] = groups.round(3).to_dict()

# ============================================================ 4. smoothness: error vs steepness
gp = root / "smoothness/grad_norm.csv"
if G is not None and gp.exists():
    R = G[(G.split == "random") & (G.repeat == 0)].merge(pd.read_csv(gp), on="No")
    R["bin"] = pd.qcut(R.grad_norm_gpr, 4, labels=["flattest 25%", "2nd", "3rd", "steepest 25%"])
    eb = R.groupby(["model", "bin"], observed=True).ae.mean().unstack().loc[[m for m in MODELS if m in msg]]
    eb.round(2).to_csv(out / "error_by_steepness.csv")
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for m in eb.index:
        ax.plot(range(4), eb.loc[m], "-o", color=COLOR[m], label=LABEL[m])
    ax.set_xticks(range(4), eb.columns); ax.set_xlabel("Local steepness of E$_{hull}$ surface (GPR gradient)")
    ax.set_ylabel("Held-out MAE (random 5-fold)"); ax.legend(frameon=False)
    ax.set_title("Where the surface is steep, step functions fall behind", loc="left", fontsize=9.5)
    fig.tight_layout(); fig.savefig(out / "error_by_steepness.png"); plt.close(fig)
    S["error_by_steepness"] = eb.round(2).to_dict()
    ps = root / "smoothness/path_summary.csv"
    if ps.exists():
        S["path_roughness_median"] = pd.read_csv(ps, index_col=0).round(3).to_dict()


# ============================================================ 5. uncertainty quality
def uq_stats(y, mu, sd):
    e, z = mu - y, (mu - y) / sd
    lv = np.linspace(0.01, 0.99, 50)
    obs = np.array([(np.abs(z) <= norm.ppf(0.5 + l / 2)).mean() for l in lv])
    return {"n": len(y), "MAE": np.abs(e).mean(), "mean_sigma": sd.mean(),
            "spearman_sigma_abs_err": spearmanr(sd, np.abs(e))[0],
            "cover_1sigma(68%)": (np.abs(z) <= 1).mean(), "cover_2sigma(95%)": (np.abs(z) <= 2).mean(),
            "z_rms(1=calibrated)": np.sqrt((z ** 2).mean()),
            "NLL": np.mean(0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * z ** 2),
            "miscal_area": np.abs(obs - lv).mean()}, lv, obs


def retention(y, mu, sd):
    o = np.argsort(sd); e = np.abs(mu - y)[o]
    fr = np.arange(1, len(e) + 1) / len(e)
    return fr, np.cumsum(e) / np.arange(1, len(e) + 1), np.cumsum(np.sort(np.abs(mu - y))) / np.arange(1, len(e) + 1)


sets = {}
for m in UQ:
    if G is not None and m in msg:
        g_ = G[G.model == m]
        sets[(m, "random CV")] = g_[(g_.split == "random") & (g_.repeat == 0)]
        sets[(m, "leave-one-A-out")] = g_[g_.split == "element"]
    p = root / f"final/{m}_test.csv"
    if p.exists():
        sets[(m, "fixed test (40)")] = pd.read_csv(p)
if sets:
    # recalibration factor fit ONLY on random-CV rows from the training set
    for m in UQ:
        if (m, "random CV") in sets:
            d = sets[(m, "random CV")]; d = d[~d.is_test]
            scale[m] = float(np.sqrt((((d.mu - d.y) / d.sigma) ** 2).mean()))
    rows, curves = [], {}
    for (m, s), d in sets.items():
        d = d[d.sigma > 0]
        for cal in ["raw", "recalibrated"]:
            if cal == "recalibrated" and m not in scale: continue
            sd = d.sigma.values * (scale[m] if cal == "recalibrated" else 1)
            st, lv, obs = uq_stats(d.y.values, d.mu.values, sd)
            rows.append({"model": m, "set": s, "sigma": cal, **st}); curves[(m, s, cal)] = (lv, obs)
    U = pd.DataFrame(rows); U.round(3).to_csv(out / "uncertainty_metrics.csv", index=False)
    S["uncertainty"] = U.round(3).to_dict("records"); S["sigma_scale_factor"] = scale
    setnames = [s for s in ["random CV", "leave-one-A-out", "fixed test (40)"] if any(k[1] == s for k in sets)]
    fig, axs = plt.subplots(2, len(setnames), figsize=(4 * len(setnames), 7.4), squeeze=False)
    for j, s in enumerate(setnames):
        ax = axs[0, j]; ax.plot([0, 1], [0, 1], color="#6b6b6b", ls="--", lw=1)
        for m in UQ:
            for cal, ls in [("raw", "-"), ("recalibrated", ":")]:
                if (m, s, cal) in curves:
                    ax.plot(*curves[(m, s, cal)], ls, color=COLOR[m], label=f"{LABEL[m]} ({cal})")
        ax.set(xlabel="Expected coverage", ylabel="Observed coverage", title=s)
        if j == 0: ax.legend(frameon=False, fontsize=6.5)
        ax = axs[1, j]
        for m in UQ:
            if (m, s) in sets:
                d = sets[(m, s)]; fr, mae, orc = retention(d.y.values, d.mu.values, d.sigma.values)
                ax.plot(fr, mae, color=COLOR[m], label=LABEL[m]); ax.plot(fr, orc, color=COLOR[m], lw=0.8, ls=":")
                ax.axhline(np.abs(d.mu - d.y).mean(), color=COLOR[m], lw=0.6, ls="--")
        ax.set(xlabel="Fraction kept (lowest σ first)", ylabel="MAE of kept", title="Keep only confident predictions")
        if j == 0: ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Calibration (top) and σ-ranked retention (bottom; dotted = oracle, dashed = keep all)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "uncertainty_calibration.png"); plt.close(fig)

# ============================================================ 6. screening the 2,020
ms2 = have("final/{}_predict2020.csv")
if ms2:
    N = new[["No", "Formula", "A_pair"]].copy()
    for m in ms2:
        d = pd.read_csv(root / f"final/{m}_predict2020.csv")
        N[f"mu_{m}"] = d.mu.values; N[f"sigma_{m}"] = d.sigma.values
        if m in scale: N[f"P_stable_{m}"] = norm.cdf((THRESH - d.mu) / (d.sigma * scale[m]))
    mu = N[[f"mu_{m}" for m in ms2]]
    N["consensus_mean"] = mu.mean(1); N["model_spread"] = mu.std(1)
    N["n_models_stable"] = (mu <= THRESH).sum(1)
    pcols = [c for c in N if c.startswith("P_stable_")]
    N["P_stable_min"] = N[pcols].min(1) if pcols else np.nan
    trainA = set(tr.A_set.explode()) | set(te.A_set.explode())
    trainP = set(tr.A_pair) | set(te.A_pair)
    N["pair_seen_in_training"] = N.A_pair.isin(trainP)
    N.round(3).sort_values("consensus_mean").to_csv(out / "screen_2020_all.csv", index=False)
    agree = {}
    for a, b in combinations(ms2, 2):
        sa, sb = N[f"mu_{a}"] <= THRESH, N[f"mu_{b}"] <= THRESH
        po = (sa == sb).mean(); pe = sa.mean() * sb.mean() + (1 - sa.mean()) * (1 - sb.mean())
        agree[f"{a}-{b}"] = {"spearman": spearmanr(N[f"mu_{a}"], N[f"mu_{b}"])[0],
                             "class_agreement": po, "cohen_kappa": (po - pe) / (1 - pe)}
    short = N[(N.n_models_stable == len(ms2))]
    if pcols: short = short[short.P_stable_min >= 0.95]
    short = short.sort_values("consensus_mean")
    short.round(2).to_csv(out / "shortlist_stable.csv", index=False)
    dis = N[(N.n_models_stable > 0) & (N.n_models_stable < len(ms2))].sort_values("model_spread", ascending=False)
    dis.head(40).round(2).to_csv(out / "disagreement_top40_for_DFT.csv", index=False)
    S["screen_2020"] = {"n": len(N), "n_stable_by_model": {m: int((N[f"mu_{m}"] <= THRESH).sum()) for m in ms2},
                        "n_all_models_stable": int((N.n_models_stable == len(ms2)).sum()),
                        "n_models_split": int(len(dis)), "n_shortlist": int(len(short)),
                        "n_shortlist_on_hull(consensus<=0)": int((short.consensus_mean <= 0).sum()),
                        "pairwise": agree, "shortlist_top20": short.Formula.head(20).tolist()}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    ax = axs[0]
    sc = ax.scatter(N.consensus_mean, N.model_spread, c=N.n_models_stable, cmap="viridis", s=6, alpha=0.7)
    ax.axvline(THRESH, color="#6b6b6b", ls="--", lw=1); plt.colorbar(sc, ax=ax, label="# models predicting ≤ 50")
    ax.scatter(short.consensus_mean, short.model_spread, s=14, facecolor="none", edgecolor="crimson", lw=0.8, label="shortlist")
    ax.set(xlabel="Consensus E$_{hull}$ (meV/atom)", ylabel="Spread across models (SD)"); ax.legend(frameon=False)
    ax.set_title("2,020 uncomputed phases: agreement map", loc="left")
    ax = axs[1]
    if "sigma_gpr" in N and "sigma_nn" in N:
        ax.scatter(N.sigma_gpr * scale.get("gpr", 1), N.model_spread, s=5, alpha=0.5, color=COLOR["gpr"], label="GPR σ (recal.)")
        ax.scatter(N.sigma_nn * scale.get("nn", 1), N.model_spread, s=5, alpha=0.5, color=COLOR["nn"], label="NN σ (recal.)")
        ax.set(xlabel="Model's own σ", ylabel="Spread across models")
        ax.legend(frameon=False); ax.set_title("Does own σ flag where models disagree?", loc="left")
        S["screen_2020"]["spearman_sigma_vs_spread"] = {m: spearmanr(N[f"sigma_{m}"], N.model_spread)[0]
                                                        for m in UQ if f"sigma_{m}" in N}
    fig.tight_layout(); fig.savefig(out / "screen_2020.png"); plt.close(fig)

(out / "summary.json").write_text(json.dumps(S, indent=2, default=float))
print(json.dumps(S, indent=2, default=float)[:6000])
