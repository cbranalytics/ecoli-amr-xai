"""Session 7a: publication figures (600-dpi PNG + vector PDF) from verified pipeline outputs.

Every number drawn here is read from the Session 1-6 tables; nothing is typed in by hand.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
STATE = json.loads((ROOT / "PROJECT_STATE.json").read_text())
T, SH, WET = ROOT / "results/tables", ROOT / "results/shap", ROOT / "results/wetlab"
FIG = ROOT / "results/figures"
FEAT = ROOT / "data/processed/features"
DRUGS = STATE["selected_drugs"]
SEED = STATE["seed"]
DPI = 600

ABBR = {"ciprofloxacin": "CIP", "ceftriaxone": "CRO", "gentamicin": "GEN",
        "trimethoprim-sulfamethoxazole": "SXT", "ampicillin": "AMP"}
NICE = {"ciprofloxacin": "Ciprofloxacin", "ceftriaxone": "Ceftriaxone", "gentamicin": "Gentamicin",
        "trimethoprim-sulfamethoxazole": "Trimethoprim-sulfamethoxazole", "ampicillin": "Ampicillin"}
SPLITS = ["A_random_cv", "B_snp_cluster_cv", "C_temporal", "D_geographic"]
SPLIT_LAB = {"A_random_cv": "Random CV", "B_snp_cluster_cv": "SNP-cluster CV",
             "C_temporal": "Temporal holdout", "D_geographic": "Geographic holdout"}
MODEL_LAB = {"logreg": "Logistic regression", "random_forest": "Random forest",
             "xgboost": "XGBoost", "lightgbm": "LightGBM", "rule_based": "Rule-based"}

# Okabe-Ito
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
      "grey": "#8C8C8C"}
DRUG_COL = dict(zip(DRUGS, [OI["blue"], OI["orange"], OI["green"], OI["purple"], OI["sky"]]))
SPLIT_COL = dict(zip(SPLITS, [OI["grey"], OI["blue"], OI["orange"], OI["vermillion"]]))
R_COL, S_COL = OI["vermillion"], OI["sky"]
PRES_COL, PRES_ABS = OI["purple"], OI["sky"]
ROLE_COL = {"Universal Causal Candidate": OI["green"],
            "Cross-Class / Co-Resistance Hitchhiker": OI["vermillion"]}


def style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "figure.dpi": 100,
    })


def panel(ax, letter: str, x: float = -0.12, y: float = 1.04) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12, fontweight="bold",
            va="bottom", ha="left")


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=DPI)
    plt.close(fig)
    print(f"  wrote {name}.png/.pdf")


def best_models() -> dict:
    return json.loads((T / "headline_numbers.json").read_text())["best_model"]


# ---------------------------------------------------------------------------
def fig1() -> None:
    mp = pd.read_parquet(ROOT / "data/processed/modeling_primary.parquet")
    iso = mp.drop_duplicates("biosample_acc")
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.35)

    # A: R/S per drug
    ax = fig.add_subplot(gs[0, 0])
    cnt = mp.groupby(["antibiotic", "y"]).size().unstack(fill_value=0).reindex(DRUGS)
    x = np.arange(len(DRUGS))
    ax.bar(x, cnt[0], color=S_COL, label="Susceptible", width=0.65)
    ax.bar(x, cnt[1], bottom=cnt[0], color=R_COL, label="Resistant", width=0.65)
    for i, d in enumerate(DRUGS):
        tot = cnt.loc[d].sum()
        ax.text(i, tot + 80, f"{tot:,}\n{100 * cnt.loc[d, 1] / tot:.1f}% R", ha="center",
                va="bottom", fontsize=6)
    ax.set_xticks(x, [ABBR[d] for d in DRUGS])
    ax.set_ylabel("Isolates")
    ax.set_ylim(0, cnt.sum(axis=1).max() * 1.45)
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.0))
    ax.set_title("Primary cohort by antibiotic", loc="left")
    panel(ax, "A", x=-0.2)

    # B: collection year
    ax = fig.add_subplot(gs[0, 1])
    yr = iso.collection_year.dropna().astype(int)
    yc = yr.value_counts().sort_index()
    ax.bar(yc.index, yc.values, color=OI["blue"], width=0.8)
    cut = 2023
    ax.axvline(cut - 0.5, color=OI["vermillion"], ls="--", lw=1)
    ax.text(yc.index.min() + 0.5, yc.max() * 0.95, f"dashed: temporal cutoff {cut}\ndotted: CRO cutoff 2020", ha="left",
            va="top", fontsize=6, color=OI["vermillion"])
    ax.axvline(2020 - 0.5, color=OI["vermillion"], ls=":", lw=0.8)
    ax.set_xlabel("Collection year")
    ax.set_ylabel("Unique isolates")
    n_missing = int(iso.collection_year.isna().sum())
    ax.set_title(f"Collection year (n={len(yr):,}; {n_missing} missing)", loc="left")
    panel(ax, "B", x=-0.2)

    # C: top 10 countries coloured by region
    ax = fig.add_subplot(gs[1, 0])
    cc = iso.groupby(["country", "region"]).size().reset_index(name="n") \
        .sort_values("n", ascending=False).head(10).iloc[::-1]
    regions = list(dict.fromkeys(cc.region[::-1]))
    rcol = dict(zip(regions, [OI["blue"], OI["orange"], OI["green"], OI["purple"],
                              OI["sky"], OI["vermillion"], OI["yellow"], OI["grey"]]))
    ax.barh(cc.country, cc.n, color=[rcol[r] for r in cc.region])
    ax.set_xscale("log")
    ax.set_xlabel("Unique isolates (log scale)")
    for yv, n in enumerate(cc.n):
        ax.text(n * 1.08, yv, f"{n:,}", va="center", fontsize=6)
    ax.set_xlim(right=cc.n.max() * 4)
    ax.legend(handles=[Patch(color=rcol[r], label=r) for r in regions], loc="lower right",
              fontsize=6)
    ax.set_title("Top 10 countries (coloured by region)", loc="left")
    panel(ax, "C", x=-0.32)

    # D: SNP-cluster size distribution
    ax = fig.add_subplot(gs[1, 1])
    sizes = iso.groupby("cluster_id").size()
    single = int(iso.is_singleton.sum())
    real = sizes[~sizes.index.str.startswith("SINGLETON_")]
    bins = np.unique(np.logspace(0, np.log10(real.max() + 1), 25).astype(int))
    ax.hist(real, bins=bins, color=OI["green"], edgecolor="white", lw=0.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Isolates per SNP cluster")
    ax.set_ylabel("Number of clusters")
    ax.set_title(f"SNP-cluster sizes ({len(real):,} clusters; {single:,} singletons)", loc="left")
    ax.text(0.97, 0.95, f"largest cluster: {real.max():,}\nmedian: {int(real.median())}",
            transform=ax.transAxes, ha="right", va="top", fontsize=6)
    panel(ax, "D", x=-0.2)
    save(fig, "fig1_cohort_and_study_design")


# ---------------------------------------------------------------------------
def fig2() -> None:
    m = pd.read_csv(T / "master_performance_table.csv")
    lk = pd.read_csv(T / "leakage_inflation_table.csv")
    best = best_models()
    rows = []
    for d in DRUGS:
        rows.append(m[(m.antibiotic == d) & (m.model_name == best[d]) & (m.feature_tier == "tier2")
                      & (m.calibration == "none") & m.split_type.isin(SPLITS)])
    b = pd.concat(rows)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw={"wspace": 0.42,
                                                                     "width_ratios": [1, 1, 1.1]})
    fig.subplots_adjust(wspace=0.5)
    off = np.linspace(-0.27, 0.27, 4)
    for ax, (met, lab), letter in zip(axes[:2], [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")], "AB"):
        for j, s in enumerate(SPLITS):
            g = b[b.split_type == s].set_index("antibiotic").reindex(DRUGS)
            xs = np.arange(len(DRUGS)) + off[j]
            ax.errorbar(xs, g[met], yerr=[g[met] - g[f"{met}_ci_lo"], g[f"{met}_ci_hi"] - g[met]],
                        fmt="o", ms=3.5, color=SPLIT_COL[s], ecolor=SPLIT_COL[s], elinewidth=0.9,
                        capsize=1.5, label=SPLIT_LAB[s])
        ax.set_xticks(range(len(DRUGS)), [ABBR[d] for d in DRUGS])
        ax.set_ylabel(f"{lab} (95% CI)")
        ax.set_title(f"{lab} by split", loc="left")
        ax.grid(axis="y", lw=0.3, alpha=0.5)
        panel(ax, letter, x=-0.25)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.15, -0.12), ncol=4, fontsize=6, handletextpad=0.2)
    axes[0].set_ylim(0.9, 1.0)

    # C: pooled vs matched inflation
    ax = axes[2]
    lb = lk[(lk.feature_tier == "tier2") & lk.is_best_model.astype(bool)]
    comps = [("A_minus_Cluster", "Random − cluster"), ("A_minus_Temporal", "Random − temporal"),
             ("A_minus_Geo", "Random − geographic")]
    ylab, ypos = [], []
    yv = 0
    for c, clab in comps:
        for d in DRUGS:
            r = lb[(lb.antibiotic == d) & (lb.comparison == c)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.plot(r.Delta_AUC_pooled, yv, marker="o", mfc="white", mec=DRUG_COL[d], ms=4, ls="")
            ax.errorbar(r.matched_d_auc, yv, xerr=[[r.matched_d_auc - r.matched_d_auc_ci_lo],
                                                   [r.matched_d_auc_ci_hi - r.matched_d_auc]],
                        fmt="o", ms=4, color=DRUG_COL[d], elinewidth=0.9, capsize=1.5)
            ax.plot([r.Delta_AUC_pooled, r.matched_d_auc], [yv, yv], color=DRUG_COL[d], lw=0.5,
                    alpha=0.6)
            ylab.append(ABBR[d])
            ypos.append(yv)
            yv += 1
        ax.text(0.02, yv - 5.45, clab, transform=ax.get_yaxis_transform(), fontsize=6, ha="left",
                va="center", color="0.3", fontweight="bold", zorder=5,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        yv += 0.8
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(ypos, ylab, fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("ΔROC-AUC (random − comparator)")
    ax.set_title("Leakage inflation", loc="left")
    ax.legend(handles=[Line2D([], [], marker="o", mfc="white", mec="k", ls="", label="pooled"),
                       Line2D([], [], marker="o", color="k", ls="", label="matched isolates (95% CI)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6)
    panel(ax, "C", x=-0.2)
    save(fig, "fig2_leakage_inflation_benchmark")


# ---------------------------------------------------------------------------
def fig3() -> None:
    m = pd.read_csv(T / "master_performance_table.csv")
    ab = pd.read_csv(T / "feature_ablation_table.csv")
    best = best_models()
    b = m[(m.split_type == "B_snp_cluster_cv") & (m.calibration == "none")]
    conds = [("rule_based", "tier2", "Rule-based", OI["grey"]),
             ("best", "tier1", "Tier 1: acquired genes", OI["sky"]),
             ("best", "tier2", "Tier 2: + point mutations", OI["blue"]),
             ("best", "tier3", "Tier 3: + engineered", OI["purple"])]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), gridspec_kw={"wspace": 0.4})
    off = np.linspace(-0.27, 0.27, 4)
    for ax, met, lab, letter in zip(axes[:2], ["roc_auc", "pr_auc"], ["ROC-AUC", "PR-AUC"], "AB"):
        for j, (mn, tier, clab, col) in enumerate(conds):
            vals, lo, hi = [], [], []
            for d in DRUGS:
                r = b[(b.antibiotic == d) & (b.feature_tier == tier)
                      & (b.model_name == (best[d] if mn == "best" else mn))].iloc[0]
                vals.append(r[met])
                lo.append(r[met] - r.get(f"{met}_ci_lo", np.nan))
                hi.append(r.get(f"{met}_ci_hi", np.nan) - r[met])
            xs = np.arange(len(DRUGS)) + off[j]
            ax.bar(xs, vals, width=0.16, color=col, label=clab)
            if not np.all(np.isnan(lo)):
                ax.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor="k", elinewidth=0.6,
                            capsize=1)
        ax.set_xticks(range(len(DRUGS)), [ABBR[d] for d in DRUGS])
        ax.set_ylim(0.5 if met == "roc_auc" else 0.3, 1.0)
        ax.set_ylabel(f"{lab}, SNP-cluster CV")
        ax.set_title(f"{lab} by feature tier", loc="left")
        panel(ax, letter, x=-0.25)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.2, -0.12), ncol=4, fontsize=6)
    # highlight CIP jump
    i = DRUGS.index("ciprofloxacin")
    r1 = b[(b.antibiotic == "ciprofloxacin") & (b.feature_tier == "tier1")
           & (b.model_name == best["ciprofloxacin"])].roc_auc.iloc[0]
    r2 = b[(b.antibiotic == "ciprofloxacin") & (b.feature_tier == "tier2")
           & (b.model_name == best["ciprofloxacin"])].roc_auc.iloc[0]
    axes[0].set_ylim(0.5, 1.06)
    axes[0].text(i, 1.005, f"tier1→2 +{r2 - r1:.3f}", fontsize=6, color=OI["vermillion"],
                 fontweight="bold", ha="center", va="bottom")

    # C: tier2 - tier1 delta AUC per model with CI
    ax = axes[2]
    a = ab[ab.comparison == "tier2_vs_tier1"]
    models = ["logreg", "random_forest", "xgboost", "lightgbm"]
    mcol = dict(zip(models, [OI["grey"], OI["green"], OI["blue"], OI["orange"]]))
    off2 = np.linspace(-0.24, 0.24, 4)
    for j, mn in enumerate(models):
        g = a[a.model_name == mn].set_index("antibiotic").reindex(DRUGS)
        xs = np.arange(len(DRUGS)) + off2[j]
        ax.errorbar(xs, g.d_auc, yerr=[g.d_auc - g.d_auc_ci_lo, g.d_auc_ci_hi - g.d_auc], fmt="o",
                    ms=3, color=mcol[mn], elinewidth=0.8, capsize=1.2, label=MODEL_LAB[mn])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(DRUGS)), [ABBR[d] for d in DRUGS])
    ax.set_ylabel("ΔROC-AUC, tier 2 − tier 1 (95% CI)")
    ax.set_title("Gain from point mutations", loc="left")
    ax.legend(fontsize=5.5, loc="upper right")
    panel(ax, "C", x=-0.25)
    save(fig, "fig3_feature_ablation_and_baselines")


# ---------------------------------------------------------------------------
def fig4() -> None:
    m = pd.read_csv(T / "master_performance_table.csv")
    cal = pd.read_csv(T / "calibration_table.csv")
    pr = pd.read_parquet(T / "all_predictions.parquet")
    cp = pd.read_parquet(T / "calibrated_predictions.parquet")
    best = best_models()
    fig = plt.figure(figsize=(7.4, 4.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.25, 1], hspace=0.62, wspace=0.45)
    ax_v = fig.add_subplot(gs[0, :3])
    ax_m = fig.add_subplot(gs[0, 3:])
    conds = [("rule_based", "B_snp_cluster_cv", "Rule-based, cluster CV", OI["grey"]),
             ("best", "B_snp_cluster_cv", "ML, cluster CV", OI["blue"]),
             ("best", "C_temporal", "ML, temporal", OI["orange"]),
             ("best", "D_geographic", "ML, geographic", OI["vermillion"])]
    off = np.linspace(-0.27, 0.27, 4)
    for ax, met, thr, lab in ((ax_v, "VME_pct", 1.5, "VME (%)"), (ax_m, "ME_pct", 3.0, "ME (%)")):
        for j, (mn, s, clab, col) in enumerate(conds):
            vals, lo, hi = [], [], []
            for d in DRUGS:
                r = m[(m.antibiotic == d) & (m.split_type == s) & (m.feature_tier == "tier2")
                      & (m.calibration == "none")
                      & (m.model_name == (best[d] if mn == "best" else mn))].iloc[0]
                vals.append(r[met])
                lo.append(r[met] - r[f"{met}_ci_lo"])
                hi.append(r[f"{met}_ci_hi"] - r[met])
            xs = np.arange(len(DRUGS)) + off[j]
            ax.bar(xs, vals, width=0.16, color=col, label=clab)
            ax.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor="k", elinewidth=0.6, capsize=1)
        ax.axhline(thr, color="k", ls="--", lw=0.9)
        ax.set_xticks(range(len(DRUGS)), [ABBR[d] for d in DRUGS])
        ax.set_ylabel(f"{lab}, 95% CI")
    h_, l_ = ax_v.get_legend_handles_labels()
    h_.append(Line2D([], [], color="k", ls="--", lw=0.9))
    l_.append("FDA limit (VME 1.5%, ME 3.0%)")
    ax_v.legend(h_, l_, loc="upper left", bbox_to_anchor=(0.0, -0.13), fontsize=6, ncol=5, columnspacing=1.0)
    ax_v.set_title("Very major errors (resistant called susceptible)", loc="left")
    ax_m.set_title("Major errors", loc="left")
    panel(ax_v, "A", x=-0.1)

    edges = np.linspace(0, 1, 11)
    for i, d in enumerate(DRUGS):
        ax = fig.add_subplot(gs[1, i])
        mn = best[d]
        un = pr[(pr.antibiotic == d) & (pr.split_type == "B_snp_cluster_cv")
                & (pr.feature_tier == "tier2") & (pr.model_name == mn)]
        iso = cp[(cp.antibiotic == d) & (cp.split_type == "B_snp_cluster_cv")
                 & (cp.model_name == mn) & (cp.calibration == "isotonic")]
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.6, ls=":")
        for df, lab, col, mk in ((un, "none", OI["vermillion"], "o"), (iso, "isotonic", OI["blue"], "s")):
            idx = np.clip(np.digitize(df.y_prob, edges) - 1, 0, 9)
            g = pd.DataFrame({"b": idx, "p": df.y_prob.values, "y": df.y_true.values}) \
                .groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
            g = g[g.n >= 10]
            ax.plot(g.p, g.y, marker=mk, ms=2.5, lw=0.9, color=col,
                    label="Uncalibrated" if lab == "none" else "Isotonic")
            c = cal[(cal.antibiotic == d) & (cal.split_type == "B_snp_cluster_cv")
                    & (cal.model_name == mn) & (cal.calibration == lab)].iloc[0]
            ax.text(0.03, 0.97 - (0 if lab == "none" else 0.2),
                    f"Brier {c.brier:.3f}\nECE {c.ece_10bin:.3f}", transform=ax.transAxes,
                    fontsize=5, va="top", color=col)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_title(f"{ABBR[d]} ({MODEL_LAB[mn]})", fontsize=7)
        ax.set_xlabel("Predicted P(R)", fontsize=6)
        if i == 0:
            ax.set_ylabel("Observed fraction R", fontsize=6)
            panel(ax, "B", x=-0.5, y=1.12)
        else:
            ax.set_yticklabels([])
        ax.tick_params(labelsize=5.5)
        if i == len(DRUGS) - 1:
            ax.legend(fontsize=5, loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.2)
    save(fig, "fig4_clinical_errors_and_calibration")


# ---------------------------------------------------------------------------
def shap_points(drug: str, feats: list[str]):
    spl = pd.read_parquet(ROOT / "data/splits" / f"{drug}_splits.parquet", columns=["biosample_acc"])
    x = sp.load_npz(FEAT / f"{drug}__tier2_acquired_plus_point.npz").tocsc()
    cols = json.loads((FEAT / f"{drug}__tier2_acquired_plus_point.columns.json").read_text())
    ci = {c: i for i, c in enumerate(cols)}
    ri = {b: i for i, b in enumerate(spl.biosample_acc)}
    out = {f: ([], []) for f in feats}
    for k in range(5):
        z = np.load(SH / "arrays" / f"{drug}__tree__B_snp_cluster_cv__fold{k}.npz", allow_pickle=True)
        zc = {c: i for i, c in enumerate(z["columns"])}
        rows = np.array([ri[b] for b in z["biosample_acc"]])
        for f in feats:
            if f not in zc:
                continue
            out[f][0].append(z["shap_values"][:, zc[f]])
            out[f][1].append(np.asarray(x[rows, ci[f]].todense()).ravel() > 0)
    return {f: (np.concatenate(v[0]), np.concatenate(v[1])) for f, v in out.items() if v[0]}


def fig5() -> None:
    st = pd.read_csv(SH / "shap_stability_summary.csv")
    show = ["ciprofloxacin", "ceftriaxone", "gentamicin"]
    fig = plt.figure(figsize=(7.4, 6.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.42], wspace=0.95, hspace=0.55)
    rng = np.random.default_rng(SEED)
    for i, d in enumerate(show):
        ax = fig.add_subplot(gs[0, i])
        top = st[st.antibiotic == d].sort_values("mean_abs_shap_B", ascending=False).head(15)
        pts = shap_points(d, list(top.feature))
        for y, f in enumerate(top.feature):
            if f not in pts:
                continue
            v, present = pts[f]
            jit = rng.normal(0, 0.09, len(v)).clip(-0.3, 0.3)
            ax.scatter(v[~present], y + jit[~present], s=0.6, c=PRES_ABS, alpha=0.35, lw=0,
                       rasterized=True)
            ax.scatter(v[present], y + jit[present], s=0.6, c=PRES_COL, alpha=0.5, lw=0,
                       rasterized=True)
        ax.set_yticks(range(len(top)), top.feature, fontsize=5.5)
        for lab, role in zip(ax.get_yticklabels(), top.feature_role):
            lab.set_color(ROLE_COL.get(role, "0.35"))
            if role in ROLE_COL:
                lab.set_fontweight("bold")
        ax.invert_yaxis()
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("SHAP value (log-odds R)", fontsize=6)
        ax.tick_params(axis="x", labelsize=5.5)
        ax.set_title(NICE[d], fontsize=7.5, loc="left")
        panel(ax, "ABC"[i], x=-0.75, y=1.02)
    fig.legend(handles=[Line2D([], [], marker="o", color=PRES_COL, ls="", ms=3, label="feature present"),
                        Line2D([], [], marker="o", color=PRES_ABS, ls="", ms=3, label="feature absent"),
                        Patch(color=ROLE_COL["Universal Causal Candidate"], label="universal causal candidate"),
                        Patch(color=ROLE_COL["Cross-Class / Co-Resistance Hitchhiker"],
                              label="cross-class hitchhiker"),
                        Patch(color="0.35", label="other / unstable")],
               loc="upper center", ncol=5, fontsize=6, bbox_to_anchor=(0.5, 0.395))

    ax = fig.add_subplot(gs[1, :])
    mcols = {"top15_jaccard_mean_within_B": "Jaccard top-15, across cluster-CV folds",
             "top15_jaccard_B_vs_D": "Jaccard top-15, cluster CV vs geographic holdout",
             "spearman_top30_mean_within_B": "Spearman top-30, across cluster-CV folds",
             "spearman_tree_vs_linear_B": "Spearman, tree vs linear SHAP ranking"}
    h = st.groupby("antibiotic")[list(mcols)].first().reindex(DRUGS)
    roles = st.groupby("antibiotic").feature_role.value_counts().unstack(fill_value=0).reindex(DRUGS)
    h.index = [f"{ABBR[d]}\nU{roles.loc[d].get('Universal Causal Candidate', 0)}"
               f" / H{roles.loc[d].get('Cross-Class / Co-Resistance Hitchhiker', 0)}" for d in DRUGS]
    h.columns = list(mcols.values())
    sns.heatmap(h.T, ax=ax, cmap="viridis", vmin=0, vmax=1, annot=True, fmt=".2f",
                annot_kws={"fontsize": 7}, cbar_kws={"label": "agreement", "pad": 0.02},
                linewidths=0.6, linecolor="white")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=6.5)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=6.5)
    ax.set_title("SHAP explanation stability (U / H = universal causal candidates / cross-class "
                 "hitchhikers among ranked features)", fontsize=7.5, loc="left")
    panel(ax, "D", x=-0.3, y=1.04)
    save(fig, "fig5_shap_summary_and_stability")


# ---------------------------------------------------------------------------
def fig6() -> None:
    dc = pd.read_csv(SH / "discordant_error_analysis.csv")
    st = pd.read_csv(SH / "shap_stability_summary.csv")
    w = pd.read_csv(WET / "wetlab_pcr_target_recommendations.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), gridspec_kw={"wspace": 0.38,
                                                                     "width_ratios": [1.1, 0.85]})
    ax = axes[0]
    ml = dc[dc.model_name != "rule_based"]
    labels, ypos, y = [], [], 0
    for s, slab in (("B_snp_cluster_cv", "cluster CV"), ("D_geographic", "geographic")):
        for d in DRUGS:
            r = ml[(ml.antibiotic == d) & (ml.split_type == s)].iloc[0]
            z = r.VME_n_zero_known_determinants
            carr = r.n_VME - z
            kg = r.ME_n_carrying_known_gene
            ax.barh(y, -z, color=OI["vermillion"], height=0.7)
            ax.barh(y, -carr, left=-z, color="#F2B8A0", height=0.7)
            ax.barh(y, kg, color=OI["blue"], height=0.7)
            ax.barh(y, r.n_ME - kg, left=kg, color="#A9CCE3", height=0.7)
            labels.append(f"{ABBR[d]} · {slab}")
            ypos.append(y)
            y += 1
        y += 0.6
    ax.axvline(0, color="k", lw=0.7)
    ax.set_yticks(ypos, labels, fontsize=6)
    ax.invert_yaxis()
    lim = max(abs(ax.get_xlim()[0]), ax.get_xlim()[1])
    ax.set_xlim(-lim, lim)
    ticks = ax.get_xticks()
    ax.set_xticks(ticks, [f"{abs(int(t))}" for t in ticks])
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("← VME isolates      |      ME isolates →")
    ax.set_title("Failure modes of the explained model", loc="left")
    ax.legend(handles=[Patch(color=OI["vermillion"], label="VME: no known determinant"),
                       Patch(color="#F2B8A0", label="VME: determinant present"),
                       Patch(color=OI["blue"], label="ME: known gene present"),
                       Patch(color="#A9CCE3", label="ME: no known gene")],
              fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    panel(ax, "A", x=-0.3)

    ax = axes[1]
    from importlib import import_module  # noqa: F401
    on = {"ciprofloxacin": {"quinolone", "aminoglycoside+quinolone"},
          "ceftriaxone": {"beta-lactam (ESBL/broad-spectrum)", "beta-lactam (plasmid AmpC)",
                          "beta-lactam (carbapenemase)", "beta-lactam"},
          "gentamicin": {"aminoglycoside", "aminoglycoside+quinolone"},
          "trimethoprim-sulfamethoxazole": {"trimethoprim", "sulfonamide"},
          "ampicillin": {"beta-lactam", "beta-lactam (ESBL/broad-spectrum)",
                         "beta-lactam (plasmid AmpC)", "beta-lactam (carbapenemase)"}}
    cand = st[(st.feature_type == "ACQUIRED_GENE") & st.pcr_detectable
              & (st.n_isolates_with_feature >= 20)
              & st.apply(lambda r: r.antibiotic_class in on[r.antibiotic], axis=1)]
    rec = set(zip(w.antibiotic, w.gene_target))
    for _, r in cand.iterrows():
        isrec = (r.antibiotic, r.feature) in rec
        ax.scatter(100 * r.prevalence, r.ppv_R_given_feature, s=15 + 250 * r.sensitivity_feature_in_R,
                   color=DRUG_COL[r.antibiotic], alpha=0.85 if isrec else 0.25,
                   edgecolor="k" if isrec else "none", lw=0.7, zorder=3 if isrec else 2)
    ws = w.sort_values("prevalence").reset_index(drop=True)
    dirs = [(-7, 7), (5, 7), (5, -10), (-9, -10)]
    key = []
    for k, r in ws.iterrows():
        dx, dy = dirs[k % 4]
        ax.annotate(str(k + 1), (100 * r.prevalence, r.ppv_R_given_feature), xytext=(dx, dy),
                    textcoords="offset points", fontsize=5.5, fontweight="bold", ha="center",
                    va="center", arrowprops=dict(arrowstyle="-", lw=0.4, color="0.3"))
        key.append(f"{k + 1:>2}  {r.gene_target} ({ABBR[r.antibiotic]})")
    ax.text(1.02, 1.0, "Recommended\n" + "\n".join(key), transform=ax.transAxes, fontsize=5.2,
            va="top", ha="left", family="monospace")
    ax.set_xscale("log")
    ax.set_xlabel("Prevalence in drug cohort (%, log)")
    ax.set_ylabel("PPV: P(resistant | gene present)")
    ax.set_ylim(0, 1.06)
    ax.set_title("PCR-amenable acquired-gene targets", loc="left")
    hd = [Line2D([], [], marker="o", color=DRUG_COL[d], ls="", ms=4, label=ABBR[d]) for d in DRUGS]
    hd += [Line2D([], [], marker="o", mfc="none", mec="k", ls="", ms=4, label="recommended")]
    hd += [Line2D([], [], marker="o", color="0.5", ls="", ms=np.sqrt(15 + 250 * s) / 1.6,
                  label=f"{int(100 * s)}% of R carry") for s in (0.1, 0.5)]
    ax.legend(handles=hd, fontsize=5.5, loc="lower left", ncol=2)
    ax.set_ylim(0.15, 1.08)
    panel(ax, "B", x=-0.2)
    save(fig, "fig6_discordance_and_wetlab_targets")


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
    return 0


if __name__ == "__main__":
    sys.exit(main())
