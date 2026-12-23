"""Session 6: exact SHAP, cross-split stability, discordance audit, wet-lab PCR targets.

For every drug the explained model is the best *gradient-boosted* tree on tier2 under
SNP-cluster CV (XGBoost for all five drugs; see results/shap/shap_models_used.csv), so
shap.TreeExplainer gives exact Shapley values.  Where that model was not the drug's
overall top tree model it is refit from the hyperparameters Session 4 selected for that
exact fold, which is deterministic and reproduces the Session 4 fit.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "6")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import shap  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config/config.yaml").read_text())
STATE = json.loads((ROOT / "PROJECT_STATE.json").read_text())
SEED, NJ = CFG["random_seed"], CFG["n_jobs"]
FEAT = ROOT / "data/processed/features"
TABLES = ROOT / "results/tables"
SHAPD = ROOT / "results/shap"
WET = ROOT / "results/wetlab"
MODELS = ROOT / "models"
DRUGS = STATE["selected_drugs"]
TIER = "tier2_acquired_plus_point"
GBM = ["xgboost", "lightgbm"]
SAMPLE_CAP = 3000
TOP_K = 15
RANK_K = 30

# Which antibiotic_class values in the feature catalog are on-target for each drug.
ON_CLASS = {
    "ciprofloxacin": {"quinolone", "aminoglycoside+quinolone"},
    "ceftriaxone": {"beta-lactam (ESBL/broad-spectrum)", "beta-lactam (plasmid AmpC)",
                    "beta-lactam (carbapenemase)", "beta-lactam"},
    "gentamicin": {"aminoglycoside", "aminoglycoside+quinolone"},
    "trimethoprim-sulfamethoxazole": {"trimethoprim", "sulfonamide"},
    "ampicillin": {"beta-lactam", "beta-lactam (ESBL/broad-spectrum)",
                   "beta-lactam (plasmid AmpC)", "beta-lactam (carbapenemase)"},
}
NONSPECIFIC = {"efflux/porin (multidrug)", "efflux/biocide", "summary", "other"}

# Known-determinant patterns, identical to the Session 4 rule baseline.
SHV_ESBL = r"^blaSHV-(?:2|2A|5|7|12|18|30|31|38|45|105|129|134)$"
CARBA = r"^bla(?:NDM|KPC|VIM|IMP|OXA-48|OXA-181|OXA-232|OXA-244)"
KNOWN = {
    "ciprofloxacin": [r"^(?:gyrA|gyrB|parC|parE)_", r"^qnr", r"^aac\(6'\)-Ib-cr", r"^qepA", r"^oqx[AB]"],
    "ceftriaxone": [r"^blaCTX-M", r"^blaCMY", SHV_ESBL, r"^blaDHA", CARBA, r"^ampC_[A-Z]-\d+[A-Z]"],
    "gentamicin": [r"^aac\(3\)", r"^ant\(2''\)", r"^armA", r"^rmt", r"^npmA"],
    "ampicillin": [r"^blaTEM", r"^blaOXA", r"^blaSHV", r"^blaCTX-M", r"^blaCMY", r"^blaDHA",
                   CARBA, r"^ampC_[A-Z]-\d+[A-Z]"],
    "trimethoprim-sulfamethoxazole": [r"^dfr[AB]", r"^sul[123]"],
}
ASIA = "Asia & Middle East"
LMIC_REGIONS = {"Asia & Middle East", "Africa", "Latin America & Caribbean"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------
def load_drug(drug: str):
    spl = pd.read_parquet(ROOT / "data/splits" / f"{drug}_splits.parquet")
    x = sp.load_npz(FEAT / f"{drug}__{TIER}.npz").tocsr()
    cols = np.array(json.loads((FEAT / f"{drug}__{TIER}.columns.json").read_text()))
    return spl, x, cols


def folds_of(spl: pd.DataFrame, split: str):
    if split == "B_snp_cluster_cv":
        for k in sorted(spl.split_B_fold.unique()):
            yield int(k), np.where(spl.split_B_fold != k)[0], np.where(spl.split_B_fold == k)[0]
    else:
        yield 0, np.where(spl.split_D_set == "train")[0], np.where(spl.split_D_set == "test")[0]


def pick_gbm(drug: str, preds: pd.DataFrame) -> str:
    from sklearn.metrics import average_precision_score
    sub = preds[(preds.antibiotic == drug) & (preds.feature_tier == "tier2")
                & (preds.split_type == "B_snp_cluster_cv") & preds.model_name.isin(GBM)]
    sc = {m: average_precision_score(g.y_true, g.y_prob) for m, g in sub.groupby("model_name")}
    return max(sc, key=sc.get), sc


def fit_model(name, drug, split, fold, x_tr, y_tr, hyper):
    """Load the Session 4 fit when it was saved, else refit from its recorded params."""
    tag = f"{drug}__{name}__tier2__{split}__fold{fold}.joblib"
    p = MODELS / tag
    if p.is_file():
        o = joblib.load(p)
        return o["model"], np.asarray(o["columns"]), "loaded"
    row = hyper[(hyper.antibiotic == drug) & (hyper.model_name == name)
                & (hyper.feature_tier == "tier2") & (hyper.split_type == split)
                & (hyper.fold == fold)]
    params = json.loads(row.best_params.iloc[0])
    keep = np.asarray((x_tr != 0).sum(axis=0)).ravel() >= 5
    if name == "xgboost":
        import xgboost as xgb
        pos = max(1, int(y_tr.sum()))
        est = xgb.XGBClassifier(tree_method="hist", n_estimators=300, subsample=0.8,
                                colsample_bytree=0.8, scale_pos_weight=(len(y_tr) - pos) / pos,
                                eval_metric="logloss", random_state=SEED, n_jobs=NJ, **params)
    else:
        import lightgbm as lgb
        est = lgb.LGBMClassifier(n_estimators=300, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, class_weight="balanced", verbose=-1,
                                 random_state=SEED, n_jobs=NJ, deterministic=True,
                                 force_row_wise=True, **params)
    est.fit(x_tr[:, keep].toarray(), y_tr)
    return est, keep, "refit"


def fit_logreg(drug, split, fold, x_tr, y_tr, hyper):
    row = hyper[(hyper.antibiotic == drug) & (hyper.model_name == "logreg")
                & (hyper.feature_tier == "tier2") & (hyper.split_type == split)
                & (hyper.fold == fold)]
    c = json.loads(row.best_params.iloc[0])["logisticregression__C"]
    keep = np.asarray((x_tr != 0).sum(axis=0)).ravel() >= 5
    pipe = make_pipeline(StandardScaler(), LogisticRegression(
        solver="liblinear", class_weight="balanced", max_iter=5000, C=c, random_state=SEED))
    pipe.fit(x_tr[:, keep].toarray(), y_tr)
    return pipe, keep


def subsample(y_te: np.ndarray, rng) -> np.ndarray:
    """Class-stratified sample of at most SAMPLE_CAP test rows."""
    if len(y_te) <= SAMPLE_CAP:
        return np.arange(len(y_te))
    take = []
    for cls in (0, 1):
        idx = np.where(y_te == cls)[0]
        n = int(round(SAMPLE_CAP * len(idx) / len(y_te)))
        take.append(rng.choice(idx, size=min(n, len(idx)), replace=False))
    return np.sort(np.concatenate(take))


# ---------------------------------------------------------------------------
# 1. SHAP
# ---------------------------------------------------------------------------
def shap_for_drug(drug, model_name, spl, x, cols, hyper):
    """Return per-(explainer, split, fold) mean |SHAP| series + a log of what was computed."""
    rng = np.random.default_rng(SEED)
    y = spl.y.to_numpy()
    out, runs, arrays = [], [], {}
    for split in ("B_snp_cluster_cv", "D_geographic"):
        for fold, tr, te in folds_of(spl, split):
            mdl, keep, how = fit_model(model_name, drug, split, fold, x[tr], y[tr], hyper)
            kcols = cols[keep] if keep.dtype == bool else np.asarray(keep)
            sel = subsample(y[te], rng)
            rows = te[sel]
            xs = x[rows][:, keep].toarray() if keep.dtype == bool else None
            if xs is None:  # loaded model: columns stored by name
                cidx = {c: i for i, c in enumerate(cols)}
                xs = x[rows][:, [cidx[c] for c in kcols]].toarray()
            t0 = time.time()
            expl = shap.TreeExplainer(mdl)
            sv = expl.shap_values(xs, check_additivity=False)
            sv = np.asarray(sv)
            if sv.ndim == 3:  # (n, f, classes) -> positive class
                sv = sv[:, :, 1] if sv.shape[2] == 2 else sv[:, :, 0]
            m = np.abs(sv).mean(axis=0)
            out.append(pd.DataFrame({"explainer": "tree", "split": split, "fold": fold,
                                     "feature": kcols, "mean_abs_shap": m,
                                     "mean_signed_shap": sv.mean(axis=0)}))
            arrays[f"tree__{split}__fold{fold}"] = (sv.astype(np.float32), kcols, rows)
            runs.append({"antibiotic": drug, "explainer": "tree", "model": model_name,
                         "fit": how, "split": split, "fold": fold, "n_test": len(te),
                         "n_explained": len(rows), "n_features": len(kcols),
                         "seconds": round(time.time() - t0, 1)})
            log(f"    {drug[:14]:<14} tree {split[0]} f{fold} n={len(rows)} "
                f"({len(te)} test) {runs[-1]['seconds']}s [{how}]")

            # linear comparator on the same rows
            t0 = time.time()
            pipe, lkeep = fit_logreg(drug, split, fold, x[tr], y[tr], hyper)
            lcols = cols[lkeep]
            xl = x[rows][:, lkeep].toarray()
            sc = pipe.named_steps["standardscaler"]
            lr = pipe.named_steps["logisticregression"]
            bg = sc.transform(x[tr][:, lkeep].toarray())
            lex = shap.LinearExplainer((lr.coef_.ravel(), float(lr.intercept_[0])), bg)
            lsv = np.asarray(lex.shap_values(sc.transform(xl)))
            out.append(pd.DataFrame({"explainer": "linear", "split": split, "fold": fold,
                                     "feature": lcols, "mean_abs_shap": np.abs(lsv).mean(axis=0),
                                     "mean_signed_shap": lsv.mean(axis=0)}))
            runs.append({"antibiotic": drug, "explainer": "linear", "model": "logreg",
                         "fit": "refit", "split": split, "fold": fold, "n_test": len(te),
                         "n_explained": len(rows), "n_features": len(lcols),
                         "seconds": round(time.time() - t0, 1)})
    df = pd.concat(out, ignore_index=True)
    df.insert(0, "antibiotic", drug)
    return df, pd.DataFrame(runs), arrays


# ---------------------------------------------------------------------------
# 2. stability
# ---------------------------------------------------------------------------
def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a | b) else np.nan


def stability(drug, sh, cat, spl, x, cols):
    tree = sh[sh.explainer == "tree"]
    b = tree[tree.split == "B_snp_cluster_cv"]
    d = tree[tree.split == "D_geographic"]
    wide = b.pivot_table(index="feature", columns="fold", values="mean_abs_shap").fillna(0.0)
    folds = list(wide.columns)
    topsets = {f: set(wide[f].nlargest(TOP_K).index) for f in folds}
    ext_top = set(d.set_index("feature").mean_abs_shap.nlargest(TOP_K).index) if len(d) else set()

    # pairwise agreement across folds
    rho, jac = [], []
    for i, fi in enumerate(folds):
        for fj in folds[i + 1:]:
            union = list(set(wide[fi].nlargest(RANK_K).index) | set(wide[fj].nlargest(RANK_K).index))
            r = spearmanr(wide.loc[union, fi], wide.loc[union, fj]).statistic
            rho.append({"antibiotic": drug, "fold_i": fi, "fold_j": fj,
                        "spearman_top30_union": r, "jaccard_top15": jaccard(topsets[fi], topsets[fj])})
            jac.append(jaccard(topsets[fi], topsets[fj]))
    pair = pd.DataFrame(rho)
    jac_bd = np.mean([jaccard(topsets[f], ext_top) for f in folds]) if ext_top else np.nan

    # linear-vs-tree rank agreement (fold-mean)
    lin = sh[(sh.explainer == "linear") & (sh.split == "B_snp_cluster_cv")] \
        .groupby("feature").mean_abs_shap.mean()
    tm = wide.mean(axis=1)
    union = list(set(tm.nlargest(RANK_K).index) | set(lin.nlargest(RANK_K).index))
    rho_lin = spearmanr(tm.reindex(union).fillna(0), lin.reindex(union).fillna(0)).statistic

    # prevalence / PPV per feature, on this drug's cohort
    y = spl.y.to_numpy()
    cidx = {c: i for i, c in enumerate(cols)}
    rec = []
    keep_feats = set(tm.nlargest(RANK_K).index) | ext_top | set().union(*topsets.values())
    dmean = d.set_index("feature").mean_abs_shap if len(d) else pd.Series(dtype=float)
    asia = spl.region.isin(LMIC_REGIONS).to_numpy()
    for f in sorted(keep_feats):
        col = np.asarray(x[:, cidx[f]].todense()).ravel() > 0
        n_pos = int(col.sum())
        rec.append({
            "antibiotic": drug, "feature": f,
            "feature_type": cat.get(f, {}).get("feature_type", "?"),
            "antibiotic_class": cat.get(f, {}).get("antibiotic_class", "?"),
            "pcr_detectable": bool(cat.get(f, {}).get("pcr_detectable_presence_absence", False)),
            "mean_abs_shap_B": float(tm.get(f, 0.0)),
            "sd_abs_shap_B": float(wide.loc[f].std(ddof=1)) if f in wide.index else np.nan,
            "cv_abs_shap_B": float(wide.loc[f].std(ddof=1) / tm[f]) if f in wide.index and tm[f] > 0 else np.nan,
            "mean_signed_shap_B": float(b[b.feature == f].mean_signed_shap.mean()),
            "rank_B": int(tm.rank(ascending=False).get(f, 9999)),
            "n_folds_in_top15": int(sum(f in topsets[k] for k in folds)),
            "mean_abs_shap_D": float(dmean.get(f, 0.0)),
            "in_top15_external_D": bool(f in ext_top),
            "prevalence": n_pos / len(y),
            "prevalence_lmic": float(col[asia].mean()) if asia.sum() else np.nan,
            "ppv_R_given_feature": float(y[col].mean()) if n_pos else np.nan,
            "sensitivity_feature_in_R": float(col[y == 1].mean()),
            "n_isolates_with_feature": n_pos,
        })
    s = pd.DataFrame(rec)
    on = ON_CLASS[drug]

    def classify(r):
        cls = r.antibiotic_class
        stable = r.n_folds_in_top15 >= 4
        if cls in on:
            if stable and r.in_top15_external_D:
                return "Universal Causal Candidate"
            if stable:
                return "On-class, internally stable, not external top-15"
            return "On-class, unstable"
        if cls in NONSPECIFIC or cls == "?":
            return "Non-specific efflux/porin or unclassified"
        return "Cross-Class / Co-Resistance Hitchhiker"

    s["feature_role"] = s.apply(classify, axis=1)
    s["top15_jaccard_mean_within_B"] = np.mean(jac) if jac else np.nan
    s["top15_jaccard_B_vs_D"] = jac_bd
    s["spearman_top30_mean_within_B"] = pair.spearman_top30_union.mean() if len(pair) else np.nan
    s["spearman_tree_vs_linear_B"] = rho_lin
    return s.sort_values("mean_abs_shap_B", ascending=False), pair


# ---------------------------------------------------------------------------
# 3. discordance
# ---------------------------------------------------------------------------
def discordance(drug, model_name, preds, geno):
    pats = KNOWN[drug]
    has_known = geno[geno.feature.str.contains("|".join(pats), regex=True)] \
        .groupby("biosample_acc").feature.apply(lambda s: sorted(set(s)))
    acq = geno[(geno.feature_type == "ACQUIRED_GENE")
               & geno.feature.str.contains("|".join(pats), regex=True)] \
        .groupby("biosample_acc").feature.apply(lambda s: sorted(set(s)))
    rows, summ = [], []
    for split in ("B_snp_cluster_cv", "D_geographic"):
        for mname in (model_name, "rule_based"):
            p = preds[(preds.antibiotic == drug) & (preds.feature_tier == "tier2")
                      & (preds.split_type == split) & (preds.model_name == mname)]
            if not len(p):
                continue
            det = p.assign(
                determinants=p.biosample_acc.map(has_known).apply(lambda v: v if isinstance(v, list) else []),
                acquired=p.biosample_acc.map(acq).apply(lambda v: v if isinstance(v, list) else []))
            det["n_determinants"] = det.determinants.str.len()
            vme = det[(det.y_true == 1) & (det.y_pred == 0)]
            me = det[(det.y_true == 0) & (det.y_pred == 1)]
            summ.append({
                "antibiotic": drug, "split_type": split, "model_name": mname,
                "n_test": len(det), "n_R": int(det.y_true.sum()), "n_S": int((det.y_true == 0).sum()),
                "n_VME": len(vme), "VME_pct": 100 * len(vme) / max(1, int(det.y_true.sum())),
                "VME_pct_zero_known_determinants": 100 * float((vme.n_determinants == 0).mean()) if len(vme) else np.nan,
                "VME_n_zero_known_determinants": int((vme.n_determinants == 0).sum()),
                "VME_pct_carrying_determinant": 100 * float((vme.n_determinants > 0).mean()) if len(vme) else np.nan,
                "n_ME": len(me), "ME_pct": 100 * len(me) / max(1, int((det.y_true == 0).sum())),
                "ME_pct_carrying_known_gene": 100 * float((me.n_determinants > 0).mean()) if len(me) else np.nan,
                "ME_n_carrying_known_gene": int((me.n_determinants > 0).sum()),
                "ME_pct_carrying_acquired_gene": 100 * float((me.acquired.str.len() > 0).mean()) if len(me) else np.nan,
                "median_prob_VME": float(vme.y_prob.median()) if len(vme) else np.nan,
                "median_prob_ME": float(me.y_prob.median()) if len(me) else np.nan,
            })
            for kind, g in (("VME_false_negative", vme), ("ME_false_positive", me)):
                if len(g):
                    rows.append(g.assign(error_type=kind, antibiotic=drug, split_type=split,
                                         model_name=mname)[
                        ["antibiotic", "split_type", "model_name", "error_type", "biosample_acc",
                         "cluster_id", "y_true", "y_prob", "n_determinants", "determinants", "acquired"]])
    detail = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(detail):
        detail["determinants"] = detail.determinants.apply(";".join)
        detail["acquired"] = detail.acquired.apply(";".join)
    return pd.DataFrame(summ), detail


# ---------------------------------------------------------------------------
# 4. wet-lab targets
# ---------------------------------------------------------------------------
def wetlab(stab: pd.DataFrame, cohorts: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rec = []
    for drug, g in stab.groupby("antibiotic"):
        # On-class only: an off-class hitchhiker may predict well in this cohort but it is not a
        # mechanism for this drug and must not be put on a diagnostic panel.
        c = g[(g.pcr_detectable) & (g.feature_type == "ACQUIRED_GENE")
              & (g.antibiotic_class.isin(ON_CLASS[drug]))
              & (g.n_isolates_with_feature >= 20)].copy()
        if c.empty:
            continue
        # composite score: SHAP magnitude (relative), fold stability, PPV, LMIC prevalence
        c["shap_rel"] = c.mean_abs_shap_B / c.mean_abs_shap_B.max()
        c["stability_score"] = c.n_folds_in_top15 / 5.0
        c["score"] = (0.35 * c.shap_rel + 0.25 * c.stability_score
                      + 0.25 * c.ppv_R_given_feature.fillna(0)
                      + 0.15 * (c.prevalence_lmic.fillna(0) / max(1e-9, c.prevalence_lmic.max())))
        c = c.sort_values("score", ascending=False).head(3)
        c["priority"] = range(1, len(c) + 1)
        c["on_class_for_drug"] = c.antibiotic_class.isin(ON_CLASS[drug])
        rec.append(c)
    w = pd.concat(rec, ignore_index=True)
    cols = ["antibiotic", "priority", "feature", "antibiotic_class", "on_class_for_drug",
            "feature_role", "mean_abs_shap_B", "sd_abs_shap_B", "n_folds_in_top15",
            "in_top15_external_D", "ppv_R_given_feature", "sensitivity_feature_in_R",
            "prevalence", "prevalence_lmic", "n_isolates_with_feature", "score"]
    w = w[cols].rename(columns={"feature": "gene_target"})
    w["pcr_detectable"] = True
    w["assay_format"] = "conventional PCR, presence/absence (gel)"

    # What fraction of resistant isolates the whole panel would catch.
    prec = []
    for drug, g in w.groupby("antibiotic"):
        spl, x, cols_ = cohorts[drug]
        cidx = {c: i for i, c in enumerate(cols_)}
        y = spl.y.to_numpy()
        hit = np.zeros(len(y), dtype=bool)
        for gene in g.gene_target:
            hit |= np.asarray(x[:, cidx[gene]].todense()).ravel() > 0
        prec.append({"antibiotic": drug, "n_genes_in_panel": len(g),
                     "genes": ";".join(g.gene_target),
                     "panel_sensitivity_in_R": float(hit[y == 1].mean()),
                     "panel_ppv": float(y[hit].mean()) if hit.any() else np.nan,
                     "panel_specificity_in_S": float((~hit[y == 0]).mean()),
                     "R_isolates_missed_pct": 100 * float((~hit[y == 1]).mean())})
    return w, pd.DataFrame(prec)


def expected_2x2(w: pd.DataFrame, n_isolates: int = 45) -> pd.DataFrame:
    """Expected concordance for the student's local panel, per drug and per gene."""
    rec = []
    for _, r in w.iterrows():
        ppv, sens, prev = r.ppv_R_given_feature, r.sensitivity_feature_in_R, r.prevalence
        if not np.isfinite(ppv) or not np.isfinite(sens):
            continue
        n_pcr_pos = prev * n_isolates
        tp = n_pcr_pos * ppv
        fp = n_pcr_pos - tp
        # R isolates missed by this gene
        n_R = (sens and tp / sens) if sens else np.nan
        fn = max(0.0, n_R - tp) if np.isfinite(n_R) else np.nan
        tn = n_isolates - tp - fp - (fn if np.isfinite(fn) else 0)
        rec.append({"antibiotic": r.antibiotic, "gene_target": r.gene_target,
                    "priority": r.priority, "n_isolates_assumed": n_isolates,
                    "expected_PCRpos_ASTres": round(tp, 1), "expected_PCRpos_ASTsus": round(fp, 1),
                    "expected_PCRneg_ASTres": round(fn, 1) if np.isfinite(fn) else np.nan,
                    "expected_PCRneg_ASTsus": round(tn, 1),
                    "ppv_expected": round(float(ppv), 3),
                    "sensitivity_expected": round(float(sens), 3),
                    "note": "counts scaled from the NCBI cohort; local prevalence in Pakistan is "
                            "likely higher, which raises PCR+ counts and PPV"})
    return pd.DataFrame(rec)


# ---------------------------------------------------------------------------
def main() -> int:
    for p in (SHAPD, WET, SHAPD / "arrays"):
        p.mkdir(parents=True, exist_ok=True)
    preds = pd.read_parquet(TABLES / "all_predictions.parquet")
    hyper = pd.read_csv(TABLES / "hyperparameters_selected.csv")
    geno = pd.read_parquet(FEAT / "genotype_long.parquet")
    catdf = pd.read_csv(FEAT / "feature_catalog.csv").set_index("feature")
    cat = catdf.to_dict("index")

    all_shap, all_runs, all_stab, all_pair, all_disc, all_det, used = [], [], [], [], [], [], []
    cohorts: dict = {}
    for drug in DRUGS:
        log(f"  {drug}")
        model_name, scores = pick_gbm(drug, preds)
        used.append({"antibiotic": drug, "explained_model": model_name,
                     "tier": "tier2", **{f"oof_pr_auc_{k}": round(v, 4) for k, v in scores.items()},
                     "overall_top_tree_model": STATE["top_tree_model"][drug]})
        spl, x, cols = load_drug(drug)
        cohorts[drug] = (spl, x, cols)
        sh, runs, arrays = shap_for_drug(drug, model_name, spl, x, cols, hyper)
        all_shap.append(sh)
        all_runs.append(runs)
        for k, (sv, kc, rows) in arrays.items():
            np.savez_compressed(SHAPD / "arrays" / f"{drug}__{k}.npz", shap_values=sv,
                                columns=np.asarray(kc, dtype=object),
                                biosample_acc=spl.biosample_acc.to_numpy()[rows],
                                y_true=spl.y.to_numpy()[rows])
        s, pair = stability(drug, sh, cat, spl, x, cols)
        all_stab.append(s)
        all_pair.append(pair)
        d_summ, d_det = discordance(drug, model_name, preds, geno)
        all_disc.append(d_summ)
        if len(d_det):
            all_det.append(d_det)

    shap_long = pd.concat(all_shap, ignore_index=True)
    shap_long.to_parquet(SHAPD / "shap_feature_importance_long.parquet", index=False)
    pd.concat(all_runs, ignore_index=True).to_csv(SHAPD / "shap_computation_log.csv", index=False)
    pd.DataFrame(used).to_csv(SHAPD / "shap_models_used.csv", index=False)
    stab = pd.concat(all_stab, ignore_index=True)
    stab.to_csv(SHAPD / "shap_stability_summary.csv", index=False)
    pd.concat(all_pair, ignore_index=True).to_csv(SHAPD / "shap_fold_agreement_pairs.csv", index=False)
    disc = pd.concat(all_disc, ignore_index=True)
    disc.to_csv(SHAPD / "discordant_error_analysis.csv", index=False)
    pd.concat(all_det, ignore_index=True).to_csv(SHAPD / "discordant_isolates.csv", index=False)
    w, panel = wetlab(stab, cohorts)
    w.to_csv(WET / "wetlab_pcr_target_recommendations.csv", index=False)
    panel.to_csv(WET / "wetlab_panel_coverage.csv", index=False)
    twobytwo = expected_2x2(w)
    twobytwo.to_csv(WET / "wetlab_expected_concordance_2x2.csv", index=False)
    write_guide(w, twobytwo, stab, disc, panel)

    log(f"stability rows={len(stab)}  discordance rows={len(disc)}  wetlab targets={len(w)}")
    return 0


def write_guide(w, twobytwo, stab, disc, panel) -> None:
    L = ["# Wet-lab PCR target guide (Session 6)", "",
         "Derived from exact TreeExplainer SHAP values on the tier-2 (acquired genes + point",
         "mutations) XGBoost models, pooled over the five SNP-cluster folds and checked against",
         "the geographic holdout. Targets are restricted to acquired genes that conventional",
         "presence/absence PCR can detect; chromosomal point mutations (gyrA/parC, ampC promoter)",
         "are excluded because gel PCR cannot resolve a single base change — they need sequencing",
         "or allele-specific/ARMS PCR, which is outside the PKR 75,000 budget.", "",
         "## Prioritised targets", ""]
    L += ["| Drug | Priority | Gene | Class | Role | mean abs SHAP | top-15 folds | external top-15 | PPV | sens. in R | prevalence | prevalence LMIC |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in w.iterrows():
        L.append(f"| {r.antibiotic} | {r.priority} | `{r.gene_target}` | {r.antibiotic_class} | "
                 f"{r.feature_role} | {r.mean_abs_shap_B:.4f} | {r.n_folds_in_top15}/5 | "
                 f"{'yes' if r.in_top15_external_D else 'no'} | {r.ppv_R_given_feature:.2f} | "
                 f"{r.sensitivity_feature_in_R:.2f} | {r.prevalence:.2f} | "
                 f"{0 if not np.isfinite(r.prevalence_lmic) else r.prevalence_lmic:.2f} |")
    L += ["", "PPV = P(isolate is resistant | gene detected) in the NCBI cohort.",
          "sens. in R = fraction of resistant isolates carrying the gene; this is the ceiling on",
          "what a single-gene PCR can detect.", "",
          "Only genes that are a mechanism **for that drug** are listed. Several off-class genes",
          "score higher in SHAP terms (floR for ciprofloxacin, sul1 for gentamicin) but they are",
          "co-carriage markers, not mechanisms, and they are kept off the panel on purpose.",
          "Conversely, a target whose Role column is not 'Universal Causal Candidate' earned its",
          "place on mechanism and PPV rather than on SHAP rank — `aac(6')-Ib-cr5` for ciprofloxacin",
          "is the clear case: the model leans on it rarely, because gyrA/parC already explain those",
          "isolates, but when it is present the isolate is almost always resistant.", "",
          "## What the whole panel would catch", "",
          "| Drug | Genes | Panel sensitivity in R | Panel PPV | Specificity in S | R isolates missed |",
          "|---|---|---|---|---|---|"]
    for _, r in panel.iterrows():
        L.append(f"| {r.antibiotic} | `{r.genes}` | {r.panel_sensitivity_in_R:.2f} | "
                 f"{r.panel_ppv:.2f} | {r.panel_specificity_in_S:.2f} | {r.R_isolates_missed_pct:.0f}% |")
    cip = panel[panel.antibiotic == "ciprofloxacin"]
    L += ["",
          "**Read the ciprofloxacin row before planning the lab phase.** Fluoroquinolone resistance",
          "in E. coli is overwhelmingly chromosomal (gyrA S83L, D87N, parC S80I), and those are the",
          "top three SHAP features by a wide margin. The plasmid-borne genes that gel PCR *can* see"]
    if len(cip):
        L.append(f"  (qnr, aac(6')-Ib-cr) cover only {100 * float(cip.panel_sensitivity_in_R.iloc[0]):.0f}% "
                 "of resistant isolates, so a conventional-PCR panel will miss most ciprofloxacin")
        L.append("  resistance. Either budget for Sanger sequencing of the gyrA/parC QRDR (~2 amplicons")
        L.append("  per isolate), or treat ciprofloxacin as a phenotype-only drug in the local study and")
        L.append("  put the PCR budget on the beta-lactam and trimethoprim/sulfonamide targets, where")
        L.append("  acquired genes carry the signal.")
    L += ["",
          "## Expected 2x2 concordance for 45 local isolates", "",
          "| Drug | Gene | PCR+/AST-R | PCR+/AST-S | PCR-/AST-R | PCR-/AST-S |", "|---|---|---|---|---|---|"]
    for _, r in twobytwo.iterrows():
        L.append(f"| {r.antibiotic} | `{r.gene_target}` | {r.expected_PCRpos_ASTres} | "
                 f"{r.expected_PCRpos_ASTsus} | {r.expected_PCRneg_ASTres} | {r.expected_PCRneg_ASTsus} |")
    L += ["", "Counts are expectations under the NCBI cohort's prevalence and are indicative only;",
          "resistance prevalence in clinical E. coli from Pakistan is substantially higher, which",
          "shifts mass into the PCR+ row and raises PPV. Treat the table as the shape of the",
          "expected result, not as a power calculation.", "",
          "## Interpreting each cell", "",
          "- **PCR+/AST-R** — concordant; the gene explains the phenotype.",
          "- **PCR+/AST-S** — gene present but isolate susceptible: silent or poorly expressed gene,",
          "  a truncated/partial contig, or an MIC just below the breakpoint. Worth re-testing MIC.",
          "- **PCR-/AST-R** — resistance by a mechanism the panel does not cover: point mutations",
          "  (the dominant route for ciprofloxacin), porin loss, efflux over-expression, or a gene",
          "  variant the primers miss. This is the cell that limits a genotype-only panel.",
          "- **PCR-/AST-S** — concordant negative.", "",
          "## Budget and format", "",
          "All listed targets are presence/absence calls, so they run as conventional end-point PCR",
          "with agarose detection. Group by amplicon size into at most two multiplex reactions per",
          "drug class; include a 16S or uidA internal control, one known-positive and one no-template",
          "control per run. For ~45 isolates this is roughly 2-3 multiplex reactions per isolate plus",
          "controls, which fits a PKR 75,000 consumables budget (Taq mastermix, primers, ladder,",
          "agarose, gloves/tips); Sanger confirmation of a handful of representative amplicons is the",
          "first thing to cut if costs run over.", "",
          "## Caveats to carry into the Discussion", ""]
    hitch = stab[stab.feature_role == "Cross-Class / Co-Resistance Hitchhiker"] \
        .sort_values("mean_abs_shap_B", ascending=False).head(12)
    L.append("Cross-class hitchhikers — high SHAP but from an unrelated drug class, i.e. plasmid")
    L.append("co-carriage or lineage structure rather than a causal mechanism:")
    L.append("")
    for _, r in hitch.iterrows():
        L.append(f"- `{r.feature}` ({r.antibiotic_class}) ranks #{r.rank_B} for {r.antibiotic} "
                 f"(mean |SHAP| {r.mean_abs_shap_B:.4f}, top-15 in {r.n_folds_in_top15}/5 folds)")
    L += ["", "A hitchhiker can still be a useful *marker* locally, but it must not be reported as a",
          "resistance mechanism, and it is the first thing to break when the panel moves to a",
          "different plasmid background.", ""]
    L.append("Discordance rates behind the 2x2 expectations are in "
             "`results/shap/discordant_error_analysis.csv`; per-isolate detail is in "
             "`results/shap/discordant_isolates.csv`.")
    (WET / "wetlab_protocol_guide.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())
