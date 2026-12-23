"""Session 5: metrics, clinical error rates, leakage inflation, calibration and tests.

Inputs : results/tables/all_predictions.parquet, calibrated_predictions.parquet,
         models/*.joblib (for the intermediate I->R sensitivity analysis)
Outputs (results/tables/):
  master_performance_table.csv     every (drug, split, tier, model, calibration)
  leakage_inflation_table.csv      Split A minus B/C/D (pooled and matched)
  feature_ablation_table.csv       tier2 vs tier1 (and tier3 vs tier2) on Split B
  calibration_table.csv            Brier / ECE: none vs isotonic vs sigmoid
  statistical_tests.csv            DeLong + McNemar, BH-FDR adjusted
  intermediate_sensitivity.csv     CA / VME / ME with I excluded vs I -> R
  headline_numbers.json

Conventions
  * CV splits (A, B): metrics on pooled out-of-fold predictions.
  * Threshold 0.5 for ML models (pre-specified; no test-set threshold tuning).
  * Bootstrap: 1,000 resamples stratified by class, seed 42. Paired comparisons
    reuse identical resample indices on the same isolates.
  * "Best ML model" per drug = top tree model chosen in Session 4 on Split-B
    tier-2 out-of-fold PR-AUC (pre-specified before any external evaluation).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import json  # noqa: E402
import sys  # noqa: E402
import zlib  # noqa: E402
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config/config.yaml").read_text())
STATE = json.loads((ROOT / "PROJECT_STATE.json").read_text())
T = ROOT / "results/tables"
SEED, B, NJ = CFG["random_seed"], CFG["bootstrap_iterations"], CFG["n_jobs"]
KEYS = ["antibiotic", "split_type", "feature_tier", "model_name", "calibration"]
ML = ["logreg", "random_forest", "xgboost", "lightgbm"]
RULES = ["rule_based", "rule_based_sxt_or"]
FDA = {"CA": 90.0, "VME": 1.5, "ME": 3.0}


# ---------------------------------------------------------------------------
# Metric primitives
# ---------------------------------------------------------------------------
def auc_fast(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ap_fast(y: np.ndarray, p: np.ndarray) -> float:
    """Average precision identical to sklearn.metrics.average_precision_score."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    n1 = y.sum()
    if n1 == 0 or n1 == len(y):
        return np.nan
    o = np.argsort(-p, kind="mergesort")
    ys, ps = y[o], p[o]
    last = np.r_[np.where(np.diff(ps))[0], len(ps) - 1]  # last index of each distinct score
    tp = np.cumsum(ys)[last]; fp = (last + 1) - tp
    prec, rec = tp / (tp + fp), tp / n1
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def confusion(y, yhat):
    tp = int(((y == 1) & (yhat == 1)).sum()); tn = int(((y == 0) & (yhat == 0)).sum())
    fp = int(((y == 0) & (yhat == 1)).sum()); fn = int(((y == 1) & (yhat == 0)).sum())
    return tp, tn, fp, fn


def ece(y, p, bins=10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def point_metrics(y, p, yhat, probabilistic=True) -> dict:
    tp, tn, fp, fn = confusion(y, yhat)
    div = lambda a, b: a / b if b else np.nan  # noqa: E731
    sens, spec = div(tp, tp + fn), div(tn, tn + fp)
    prec, npv = div(tp, tp + fp), div(tn, tn + fn)
    mcc_den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    out = {
        "n": len(y), "n_R": int(y.sum()), "n_S": int((1 - y).sum()),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "roc_auc": auc_fast(y, p),
        "pr_auc": ap_fast(y, p) if 0 < y.sum() < len(y) else np.nan,
        "f1": div(2 * tp, 2 * tp + fp + fn), "mcc": div(tp * tn - fp * fn, mcc_den),
        "sensitivity": sens, "specificity": spec, "ppv": prec, "npv": npv,
        "balanced_accuracy": np.nanmean([sens, spec]),
        "CA_pct": 100 * (tp + tn) / len(y),
        "VME_pct": 100 * div(fn, tp + fn), "ME_pct": 100 * div(fp, tn + fp),
        "brier": float(np.mean((p - y) ** 2)) if probabilistic else np.nan,
        "ece_10bin": ece(y, p) if probabilistic else np.nan,
    }
    out["meets_FDA_CA"] = out["CA_pct"] >= FDA["CA"]
    out["meets_FDA_VME"] = out["VME_pct"] < FDA["VME"]
    out["meets_FDA_ME"] = out["ME_pct"] < FDA["ME"]
    return out


def boot_indices(y: np.ndarray, key: str) -> np.ndarray:
    """B x n stratified resample indices; deterministic per evaluation population."""
    rng = np.random.default_rng([SEED, zlib.crc32(key.encode())])
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return np.hstack([rng.choice(pos, (B, len(pos))), rng.choice(neg, (B, len(neg)))])


def boot_metrics(y, p, yhat, idx) -> dict:
    a, pr, v, m = (np.empty(B) for _ in range(4))
    for b in range(B):
        i = idx[b]; yy, pp, hh = y[i], p[i], yhat[i]
        a[b] = auc_fast(yy, pp)
        pr[b] = ap_fast(yy, pp)
        tp, tn, fp, fn = confusion(yy, hh)
        v[b] = 100 * fn / (tp + fn) if tp + fn else np.nan
        m[b] = 100 * fp / (tn + fp) if tn + fp else np.nan
    q = lambda x: np.nanpercentile(x, [2.5, 97.5])  # noqa: E731
    out = {}
    for name, x in (("roc_auc", a), ("pr_auc", pr), ("VME_pct", v), ("ME_pct", m)):
        lo, hi = q(x)
        out[f"{name}_ci_lo"], out[f"{name}_ci_hi"] = lo, hi
    return out


# ---------------------------------------------------------------------------
# DeLong (fast, Sun & Xu 2014) for paired ROC-AUCs
# ---------------------------------------------------------------------------
def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x)
    t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n); out[j] = t
    return out


def delong(y, p1, p2) -> tuple[float, float, float]:
    """Return (auc1 - auc2, z, two-sided p)."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v01, v10 = [], [], []
    for p in (p1, p2):
        x, yv = p[pos], p[neg]
        tx, ty, tz = _midrank(x), _midrank(yv), _midrank(np.concatenate([x, yv]))
        aucs.append((tz[:m].sum() - m * (m + 1) / 2) / (m * n))
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    s01, s10 = np.cov(np.vstack(v01)), np.cov(np.vstack(v10))
    var = (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / m + (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / n
    d = aucs[0] - aucs[1]
    if var <= 0:
        return d, 0.0, 1.0
    z = d / np.sqrt(var)
    return d, z, 2 * stats.norm.sf(abs(z))


def mcnemar_exact(c1: np.ndarray, c2: np.ndarray) -> tuple[int, int, float]:
    """c1/c2 = boolean 'correct' vectors. Returns (b, c, p) where b = 1 right & 2 wrong."""
    b = int((c1 & ~c2).sum()); c = int((~c1 & c2).sum())
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


# ---------------------------------------------------------------------------
def evaluate_group(key: tuple, d: pd.DataFrame) -> dict:
    y, p, h = d.y_true.to_numpy(), d.y_prob.to_numpy(), d.y_pred.to_numpy()
    probabilistic = key[3] not in RULES
    row = dict(zip(KEYS, key))
    row.update(point_metrics(y, p, h, probabilistic))
    row.update(boot_metrics(y, p, h, boot_indices(y, "|".join(key[:3]))))
    return row


def paired_delta(y, p1, h1, p2, h2, key) -> dict:
    """Paired bootstrap CI for metric(1) - metric(2) on the same isolates."""
    idx = boot_indices(y, key)
    da, dp, dv = (np.empty(B) for _ in range(3))
    for b in range(B):
        i = idx[b]
        da[b] = auc_fast(y[i], p1[i]) - auc_fast(y[i], p2[i])
        dp[b] = ap_fast(y[i], p1[i]) - ap_fast(y[i], p2[i])
        r = y[i] == 1
        dv[b] = 100 * ((h1[i][r] == 0).mean() - (h2[i][r] == 0).mean())
    ci = lambda x: np.nanpercentile(x, [2.5, 97.5])  # noqa: E731
    pt = {"d_auc": auc_fast(y, p1) - auc_fast(y, p2),
          "d_prauc": ap_fast(y, p1) - ap_fast(y, p2),
          "d_vme": 100 * ((h1[y == 1] == 0).mean() - (h2[y == 1] == 0).mean())}
    out = {}
    for k, x in (("d_auc", da), ("d_prauc", dp), ("d_vme", dv)):
        lo, hi = ci(x)
        out[k], out[k + "_ci_lo"], out[k + "_ci_hi"] = pt[k], lo, hi
        out[k + "_boot_p"] = min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean()))
    return out


def pair(pr, a: dict, b: dict) -> pd.DataFrame:
    """Merge two prediction sets on biosample_acc (inner join)."""
    sel = lambda q: pr.loc[np.logical_and.reduce([pr[k] == v for k, v in q.items()]),  # noqa: E731
                           ["biosample_acc", "y_true", "y_prob", "y_pred"]]
    return sel(a).merge(sel(b), on=["biosample_acc", "y_true"], suffixes=("_1", "_2"))


# ---------------------------------------------------------------------------
def leakage_table(pr, best) -> pd.DataFrame:
    rows = []
    for d in STATE["selected_drugs"]:
        for t in ("tier2", "tier3"):
            for m in ML + ["rule_based"]:
                base = dict(antibiotic=d, feature_tier=t, model_name=m, calibration="none")
                for comp, s2 in (("Cluster", "B_snp_cluster_cv"), ("Temporal", "C_temporal"),
                                 ("Geo", "D_geographic")):
                    a = pr[(pr.antibiotic == d) & (pr.feature_tier == t) & (pr.model_name == m)
                           & (pr.split_type == "A_random_cv")]
                    o = pr[(pr.antibiotic == d) & (pr.feature_tier == t) & (pr.model_name == m)
                           & (pr.split_type == s2)]
                    # pooled: Split A over all isolates vs split-2 over its own test set
                    pooled = {
                        "auc_A_pooled": auc_fast(a.y_true.to_numpy(), a.y_prob.to_numpy()),
                        "auc_other": auc_fast(o.y_true.to_numpy(), o.y_prob.to_numpy()),
                        "prauc_A_pooled": ap_fast(a.y_true, a.y_prob),
                        "prauc_other": ap_fast(o.y_true, o.y_prob),
                        "vme_A_pooled": 100 * ((a.y_pred == 0) & (a.y_true == 1)).sum() / a.y_true.sum(),
                        "vme_other": 100 * ((o.y_pred == 0) & (o.y_true == 1)).sum() / o.y_true.sum(),
                    }
                    mm = a.merge(o, on=["biosample_acc", "y_true"], suffixes=("_1", "_2"))
                    y = mm.y_true.to_numpy()
                    matched = paired_delta(y, mm.y_prob_1.to_numpy(), mm.y_pred_1.to_numpy(),
                                           mm.y_prob_2.to_numpy(), mm.y_pred_2.to_numpy(),
                                           f"leak|{d}|{t}|{comp}")
                    rows.append({**base, "comparison": f"A_minus_{comp}", "n_matched": len(mm),
                                 f"Delta_AUC_{comp}": pooled["auc_A_pooled"] - pooled["auc_other"],
                                 f"Delta_PRAUC_{comp}": pooled["prauc_A_pooled"] - pooled["prauc_other"],
                                 f"Delta_VME_{comp}": pooled["vme_A_pooled"] - pooled["vme_other"],
                                 **pooled,
                                 **{f"matched_{k}": v for k, v in matched.items()},
                                 "is_best_model": m == best[d]})
    df = pd.DataFrame(rows)
    # Collapse the per-comparison Delta columns into common names for convenience.
    for k in ("AUC", "PRAUC", "VME"):
        df[f"Delta_{k}_pooled"] = df[[c for c in df.columns if c.startswith(f"Delta_{k}_")
                                      and not c.endswith("pooled")]].bfill(axis=1).iloc[:, 0]
    return df


def ablation_table(pr) -> pd.DataFrame:
    rows = []
    for d in STATE["selected_drugs"]:
        for m in ML:
            for hi, lo in (("tier2", "tier1"), ("tier3", "tier2")):
                mm = pair(pr, dict(antibiotic=d, split_type="B_snp_cluster_cv", feature_tier=hi,
                                   model_name=m, calibration="none"),
                          dict(antibiotic=d, split_type="B_snp_cluster_cv", feature_tier=lo,
                               model_name=m, calibration="none"))
                y = mm.y_true.to_numpy()
                p1, p2 = mm.y_prob_1.to_numpy(), mm.y_prob_2.to_numpy()
                dz = delong(y, p1, p2)
                pdlt = paired_delta(y, p1, mm.y_pred_1.to_numpy(), p2, mm.y_pred_2.to_numpy(),
                                    f"abl|{d}|{hi}|{lo}")
                rows.append({"antibiotic": d, "model_name": m, "comparison": f"{hi}_vs_{lo}",
                             "drug_mechanism": "mutation" if d == "ciprofloxacin" else "acquired_gene",
                             "auc_high": auc_fast(y, p1), "auc_low": auc_fast(y, p2),
                             **pdlt, "delong_z": dz[1], "delong_p": dz[2]})
    return pd.DataFrame(rows)


def calibration_table(master: pd.DataFrame, best: dict) -> pd.DataFrame:
    x = master[master.split_type.isin(["B_snp_cluster_cv", "C_temporal", "D_geographic"])
               & (master.feature_tier == "tier2")]
    x = x[x.apply(lambda r: r.model_name == best[r.antibiotic], axis=1)]
    return x[["antibiotic", "split_type", "model_name", "calibration", "n", "brier", "ece_10bin",
              "roc_auc", "CA_pct", "VME_pct", "ME_pct"]].sort_values(
        ["antibiotic", "split_type", "calibration"]).reset_index(drop=True)


def tests_table(pr, best, abl) -> pd.DataFrame:
    rows = []
    for d in STATE["selected_drugs"]:
        bm = best[d]
        for s in ("A_random_cv", "B_snp_cluster_cv", "C_temporal", "D_geographic"):
            q = dict(antibiotic=d, split_type=s, feature_tier="tier2", calibration="none")
            # DeLong: best ML vs logistic regression
            mm = pair(pr, {**q, "model_name": bm}, {**q, "model_name": "logreg"})
            y = mm.y_true.to_numpy()
            dd, z, p = delong(y, mm.y_prob_1.to_numpy(), mm.y_prob_2.to_numpy())
            rows.append({"antibiotic": d, "split_type": s, "feature_tier": "tier2",
                         "test": "DeLong", "comparison": f"{bm} vs logreg", "n": len(y),
                         "effect": dd, "effect_name": "delta_auc", "statistic": z, "p_value": p})
            # McNemar: best ML vs rule-based, overall and within R (VME) / S (ME)
            mm = pair(pr, {**q, "model_name": bm}, {**q, "model_name": "rule_based"})
            y = mm.y_true.to_numpy()
            c1, c2 = mm.y_pred_1.to_numpy() == y, mm.y_pred_2.to_numpy() == y
            for sub, mask, eff in (("overall (CA)", np.ones(len(y), bool), "delta_CA_pct"),
                                   ("resistant isolates (VME)", y == 1, "delta_VME_pct"),
                                   ("susceptible isolates (ME)", y == 0, "delta_ME_pct")):
                b, c, p = mcnemar_exact(c1[mask], c2[mask])
                err1, err2 = 100 * (~c1[mask]).mean(), 100 * (~c2[mask]).mean()
                effect = (100 * (c1[mask].mean() - c2[mask].mean()) if sub.startswith("overall")
                          else err1 - err2)
                rows.append({"antibiotic": d, "split_type": s, "feature_tier": "tier2",
                             "test": "McNemar (exact)", "comparison": f"{bm} vs rule_based [{sub}]",
                             "n": int(mask.sum()), "effect": effect, "effect_name": eff,
                             "statistic": b - c, "p_value": p,
                             "n_ml_right_rule_wrong": b, "n_ml_wrong_rule_right": c})
    t = pd.DataFrame(rows)
    a = abl[abl.comparison == "tier2_vs_tier1"]
    t = pd.concat([t, pd.DataFrame({
        "antibiotic": a.antibiotic, "split_type": "B_snp_cluster_cv", "feature_tier": "tier2 vs tier1",
        "test": "DeLong", "comparison": a.model_name + ": tier2 vs tier1", "n": np.nan,
        "effect": a.d_auc, "effect_name": "delta_auc", "statistic": a.delong_z,
        "p_value": a.delong_p})], ignore_index=True)
    t["p_value_bh_fdr"] = multipletests(t.p_value, method="fdr_bh")[1]
    t["significant_fdr_0.05"] = t.p_value_bh_fdr < 0.05
    return t


def intermediate_sensitivity(best: dict) -> pd.DataFrame:
    """Score I isolates with the Split-B fold model that never saw their SNP cluster."""
    import scipy.sparse as sp
    sens = pd.read_parquet(ROOT / "data/processed/modeling_sensitivity_I_as_R.parquet")
    geno = pd.read_parquet(ROOT / "data/processed/features/genotype_long.parquet")
    pr = pd.read_parquet(T / "all_predictions.parquet")
    meta = json.loads((T / "session4_meta.json").read_text())
    rows = []
    for d in STATE["selected_drugs"]:
        bm = best[d]
        spl = pd.read_parquet(ROOT / "data/splits" / f"{d}_splits.parquet")
        inter = sens[(sens.antibiotic == d) & (sens.phenotype == "I")]
        fold_of_cluster = spl.groupby("cluster_id").split_B_fold.first()
        models = {k: joblib.load(ROOT / meta[d]["saved_models"][f"tier2/B_snp_cluster_cv/fold{k}"])
                  for k in range(CFG["cv_folds"])}
        fs = geno[geno.biosample_acc.isin(inter.biosample_acc)
                  & geno.feature_type.isin(["ACQUIRED_GENE", "POINT_MUTATION"])]
        fsets = fs.groupby("biosample_acc").feature.agg(set)
        probs = []
        for bs, cl in zip(inter.biosample_acc, inter.cluster_id):
            f = fsets.get(bs, set())
            ks = [int(fold_of_cluster[cl])] if cl in fold_of_cluster.index else list(models)
            ps = []
            for k in ks:
                cols = models[k]["columns"]
                x = np.array([[1.0 if c in f else 0.0 for c in cols]], dtype=np.float32)
                ps.append(models[k]["model"].predict_proba(x)[0, 1])
            probs.append(float(np.mean(ps)))
        inter = inter.assign(y_prob=probs)
        # rule-based prediction for I isolates
        from importlib import util
        spec = util.spec_from_file_location("m4", ROOT / "src/04_train_models.py")
        m4 = util.module_from_spec(spec); spec.loader.exec_module(m4)
        rule_i = m4.rule_predict(d, [fsets.get(b, set()) for b in inter.biosample_acc])["rule_based"]

        for model in (bm, "rule_based"):
            prim = pr[(pr.antibiotic == d) & (pr.split_type == "B_snp_cluster_cv")
                      & (pr.feature_tier == "tier2") & (pr.model_name == model)]
            y0, h0 = prim.y_true.to_numpy(), prim.y_pred.to_numpy()
            hi = (inter.y_prob.to_numpy() >= 0.5).astype(int) if model == bm else rule_i
            y1 = np.concatenate([y0, np.ones(len(inter), int)])
            h1 = np.concatenate([h0, hi])
            for label, yy, hh in (("primary (I excluded)", y0, h0), ("sensitivity (I -> R)", y1, h1)):
                tp, tn, fp, fn = confusion(yy, hh)
                rows.append({"antibiotic": d, "model_name": model, "dataset": label,
                             "split_type": "B_snp_cluster_cv", "feature_tier": "tier2",
                             "n": len(yy), "n_I_added": len(inter) if "I ->" in label else 0,
                             "CA_pct": 100 * (tp + tn) / len(yy),
                             "VME_pct": 100 * fn / (tp + fn), "ME_pct": 100 * fp / (tn + fp),
                             "I_isolates_called_R_pct": 100 * hi.mean() if len(inter) else np.nan})
    return pd.DataFrame(rows)


def main() -> int:
    pr = pd.read_parquet(T / "all_predictions.parquet")
    cal = pd.read_parquet(T / "calibrated_predictions.parquet")
    best = {d: m["top_tree_model"] for d, m in json.loads((T / "session4_meta.json").read_text()).items()}
    allp = pd.concat([pr, cal], ignore_index=True)

    groups = list(allp.groupby(KEYS, sort=True))
    print(f"evaluating {len(groups)} combinations x {B} bootstraps ...", flush=True)
    master = pd.DataFrame(Parallel(n_jobs=NJ, verbose=0)(
        delayed(evaluate_group)(k, g) for k, g in groups))
    master["is_best_model"] = master.apply(lambda r: r.model_name == best[r.antibiotic], axis=1)
    master.to_csv(T / "master_performance_table.csv", index=False)
    print("master table done", flush=True)

    leak = leakage_table(pr, best); leak.to_csv(T / "leakage_inflation_table.csv", index=False)
    abl = ablation_table(pr); abl.to_csv(T / "feature_ablation_table.csv", index=False)
    calt = calibration_table(master, best); calt.to_csv(T / "calibration_table.csv", index=False)
    tests = tests_table(pr, best, abl); tests.to_csv(T / "statistical_tests.csv", index=False)
    inter = intermediate_sensitivity(best); inter.to_csv(T / "intermediate_sensitivity.csv", index=False)

    # ---- headline numbers -----------------------------------------------------
    mb = master[(master.calibration == "none") & (master.feature_tier == "tier2")]
    head = {"best_model": best, "per_drug": {}}
    for d in STATE["selected_drugs"]:
        r = {}
        for s in ("B_snp_cluster_cv", "C_temporal", "D_geographic"):
            for m in (best[d], "rule_based"):
                x = mb[(mb.antibiotic == d) & (mb.split_type == s) & (mb.model_name == m)].iloc[0]
                r[f"{s}|{m}"] = {k: round(float(x[k]), 4) for k in (
                    "roc_auc", "roc_auc_ci_lo", "roc_auc_ci_hi", "CA_pct", "VME_pct",
                    "VME_pct_ci_lo", "VME_pct_ci_hi", "ME_pct", "ME_pct_ci_lo", "ME_pct_ci_hi")}
        a = abl[(abl.antibiotic == d) & (abl.model_name == best[d]) & (abl.comparison == "tier2_vs_tier1")].iloc[0]
        r["tier2_vs_tier1"] = {k: round(float(a[k]), 4) for k in ("d_auc", "d_auc_ci_lo", "d_auc_ci_hi", "delong_p")}
        lk = leak[(leak.antibiotic == d) & (leak.model_name == best[d]) & (leak.feature_tier == "tier2")]
        r["leakage"] = {row.comparison: {"pooled_dAUC": round(float(row.Delta_AUC_pooled), 4),
                                         "matched_dAUC": round(float(row.matched_d_auc), 4),
                                         "matched_ci": [round(float(row.matched_d_auc_ci_lo), 4),
                                                        round(float(row.matched_d_auc_ci_hi), 4)]}
                        for row in lk.itertuples()}
        head["per_drug"][d] = r
    head["n_tests"] = len(tests)
    head["n_significant_fdr"] = int(tests["significant_fdr_0.05"].sum())
    head["any_model_meets_all_FDA_on_B"] = master[
        (master.split_type == "B_snp_cluster_cv") & master.meets_FDA_CA & master.meets_FDA_VME
        & master.meets_FDA_ME][KEYS].to_dict("records")
    (T / "headline_numbers.json").write_text(json.dumps(head, indent=1, default=str))
    print(json.dumps({d: {k: v for k, v in r.items() if k in ("tier2_vs_tier1",)}
                      for d, r in head["per_drug"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
