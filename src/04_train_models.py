"""Session 4: rule-based baseline + 4 ML models across tiers and split regimes.

Experiment grid (per drug)
  tier1  x Split B                     (feature-tier ablation)
  tier2  x Splits A, B, C, D           (split-regime benchmark + ablation)
  tier3  x Splits A, B, C, D
Models: rule_based (Model 0), logreg, random_forest, xgboost, lightgbm.

Leakage controls
  * Hyper-parameters tuned by inner 3-fold GroupKFold (groups = SNP cluster)
    on the outer-training data only.
  * Fold-safe feature filter: keep columns present in >= MIN_COUNT training
    isolates (label-free, computed on the outer-training set only).
  * Class imbalance handled with class weights / scale_pos_weight computed on
    the training set.
Calibration: for each drug, the tree model with the best Split-B tier-2 OOF
PR-AUC is re-fit with CalibratedClassifierCV (isotonic and sigmoid, inner
GroupKFold) on Splits B, C, D.

Usage: python src/04_train_models.py [--drugs d1,d2] [--models m1,m2]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import xgboost as xgb  # noqa: E402
import yaml  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,  # noqa: E402
                             brier_score_loss, f1_score, matthews_corrcoef,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config/config.yaml").read_text())
STATE = json.loads((ROOT / "PROJECT_STATE.json").read_text())
SEED, NJ = CFG["random_seed"], CFG["n_jobs"]
FEAT = ROOT / "data/processed/features"
TABLES, MODELS = ROOT / "results/tables", ROOT / "models"
PARTIAL = TABLES / "_session4_partial"
MIN_COUNT = 5
INNER_K = 3
SCORING = "average_precision"

TIER_SHORT = {"tier1_acquired_only": "tier1", "tier2_acquired_plus_point": "tier2",
              "tier3_full_engineered": "tier3"}
GRID = [("tier1_acquired_only", "B"),
        *[(t, s) for t in ("tier2_acquired_plus_point", "tier3_full_engineered")
          for s in ("A", "B", "C", "D")]]
SPLIT_NAME = {"A": "A_random_cv", "B": "B_snp_cluster_cv", "C": "C_temporal", "D": "D_geographic"}
TREE_MODELS = ["random_forest", "xgboost", "lightgbm"]
ML_MODELS = ["logreg", *TREE_MODELS]

# ---------------------------------------------------------------------------
# Model 0: rule-based genotypic baseline
# ---------------------------------------------------------------------------
SHV_ESBL = r"^blaSHV-(?:2|2A|5|7|12|18|30|31|38|45|105|129|134)$"
CARBAPENEMASE = r"^bla(?:NDM|KPC|VIM|IMP|OXA-48|OXA-181|OXA-232|OXA-244)"
RULES = {
    "ciprofloxacin": [r"^(?:gyrA|gyrB|parC|parE)_", r"^qnr", r"^aac\(6'\)-Ib-cr", r"^qepA", r"^oqx[AB]"],
    "ceftriaxone": [r"^blaCTX-M", r"^blaCMY", SHV_ESBL, r"^blaDHA", CARBAPENEMASE, r"^ampC_[A-Z]-\d+[A-Z]"],
    "cefotaxime": [r"^blaCTX-M", r"^blaCMY", SHV_ESBL, r"^blaDHA", CARBAPENEMASE, r"^ampC_[A-Z]-\d+[A-Z]"],
    "gentamicin": [r"^aac\(3\)", r"^ant\(2''\)", r"^armA", r"^rmt", r"^npmA"],
    "ampicillin": [r"^blaTEM", r"^blaOXA", r"^blaSHV", r"^blaCTX-M", r"^blaCMY", r"^blaDHA",
                   CARBAPENEMASE, r"^ampC_[A-Z]-\d+[A-Z]"],
    "meropenem": [CARBAPENEMASE],
}
SXT_TMP, SXT_SUL = [r"^dfr[AB]"], [r"^sul[123]"]


def rule_predict(drug: str, feats: list[set]) -> dict[str, np.ndarray]:
    """Return {model_name: 0/1 predictions}. SXT: AND is primary, OR secondary."""
    has = lambda pats: np.array([any(re.search(p, f) for p in pats for f in s)  # noqa: E731
                                 for s in feats], dtype=int)
    if drug == "trimethoprim-sulfamethoxazole":
        t, s = has(SXT_TMP), has(SXT_SUL)
        return {"rule_based": t & s, "rule_based_sxt_or": t | s}
    return {"rule_based": has(RULES[drug])}


# ---------------------------------------------------------------------------
# ML models
# ---------------------------------------------------------------------------
def make_model(name: str, y_train: np.ndarray, n_jobs: int):
    pos = max(1, int(y_train.sum()))
    spw = (len(y_train) - pos) / pos
    if name == "logreg":
        est = make_pipeline(StandardScaler(), LogisticRegression(
            solver="liblinear", class_weight="balanced", max_iter=5000,
            random_state=SEED))  # liblinear default penalty = L2
        grid = {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]}
    elif name == "random_forest":
        est = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                     random_state=SEED, n_jobs=n_jobs)
        grid = {"max_depth": [10, 20, None], "min_samples_leaf": [2, 5]}
    elif name == "xgboost":
        est = xgb.XGBClassifier(tree_method="hist", n_estimators=300, subsample=0.8,
                                colsample_bytree=0.8, scale_pos_weight=spw,
                                eval_metric="logloss", random_state=SEED, n_jobs=n_jobs)
        grid = {"max_depth": [4, 6, 8], "learning_rate": [0.05, 0.1]}
    elif name == "lightgbm":
        est = lgb.LGBMClassifier(n_estimators=300, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, class_weight="balanced",
                                 random_state=SEED, n_jobs=n_jobs, verbose=-1,
                                 deterministic=True, force_row_wise=True)
        grid = {"num_leaves": [15, 31, 63], "learning_rate": [0.05, 0.1]}
    else:
        raise ValueError(name)
    return est, grid


def set_n_jobs(est, n: int):
    for k in ("n_jobs",):
        if k in est.get_params():
            est.set_params(**{k: n})
    return est


def fold_filter(x_train) -> np.ndarray:
    return np.asarray((x_train != 0).sum(axis=0)).ravel() >= MIN_COUNT


def tune_and_fit(name, x_tr, y_tr, g_tr):
    est, grid = make_model(name, y_tr, n_jobs=1)
    inner = list(GroupKFold(n_splits=INNER_K).split(x_tr, y_tr, g_tr))
    gs = GridSearchCV(est, grid, scoring=SCORING, cv=inner, n_jobs=NJ, refit=False)
    gs.fit(x_tr, y_tr)
    best = gs.best_params_
    final, _ = make_model(name, y_tr, n_jobs=NJ)
    final.set_params(**best)
    final.fit(x_tr, y_tr)
    return final, best, float(gs.best_score_), inner


def outer_folds(spl: pd.DataFrame, split: str):
    if split in ("A", "B"):
        col = f"split_{split}_fold"
        for k in sorted(spl[col].unique()):
            yield k, np.where(spl[col] != k)[0], np.where(spl[col] == k)[0]
    else:
        col = f"split_{split}_set"
        yield 0, np.where(spl[col] == "train")[0], np.where(spl[col] == "test")[0]


def metrics(y, p, yhat) -> dict:
    two = len(np.unique(y)) == 2
    return {"n": len(y), "n_R": int(y.sum()),
            "roc_auc": roc_auc_score(y, p) if two else np.nan,
            "pr_auc": average_precision_score(y, p) if two else np.nan,
            "balanced_accuracy": balanced_accuracy_score(y, yhat),
            "f1": f1_score(y, yhat, zero_division=0),
            "mcc": matthews_corrcoef(y, yhat),
            "brier": brier_score_loss(y, p)}


# ---------------------------------------------------------------------------
def run_drug(drug: str, models: list[str]) -> None:
    out_pred = PARTIAL / f"{drug}__predictions.parquet"
    if out_pred.exists():
        print(f"[{drug}] already done, skipping (delete {out_pred.name} to rerun)")
        return
    spl = pd.read_parquet(ROOT / "data/splits" / f"{drug}_splits.parquet")
    y = spl.y.to_numpy()
    groups = spl.cluster_id.to_numpy()
    geno = pd.read_parquet(FEAT / "genotype_long.parquet")
    geno = geno[geno.feature_type.isin(["ACQUIRED_GENE", "POINT_MUTATION"])]
    fsets = geno.groupby("biosample_acc").feature.agg(set)
    feats = [fsets.get(b, set()) for b in spl.biosample_acc]
    rules = rule_predict(drug, feats)

    preds, hp, fitted = [], [], {}
    base_cols = {"biosample_acc": spl.biosample_acc.to_numpy(), "pds_acc": spl.pds_acc.to_numpy(),
                 "cluster_id": groups, "y_true": y}
    for tier, split in GRID:
        X = sp.load_npz(FEAT / f"{drug}__{tier}.npz").tocsr()
        cols = np.array(json.loads((FEAT / f"{drug}__{tier}.columns.json").read_text()))
        for k, tr, te in outer_folds(spl, split):
            meta = {"antibiotic": drug, "split_type": SPLIT_NAME[split],
                    "feature_tier": TIER_SHORT[tier], "fold": int(k)}

            def add(model_name, prob, pred, calibration="none"):
                preds.append(pd.DataFrame({**{c: v[te] for c, v in base_cols.items()},
                                           "y_prob": prob.astype(float), "y_pred": pred.astype(int),
                                           "model_name": model_name, "calibration": calibration,
                                           **meta}))

            for rname, r in rules.items():
                add(rname, r[te].astype(float), r[te])

            keep = fold_filter(X[tr])
            x_tr, x_te = X[tr][:, keep].toarray(), X[te][:, keep].toarray()
            for m in models:
                t0 = time.time()
                est, best, inner_score, _ = tune_and_fit(m, x_tr, y[tr], groups[tr])
                p = est.predict_proba(x_te)[:, 1]
                add(m, p, (p >= 0.5).astype(int))
                hp.append({**meta, "model_name": m, "best_params": json.dumps(best, default=str),
                           "inner_cv_" + SCORING: inner_score, "n_features_after_filter": int(keep.sum()),
                           "n_train": len(tr), "n_test": len(te), "fit_seconds": round(time.time() - t0, 1)})
                if m in TREE_MODELS and split in ("B", "C", "D") and tier != "tier1_acquired_only":
                    fitted[(m, TIER_SHORT[tier], SPLIT_NAME[split], int(k))] = {
                        "model": est, "columns": cols[keep].tolist(), "best_params": best,
                        "train_index": tr, "test_index": te}
            print(f"[{drug}] {TIER_SHORT[tier]} {SPLIT_NAME[split]} fold{k}: "
                  f"{int(keep.sum())} feats", flush=True)

    pr = pd.concat(preds, ignore_index=True)
    hp = pd.DataFrame(hp)

    # ---- choose top tree model (Split B, tier2 OOF PR-AUC) and calibrate -------
    b2 = pr[(pr.split_type == "B_snp_cluster_cv") & (pr.feature_tier == "tier2")
            & pr.model_name.isin(TREE_MODELS)]
    top = (b2.groupby("model_name").apply(lambda d: average_precision_score(d.y_true, d.y_prob))
             .sort_values(ascending=False))
    top_model = top.index[0]
    print(f"[{drug}] top tree model (Split B tier2 OOF PR-AUC): {top_model} ({top.iloc[0]:.4f})")

    cal_preds = []
    X = sp.load_npz(FEAT / f"{drug}__tier2_acquired_plus_point.npz").tocsr()
    for split in ("B", "C", "D"):
        for k, tr, te in outer_folds(spl, split):
            info = fitted[(top_model, "tier2", SPLIT_NAME[split], int(k))]
            keep = fold_filter(X[tr])
            x_tr, x_te = X[tr][:, keep].toarray(), X[te][:, keep].toarray()
            inner = list(GroupKFold(n_splits=INNER_K).split(x_tr, y[tr], groups[tr]))
            for method in ("isotonic", "sigmoid"):
                base, _ = make_model(top_model, y[tr], n_jobs=NJ)
                base.set_params(**info["best_params"])
                cal = CalibratedClassifierCV(base, method=method, cv=inner)
                cal.fit(x_tr, y[tr])
                p = cal.predict_proba(x_te)[:, 1]
                cal_preds.append(pd.DataFrame({
                    **{c: v[te] for c, v in base_cols.items()}, "y_prob": p,
                    "y_pred": (p >= 0.5).astype(int), "model_name": top_model,
                    "calibration": method, "antibiotic": drug, "split_type": SPLIT_NAME[split],
                    "feature_tier": "tier2", "fold": int(k)}))
    cal = pd.concat(cal_preds, ignore_index=True)

    # ---- save models for SHAP (top tree model, tiers 2/3, Splits B/C/D) ----------
    MODELS.mkdir(parents=True, exist_ok=True)
    saved = {}
    for (m, t, s, k), info in fitted.items():
        if m != top_model:
            continue
        path = MODELS / f"{drug}__{m}__{t}__{s}__fold{k}.joblib"
        joblib.dump({**info, "antibiotic": drug, "model_name": m, "feature_tier": t,
                     "split_type": s, "fold": k, "seed": SEED}, path, compress=3)
        saved[f"{t}/{s}/fold{k}"] = str(path.relative_to(ROOT))

    PARTIAL.mkdir(parents=True, exist_ok=True)
    hp.to_csv(PARTIAL / f"{drug}__hyperparameters.csv", index=False)
    cal.to_parquet(PARTIAL / f"{drug}__calibrated.parquet", index=False)
    (PARTIAL / f"{drug}__meta.json").write_text(json.dumps(
        {"top_tree_model": top_model, "top_tree_scores": top.to_dict(), "saved_models": saved}, indent=1))
    pr.to_parquet(out_pred, index=False)  # written last = drug complete


def summarise() -> None:
    pr = pd.concat([pd.read_parquet(p) for p in sorted(PARTIAL.glob("*__predictions.parquet"))],
                   ignore_index=True)
    cal = pd.concat([pd.read_parquet(p) for p in sorted(PARTIAL.glob("*__calibrated.parquet"))],
                    ignore_index=True)
    hp = pd.concat([pd.read_csv(p) for p in sorted(PARTIAL.glob("*__hyperparameters.csv"))],
                   ignore_index=True)
    pr.to_parquet(TABLES / "all_predictions.parquet", index=False)
    cal.to_parquet(TABLES / "calibrated_predictions.parquet", index=False)
    hp.to_csv(TABLES / "hyperparameters_selected.csv", index=False)

    keys = ["antibiotic", "split_type", "feature_tier", "model_name", "calibration"]
    perf = (pd.concat([pr, cal]).groupby(keys)
              .apply(lambda d: pd.Series(metrics(d.y_true.to_numpy(), d.y_prob.to_numpy(),
                                                 d.y_pred.to_numpy())))
              .reset_index())
    perf.to_csv(TABLES / "model_performance_summary.csv", index=False)
    meta = {p.name.split("__")[0]: json.loads(p.read_text()) for p in PARTIAL.glob("*__meta.json")}
    (TABLES / "session4_meta.json").write_text(json.dumps(meta, indent=1))
    piv = perf[perf.calibration == "none"].pivot_table(
        index=["antibiotic", "model_name"], columns=["split_type", "feature_tier"], values="roc_auc")
    print(piv.round(3).to_string())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drugs", default=",".join(STATE["selected_drugs"]))
    ap.add_argument("--models", default=",".join(ML_MODELS))
    ap.add_argument("--summarise-only", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if not a.summarise_only:
        for d in a.drugs.split(","):
            td = time.time()
            run_drug(d, a.models.split(","))
            print(f"[{d}] done in {time.time() - td:.0f}s", flush=True)
    summarise()
    print(f"total {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
