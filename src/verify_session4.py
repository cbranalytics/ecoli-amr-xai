"""Session 4 gate: completeness and integrity of all_predictions.parquet."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SP = ROOT / "PROJECT_STATE.json"
STATE = json.loads(SP.read_text())
T = ROOT / "results/tables"
MODELS = {"rule_based", "logreg", "random_forest", "xgboost", "lightgbm"}
SPLITS = {"A_random_cv", "B_snp_cluster_cv", "C_temporal", "D_geographic"}
TIERS = {"tier1", "tier2", "tier3"}
GRID = {("tier1", "B_snp_cluster_cv")} | {(t, s) for t in ("tier2", "tier3") for s in SPLITS}
REQ = ["biosample_acc", "y_true", "y_prob", "y_pred", "pds_acc", "split_type",
       "feature_tier", "model_name", "antibiotic"]


def main() -> int:
    errs = []
    pr = pd.read_parquet(T / "all_predictions.parquet")
    cal = pd.read_parquet(T / "calibrated_predictions.parquet")
    print(f"[predictions] {len(pr):,} rows; calibrated {len(cal):,} rows")
    missing_cols = set(REQ) - set(pr.columns)
    if missing_cols:
        errs.append(f"missing columns {missing_cols}")
    # pds_acc is legitimately null for singletons; every other required column must be complete.
    for c in set(REQ) - {"pds_acc"} - missing_cols:
        if pr[c].isna().any():
            errs.append(f"NaN in {c}")
    if not pr.y_prob.between(0, 1).all() or not set(pr.y_pred.unique()) <= {0, 1}:
        errs.append("y_prob outside [0,1] or y_pred not binary")
    if cal.y_prob.isna().any():
        errs.append("NaN in calibrated y_prob")

    for d in STATE["selected_drugs"]:
        x = pr[pr.antibiotic == d]
        spl = pd.read_parquet(ROOT / "data/splits" / f"{d}_splits.parquet")
        if set(x.model_name) < MODELS or set(x.split_type) != SPLITS or set(x.feature_tier) != TIERS:
            errs.append(f"{d}: models={set(x.model_name)}, splits={set(x.split_type)}, tiers={set(x.feature_tier)}")
        for (t, s) in GRID:
            for m in MODELS:
                g = x[(x.feature_tier == t) & (x.split_type == s) & (x.model_name == m)]
                if s in ("A_random_cv", "B_snp_cluster_cv"):
                    ok = len(g) == len(spl) and g.biosample_acc.is_unique and \
                        set(g.biosample_acc) == set(spl.biosample_acc)
                else:
                    col = "split_C_set" if s == "C_temporal" else "split_D_set"
                    ok = set(g.biosample_acc) == set(spl.loc[spl[col] == "test", "biosample_acc"]) \
                        and g.biosample_acc.is_unique
                if not ok:
                    errs.append(f"{d} {t} {s} {m}: coverage mismatch (n={len(g)})")
        lab = x.merge(spl[["biosample_acc", "y"]], on="biosample_acc")
        if (lab.y_true != lab.y).any():
            errs.append(f"{d}: y_true disagrees with split manifest")
        print(f"  OK  {d:<32} rows={len(x):,}")

    meta = json.loads((T / "session4_meta.json").read_text())
    for d, m in meta.items():
        for k, p in m["saved_models"].items():
            obj = joblib.load(ROOT / p)
            if not hasattr(obj["model"], "predict_proba") or not obj["columns"]:
                errs.append(f"{d} {k}: bad saved model")

    if errs:
        print("GATE FAILED:\n  - " + "\n  - ".join(errs[:30]))
        return 1

    STATE["artifacts"].update({
        "all_predictions": "results/tables/all_predictions.parquet",
        "calibrated_predictions": "results/tables/calibrated_predictions.parquet",
        "model_performance_summary": "results/tables/model_performance_summary.csv",
        "hyperparameters_selected": "results/tables/hyperparameters_selected.csv",
        "session4_meta": "results/tables/session4_meta.json",
        "saved_models": {d: m["saved_models"] for d, m in meta.items()},
    })
    STATE["top_tree_model"] = {d: m["top_tree_model"] for d, m in meta.items()}
    STATE["gates"]["session_4_models_passed"] = True
    if 4 not in STATE["completed_sessions"]:
        STATE["completed_sessions"].append(4)
    SP.write_text(json.dumps(STATE, indent=2) + "\n")
    print("SESSION 4 COMPLETE — GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
