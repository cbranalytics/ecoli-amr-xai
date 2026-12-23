"""Session 5 gate: table completeness, CI validity, p-value validity; record state."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
T = ROOT / "results/tables"
SP = ROOT / "PROJECT_STATE.json"
STATE = json.loads(SP.read_text())
TABLES = ["master_performance_table", "leakage_inflation_table", "feature_ablation_table",
          "calibration_table", "statistical_tests", "intermediate_sensitivity"]


def ci_ok(df, point, lo, hi, errs, name):
    x = df[[point, lo, hi]].dropna()
    if len(x) == 0:
        errs.append(f"{name}: no valid CIs for {point}")
        return
    bad = ~((x[lo] <= x[point] + 1e-9) & (x[point] <= x[hi] + 1e-9))
    if bad.any():
        errs.append(f"{name}: {int(bad.sum())} rows with {point} outside its CI")
    print(f"  {name:<28} {point:<14} {len(x)} CIs valid")


def main() -> int:
    errs = []
    dfs = {}
    for t in TABLES:
        p = T / f"{t}.csv"
        if not p.is_file() or p.stat().st_size == 0:
            errs.append(f"missing/empty {t}")
            continue
        dfs[t] = pd.read_csv(p)
        if dfs[t].empty:
            errs.append(f"{t} has no rows")
        print(f"[{t}] {len(dfs[t])} rows")

    m = dfs["master_performance_table"]
    ml = m[~m.model_name.str.startswith("rule_based")]
    for k in ("roc_auc", "pr_auc", "VME_pct", "ME_pct"):
        ci_ok(ml, k, f"{k}_ci_lo", f"{k}_ci_hi", errs, "master (ML)")
    for k in ("roc_auc", "VME_pct", "ME_pct"):
        ci_ok(m, k, f"{k}_ci_lo", f"{k}_ci_hi", errs, "master (all)")
    if m[["roc_auc", "CA_pct", "VME_pct", "ME_pct"]].isna().any().any():
        errs.append("master: NaN in core metrics")
    if ml[["brier", "ece_10bin"]].isna().any().any():
        errs.append("master: NaN Brier/ECE for ML models")

    lk = dfs["leakage_inflation_table"]
    ci_ok(lk, "matched_d_auc", "matched_d_auc_ci_lo", "matched_d_auc_ci_hi", errs, "leakage")
    ab = dfs["feature_ablation_table"]
    ci_ok(ab, "d_auc", "d_auc_ci_lo", "d_auc_ci_hi", errs, "ablation")
    st = dfs["statistical_tests"]
    for c in ("p_value", "p_value_bh_fdr"):
        if st[c].isna().any() or not st[c].between(0, 1).all():
            errs.append(f"statistical_tests: invalid {c}")
    if not (st.p_value_bh_fdr >= st.p_value - 1e-12).all():
        errs.append("BH-adjusted p smaller than raw p")
    print(f"  statistical_tests            {len(st)} p-values in [0,1]")

    head = json.loads((T / "headline_numbers.json").read_text())
    if set(head["per_drug"]) != set(STATE["selected_drugs"]):
        errs.append("headline numbers missing drugs")

    if errs:
        print("GATE FAILED:\n  - " + "\n  - ".join(errs))
        return 1

    STATE["artifacts"].update({t: f"results/tables/{t}.csv" for t in TABLES})
    STATE["artifacts"]["headline_numbers"] = "results/tables/headline_numbers.json"
    STATE["gates"]["session_5_stats_passed"] = True
    if 5 not in STATE["completed_sessions"]:
        STATE["completed_sessions"].append(5)
    SP.write_text(json.dumps(STATE, indent=2) + "\n")
    print("SESSION 5 COMPLETE — GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
