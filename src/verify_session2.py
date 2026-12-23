"""Session 2 gate: independently re-check every split manifest, then record state."""
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config/config.yaml").read_text())
SP = ROOT / "PROJECT_STATE.json"
STATE = json.loads(SP.read_text())
K = CFG["cv_folds"]

ARTIFACTS = {
    "modeling_primary": "data/processed/modeling_primary.parquet",
    "modeling_sensitivity_I_as_R": "data/processed/modeling_sensitivity_I_as_R.parquet",
    "cohort_flow_diagram_counts": "results/tables/cohort_flow_diagram_counts.csv",
    "split_diagnostics": "results/tables/split_diagnostics.csv",
    "split_selection_log": "results/tables/split_selection_log.csv",
    "leakage_checks": "results/tables/leakage_checks.csv",
    "session2_manifest": "data/processed/session2_manifest.json",
}


def main() -> int:
    errs = []
    for k, p in ARTIFACTS.items():
        if not (ROOT / p).is_file():
            errs.append(f"missing {k}: {p}")
    split_paths = {}
    for d in STATE["selected_drugs"]:
        p = ROOT / "data/splits" / f"{d}_splits.parquet"
        if not p.is_file():
            errs.append(f"missing split manifest for {d}")
            continue
        split_paths[d] = str(p.relative_to(ROOT))
        df = pd.read_parquet(p)
        bs = lambda m: set(df.loc[m, "biosample_acc"])  # noqa: E731
        col = lambda m, c: set(df.loc[m, c])  # noqa: E731
        if df.biosample_acc.duplicated().any():
            errs.append(f"{d}: duplicate biosample rows")
        if not set(df.y.unique()) <= {0, 1}:
            errs.append(f"{d}: non-binary y")
        for c in ("split_A_fold", "split_B_fold"):
            if set(df[c]) != set(range(K)):
                errs.append(f"{d}: {c} folds {sorted(set(df[c]))}")
        for k in range(K):
            for c in ("split_A_fold", "split_B_fold"):
                if bs(df[c] == k) & bs(df[c] != k):
                    errs.append(f"{d} {c} fold{k}: BioSample overlap")
            if col(df.split_B_fold == k, "cluster_id") & col(df.split_B_fold != k, "cluster_id"):
                errs.append(f"{d} B fold{k}: SNP-cluster overlap")
        for s in ("C", "D"):
            tr, te = df[f"split_{s}_set"] == "train", df[f"split_{s}_set"] == "test"
            if not te.any() or not tr.any():
                errs.append(f"{d} {s}: empty train or test")
            if bs(tr) & bs(te):
                errs.append(f"{d} {s}: BioSample overlap")
        tr, te = df.split_D_set == "train", df.split_D_set == "test"
        if col(tr, "bioproject_acc") & col(te, "bioproject_acc"):
            errs.append(f"{d} D: BioProject overlap")
        sing = df[df.is_singleton]
        if not (sing.cluster_id == "SINGLETON_" + sing.biosample_acc).all():
            errs.append(f"{d}: singleton IDs malformed")
        print(f"  OK  {d:<32} n={len(df):>5,}  C cutoff={int(df.split_C_cutoff_year.iloc[0])}"
              f"  D={df.split_D_holdout.iloc[0]}")

    if errs:
        print("GATE FAILED:\n  - " + "\n  - ".join(errs))
        return 1

    sel = pd.read_csv(ROOT / ARTIFACTS["split_selection_log"])
    STATE["artifacts"].update(ARTIFACTS)
    STATE["artifacts"]["splits"] = split_paths
    STATE["split_choices"] = {
        d: {"C_cutoff_year": int(g[g.split == "C"].choice.iloc[0].split("=")[1]),
            "D_holdout": g[g.split == "D"].choice.iloc[0]}
        for d, g in sel.groupby("antibiotic")}
    STATE["gates"]["session_2_splits_passed"] = True
    if 2 not in STATE["completed_sessions"]:
        STATE["completed_sessions"].append(2)
    SP.write_text(json.dumps(STATE, indent=2) + "\n")
    print("SESSION 2 COMPLETE — GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
