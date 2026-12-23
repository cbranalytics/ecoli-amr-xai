"""Session 3 gate: check feature matrices against split manifests, then record state."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
FEAT = ROOT / "data/processed/features"
SP = ROOT / "PROJECT_STATE.json"
STATE = json.loads(SP.read_text())
TIERS = ["tier1_acquired_only", "tier2_acquired_plus_point", "tier3_full_engineered"]
QRDR = ("gyrA_", "parC_", "parE_", "gyrB_")


def main() -> int:
    errs = []
    g = pd.read_parquet(FEAT / "genotype_long.parquet")
    cat = pd.read_csv(FEAT / "feature_catalog.csv")
    ftype = dict(zip(cat.feature, cat.feature_type))
    matrices = {}
    for d in STATE["selected_drugs"]:
        spl = pd.read_parquet(ROOT / "data/splits" / f"{d}_splits.parquet", columns=["biosample_acc"])
        n = len(spl)
        ri = {b: i for i, b in enumerate(spl.biosample_acc)}
        matrices[d] = {}
        cols_by_tier = {}
        for t in TIERS:
            m = sp.load_npz(FEAT / f"{d}__{t}.npz").tocsr()
            cols = json.loads((FEAT / f"{d}__{t}.columns.json").read_text())
            cols_by_tier[t] = cols
            matrices[d][t] = f"data/processed/features/{d}__{t}.npz"
            if m.shape != (n, len(cols)):
                errs.append(f"{d} {t}: shape {m.shape} vs rows {n}, cols {len(cols)}")
                continue
            if not np.isfinite(m.data).all():
                errs.append(f"{d} {t}: NaN/Inf present")
            if len(set(cols)) != len(cols):
                errs.append(f"{d} {t}: duplicate column names")
            if (np.asarray((m != 0).sum(axis=0)).ravel() == 0).any():
                errs.append(f"{d} {t}: all-zero column present")
            types = {ftype.get(c, "?") for c in cols}
            if t == "tier1_acquired_only" and types != {"ACQUIRED_GENE"}:
                errs.append(f"{d} tier1 contains {types - {'ACQUIRED_GENE'}}")
            if t != "tier3_full_engineered" and "DERIVED" in types:
                errs.append(f"{d} {t}: derived features leaked in")
            if t == "tier2_acquired_plus_point":
                if not any(c.startswith(QRDR) for c in cols):
                    errs.append(f"{d} tier2: no QRDR point mutations")
                # Row alignment: rebuild the matrix from the genotype table by biosample.
                x = g[g.biosample_acc.isin(ri) & g.feature.isin(set(cols))]
                ci = {c: i for i, c in enumerate(cols)}
                ref = sp.csr_matrix((np.ones(len(x)), (x.biosample_acc.map(ri), x.feature.map(ci))),
                                    shape=m.shape)
                ref.data[:] = 1
                if (abs(ref - m)).nnz:
                    errs.append(f"{d} tier2: rows do not match genotype table")
        if not set(cols_by_tier["tier1_acquired_only"]) <= set(cols_by_tier["tier2_acquired_plus_point"]):
            errs.append(f"{d}: tier1 not a subset of tier2")
        if cols_by_tier["tier3_full_engineered"][:len(cols_by_tier["tier2_acquired_plus_point"])] \
                != cols_by_tier["tier2_acquired_plus_point"]:
            errs.append(f"{d}: tier3 does not start with tier2 columns")
        n_pt = sum(c.startswith(QRDR) for c in cols_by_tier["tier2_acquired_plus_point"])
        print(f"  OK  {d:<32} rows={n:,}  tier dims="
              f"{[len(cols_by_tier[t]) for t in TIERS]}  QRDR mutations={n_pt}")

    if errs:
        print("GATE FAILED:\n  - " + "\n  - ".join(errs))
        return 1

    STATE["artifacts"].update({
        "genotype_long": "data/processed/features/genotype_long.parquet",
        "feature_catalog": "data/processed/features/feature_catalog.csv",
        "feature_manifest": "data/processed/features/feature_manifest.json",
        "feature_tier_summary": "results/tables/feature_tier_summary.csv",
        "feature_matrices": matrices,
    })
    STATE["feature_tiers"] = TIERS
    STATE["gates"]["session_3_features_passed"] = True
    if 3 not in STATE["completed_sessions"]:
        STATE["completed_sessions"].append(3)
    SP.write_text(json.dumps(STATE, indent=2) + "\n")
    print("SESSION 3 COMPLETE — GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
