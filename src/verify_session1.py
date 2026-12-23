"""Session 1 completion gate; on success records results in PROJECT_STATE.json."""
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config/config.yaml").read_text())
ARTIFACTS = {
    "raw_amr_metadata": None,  # filled below
    "raw_cluster_assignments": None,
    "raw_checksums": "data/raw/SHA256SUMS",
    "isolates_clean": "data/processed/isolates_clean.parquet",
    "ast_long": "data/processed/ast_long.parquet",
    "antibiotic_feasibility_summary": "data/audit/antibiotic_feasibility_summary.csv",
    "geographic_temporal_summary": "data/audit/geographic_temporal_summary.csv",
    "country_summary": "data/audit/country_summary.csv",
    "audit_summary": "data/audit/audit_summary.json",
    "feasibility_report": "data/audit/feasibility_report.md",
}


def main() -> int:
    errs = []
    raw = ROOT / "data/raw"
    meta = sorted(raw.glob("PDG*.amr.metadata.tsv"))
    clus = sorted(raw.glob("PDG*.reference_target.all_isolates.tsv"))
    ARTIFACTS["raw_amr_metadata"] = str(meta[0].relative_to(ROOT)) if meta else None
    ARTIFACTS["raw_cluster_assignments"] = str(clus[0].relative_to(ROOT)) if clus else None
    for k, p in ARTIFACTS.items():
        if not p or not (ROOT / p).is_file():
            errs.append(f"missing artifact {k}: {p}")

    summ = json.loads((ROOT / ARTIFACTS["audit_summary"]).read_text())
    sel = summ["selected_drugs"]
    if len(sel) < 4:
        errs.append(f"only {len(sel)} drugs selected (need >= 4)")

    ast = pd.read_parquet(ROOT / ARTIFACTS["ast_long"], columns=["antibiotic", "phenotype"])
    m = CFG["min_minority_class_count"]
    print(f"[ast_long] {len(ast):,} rows")
    for d in sel:
        vc = ast.loc[ast.antibiotic == d, "phenotype"].value_counts()
        r, s = int(vc.get("R", 0)), int(vc.get("S", 0))
        ok = r >= m and s >= m
        print(f"  {'OK  ' if ok else 'FAIL'} {d:<32} R={r:>7,}  S={s:>7,}")
        if not ok:
            errs.append(f"{d}: R={r}, S={s} (< {m})")

    if errs:
        print("GATE FAILED:\n  - " + "\n  - ".join(errs))
        return 1

    sp = ROOT / "PROJECT_STATE.json"
    st = json.loads(sp.read_text())
    st["pdg_release"] = summ["pdg_release"]
    st["selected_drugs"] = sel
    st["artifacts"].update(ARTIFACTS)
    st["gates"]["session_1_data_audit_passed"] = True
    if 1 not in st["completed_sessions"]:
        st["completed_sessions"].append(1)
    sp.write_text(json.dumps(st, indent=2) + "\n")
    print("SESSION 1 COMPLETE — GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
