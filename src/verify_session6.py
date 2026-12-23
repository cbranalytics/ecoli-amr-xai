"""Session 6 gate: SHAP stability, discordance and wet-lab tables exist and are coherent."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SHAPD = ROOT / "results/shap"
WET = ROOT / "results/wetlab"
SP = ROOT / "PROJECT_STATE.json"
STATE = json.loads(SP.read_text())
DRUGS = set(STATE["selected_drugs"])
REQUIRED = {
    "shap_stability": SHAPD / "shap_stability_summary.csv",
    "discordant_error_analysis": SHAPD / "discordant_error_analysis.csv",
    "wetlab_pcr_targets": WET / "wetlab_pcr_target_recommendations.csv",
    "shap_fold_agreement_pairs": SHAPD / "shap_fold_agreement_pairs.csv",
    "discordant_isolates": SHAPD / "discordant_isolates.csv",
    "wetlab_panel_coverage": WET / "wetlab_panel_coverage.csv",
    "wetlab_expected_concordance_2x2": WET / "wetlab_expected_concordance_2x2.csv",
    "shap_importance_long": SHAPD / "shap_feature_importance_long.parquet",
    "shap_computation_log": SHAPD / "shap_computation_log.csv",
    "shap_models_used": SHAPD / "shap_models_used.csv",
    "wetlab_protocol_guide": WET / "wetlab_protocol_guide.md",
}
# Genes a conventional gel PCR must not be asked to resolve.
POINT = re.compile(r"_[A-Z]-?\d+[A-Z]|_[A-Z]\d+[A-Z]$")


def main() -> int:
    errs = []
    for k, p in REQUIRED.items():
        if not p.is_file() or p.stat().st_size == 0:
            errs.append(f"missing/empty {k}: {p.relative_to(ROOT)}")
    if errs:
        print("GATE FAILED:\n  - " + "\n  - ".join(errs))
        return 1

    s = pd.read_csv(REQUIRED["shap_stability"])
    d = pd.read_csv(REQUIRED["discordant_error_analysis"])
    w = pd.read_csv(REQUIRED["wetlab_pcr_targets"])
    cov = pd.read_csv(REQUIRED["wetlab_panel_coverage"])
    cat = pd.read_csv(ROOT / "data/processed/features/feature_catalog.csv").set_index("feature")
    runs = pd.read_csv(REQUIRED["shap_computation_log"])

    for name, df in (("stability", s), ("discordance", d), ("wetlab", w)):
        if df.empty:
            errs.append(f"{name} table has no rows")
        if set(df.antibiotic) != DRUGS:
            errs.append(f"{name}: drugs {set(df.antibiotic)} != {DRUGS}")
        print(f"[{name}] {len(df)} rows, {df.antibiotic.nunique()} drugs")

    # SHAP was computed on every B fold and the external D holdout, for both explainers.
    for drug, g in runs.groupby("antibiotic"):
        got = set(zip(g.explainer, g.split, g.fold))
        want = {(e, "B_snp_cluster_cv", k) for e in ("tree", "linear") for k in range(5)} | \
               {(e, "D_geographic", 0) for e in ("tree", "linear")}
        if got != want:
            errs.append(f"{drug}: SHAP runs {sorted(want - got)} missing")
    if (runs.n_explained > 3000).any():
        errs.append("a SHAP run exceeded the 3,000-isolate cap")
    if (runs.n_explained <= 0).any() or (runs.n_features <= 0).any():
        errs.append("empty SHAP run")

    # Stability columns are well formed.
    for c in ("mean_abs_shap_B", "sd_abs_shap_B", "n_folds_in_top15", "top15_jaccard_B_vs_D",
              "spearman_top30_mean_within_B"):
        if s[c].isna().all():
            errs.append(f"stability: {c} all NaN")
    if not s.n_folds_in_top15.between(0, 5).all():
        errs.append("stability: n_folds_in_top15 outside 0-5")
    if not s.top15_jaccard_B_vs_D.dropna().between(0, 1).all():
        errs.append("stability: Jaccard outside [0,1]")
    roles = set(s.feature_role)
    for need in ("Universal Causal Candidate", "Cross-Class / Co-Resistance Hitchhiker"):
        if need not in roles:
            errs.append(f"stability: no feature classified as '{need}'")

    # Discordance percentages are percentages, and VME/ME counts agree with the predictions.
    for c in ("VME_pct", "ME_pct", "VME_pct_zero_known_determinants", "ME_pct_carrying_known_gene"):
        x = d[c].dropna()
        if len(x) and not x.between(0, 100).all():
            errs.append(f"discordance: {c} outside [0,100]")
    pr = pd.read_parquet(ROOT / "results/tables/all_predictions.parquet")
    for _, r in d.iterrows():
        p = pr[(pr.antibiotic == r.antibiotic) & (pr.feature_tier == "tier2")
               & (pr.split_type == r.split_type) & (pr.model_name == r.model_name)]
        n_vme = int(((p.y_true == 1) & (p.y_pred == 0)).sum())
        n_me = int(((p.y_true == 0) & (p.y_pred == 1)).sum())
        if (n_vme, n_me) != (r.n_VME, r.n_ME):
            errs.append(f"{r.antibiotic} {r.split_type} {r.model_name}: VME/ME "
                        f"{r.n_VME}/{r.n_ME} != predictions {n_vme}/{n_me}")

    # Wet-lab targets: PCR-amenable acquired genes only, no point mutations, on-class, real data.
    if not w.pcr_detectable.all():
        errs.append("wetlab: a target is not PCR-detectable")
    if not w.on_class_for_drug.all():
        errs.append("wetlab: an off-class hitchhiker reached the recommendation table")
    for _, r in w.iterrows():
        row = cat.loc[r.gene_target] if r.gene_target in cat.index else None
        if row is None:
            errs.append(f"wetlab: {r.gene_target} not in feature catalog")
            continue
        if row.feature_type != "ACQUIRED_GENE" or not bool(row.pcr_detectable_presence_absence):
            errs.append(f"wetlab: {r.gene_target} is {row.feature_type}, not a PCR-amenable gene")
        if POINT.search(r.gene_target):
            errs.append(f"wetlab: {r.gene_target} looks like a point mutation")
        if not (0 <= r.ppv_R_given_feature <= 1) or r.n_isolates_with_feature < 20:
            errs.append(f"wetlab: {r.gene_target} has implausible PPV/support")
    if (w.groupby("antibiotic").size() < 2).any():
        errs.append("wetlab: a drug has fewer than 2 verified targets")
    if not cov.panel_sensitivity_in_R.between(0, 1).all():
        errs.append("wetlab: panel sensitivity outside [0,1]")

    if errs:
        print("GATE FAILED:\n  - " + "\n  - ".join(errs[:30]))
        return 1

    n_univ = int((s.feature_role == "Universal Causal Candidate").sum())
    n_hitch = int((s.feature_role == "Cross-Class / Co-Resistance Hitchhiker").sum())
    print(f"  SHAP runs                 {len(runs)} (max n explained = {int(runs.n_explained.max())})")
    print(f"  universal candidates      {n_univ}")
    print(f"  cross-class hitchhikers   {n_hitch}")
    print(f"  verified PCR targets      {len(w)} across {w.antibiotic.nunique()} drugs")
    print("  panel sensitivity in R    " + ", ".join(
        f"{r.antibiotic.split('-')[0]}={r.panel_sensitivity_in_R:.2f}" for _, r in cov.iterrows()))

    STATE["artifacts"].update({k: str(p.relative_to(ROOT)) for k, p in REQUIRED.items()})
    STATE["artifacts"]["shap_arrays_dir"] = "results/shap/arrays"
    STATE["shap_explained_model"] = dict(
        pd.read_csv(REQUIRED["shap_models_used"])[["antibiotic", "explained_model"]].values)
    STATE["gates"]["session_6_shap_wetlab_passed"] = True
    if 6 not in STATE["completed_sessions"]:
        STATE["completed_sessions"].append(6)
    SP.write_text(json.dumps(STATE, indent=2) + "\n")
    print("SESSION 6 COMPLETE — GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
