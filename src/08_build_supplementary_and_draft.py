"""Session 7b: supplementary workbook, Methods & Results draft, reproducibility manifest.

Every number in the manuscript draft is read from a pipeline output at build time. The `F()`
formatter refuses NaN/inf, so a missing metric stops the build instead of reaching the text.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config/config.yaml").read_text())
STATE = json.loads((ROOT / "PROJECT_STATE.json").read_text())
T, SH, WET, AUD = (ROOT / "results/tables", ROOT / "results/shap", ROOT / "results/wetlab",
                   ROOT / "data/audit")
FIG = ROOT / "results/figures"
MAN = ROOT / "manuscript"
DRUGS = STATE["selected_drugs"]
ABBR = {"ciprofloxacin": "CIP", "ceftriaxone": "CRO", "gentamicin": "GEN",
        "trimethoprim-sulfamethoxazole": "SXT", "ampicillin": "AMP"}
NICE = {"ciprofloxacin": "ciprofloxacin", "ceftriaxone": "ceftriaxone", "gentamicin": "gentamicin",
        "trimethoprim-sulfamethoxazole": "trimethoprim-sulfamethoxazole", "ampicillin": "ampicillin"}
MODEL = {"logreg": "logistic regression", "random_forest": "random forest", "xgboost": "XGBoost",
         "lightgbm": "LightGBM", "rule_based": "rule-based"}
WETLAB = "**[TO BE COMPLETED AFTER WET-LAB PHASE]**"


def F(x, nd: int = 3, pct: bool = False) -> str:
    """Format a number for the manuscript; refuse anything that is not finite."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("non-finite value reached the manuscript")
    return f"{x:,.{nd}f}{'%' if pct else ''}"


def I(x) -> str:  # noqa: E743
    return f"{int(x):,}"


def P(p, sym: str = "p") -> str:
    """'p<0.0001' or 'p=0.012' (sym can be 'q')."""
    p = float(p)
    if not math.isfinite(p):
        raise ValueError("non-finite p-value")
    return f"{sym}<0.0001" if p < 1e-4 else f"{sym}={p:.4f}" if p < 0.001 else f"{sym}={p:.3f}"


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------
def load() -> dict:
    d = {
        "flow": pd.read_csv(T / "cohort_flow_diagram_counts.csv"),
        "feas": pd.read_csv(AUD / "antibiotic_feasibility_summary.csv"),
        "audit": json.loads((AUD / "audit_summary.json").read_text()),
        "sdiag": pd.read_csv(T / "split_diagnostics.csv"),
        "ssel": pd.read_csv(T / "split_selection_log.csv"),
        "lchk": pd.read_csv(T / "leakage_checks.csv"),
        "tiers": pd.read_csv(T / "feature_tier_summary.csv"),
        "hyper": pd.read_csv(T / "hyperparameters_selected.csv"),
        "master": pd.read_csv(T / "master_performance_table.csv"),
        "leak": pd.read_csv(T / "leakage_inflation_table.csv"),
        "abl": pd.read_csv(T / "feature_ablation_table.csv"),
        "cal": pd.read_csv(T / "calibration_table.csv"),
        "tests": pd.read_csv(T / "statistical_tests.csv"),
        "isens": pd.read_csv(T / "intermediate_sensitivity.csv"),
        "head": json.loads((T / "headline_numbers.json").read_text()),
        "stab": pd.read_csv(SH / "shap_stability_summary.csv"),
        "shaplog": pd.read_csv(SH / "shap_computation_log.csv"),
        "shapused": pd.read_csv(SH / "shap_models_used.csv"),
        "disc": pd.read_csv(SH / "discordant_error_analysis.csv"),
        "wet": pd.read_csv(WET / "wetlab_pcr_target_recommendations.csv"),
        "panel": pd.read_csv(WET / "wetlab_panel_coverage.csv"),
        "x2": pd.read_csv(WET / "wetlab_expected_concordance_2x2.csv"),
        "mp": pd.read_parquet(ROOT / "data/processed/modeling_primary.parquet",
                              columns=["biosample_acc", "antibiotic", "y", "country", "region",
                                       "collection_year", "cluster_id", "is_singleton"]),
    }
    d["best"] = d["head"]["best_model"]
    return d


# ---------------------------------------------------------------------------
# supplementary workbook
# ---------------------------------------------------------------------------
HEAD_FILL = PatternFill("solid", fgColor="1F4E79")
HEAD_FONT = Font(bold=True, color="FFFFFF", name="Arial", size=10)
BODY_FONT = Font(name="Arial", size=9)
ZEBRA = PatternFill("solid", fgColor="EEF3F8")
THIN = Side(style="thin", color="BFBFBF")


def style_sheet(ws, df: pd.DataFrame, title: str) -> None:
    ws.insert_rows(1, 2)
    ws["A1"] = title
    ws["A1"].font = Font(bold=True, name="Arial", size=12)
    hdr = 3
    for c in range(1, df.shape[1] + 1):
        cell = ws.cell(row=hdr, column=c)
        cell.fill, cell.font = HEAD_FILL, HEAD_FONT
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        cell.border = Border(bottom=THIN)
    for r in range(hdr + 1, hdr + 1 + len(df)):
        for c in range(1, df.shape[1] + 1):
            cell = ws.cell(row=r, column=c)
            cell.font = BODY_FONT
            if (r - hdr) % 2 == 0:
                cell.fill = ZEBRA
            if isinstance(cell.value, float):
                cell.number_format = "0.0000" if abs(cell.value) < 1 else "#,##0.00"
            elif isinstance(cell.value, int):
                cell.number_format = "#,##0"
    for c, col in enumerate(df.columns, start=1):
        sample = [str(col)] + [str(v) for v in df[col].head(200).tolist()]
        ws.column_dimensions[get_column_letter(c)].width = min(48, max(9, max(map(len, sample)) * 0.95 + 2))
    ws.row_dimensions[hdr].height = 30
    ws.freeze_panes = ws.cell(row=hdr + 1, column=2)
    ws.auto_filter.ref = f"A{hdr}:{get_column_letter(df.shape[1])}{hdr + len(df)}"


def build_workbook(d: dict) -> Path:
    sheets = {
        "S1_Cohort_Flow": (d["flow"], "Table S1. Cohort derivation per antibiotic (counts removed/remaining at each QC step)"),
        "S2_Drug_Feasibility": (d["feas"], "Table S2. Antibiotic feasibility audit (selection thresholds: "
                                f"≥{CFG['min_isolates_per_drug']} R+S isolates, ≥{CFG['min_minority_class_count']} minority class)"),
        "S3_Split_Diagnostics": (pd.concat([d["sdiag"], d["ssel"].assign(partition="selection_log")],
                                           ignore_index=True),
                                 "Table S3. Split diagnostics (four regimes) and temporal/geographic holdout selection log"),
        "S4_Master_Metrics": (d["master"], "Table S4. Master performance table with 95% bootstrap CIs "
                              f"({CFG['bootstrap_iterations']} stratified resamples)"),
        "S5_Leakage_Inflation": (d["leak"], "Table S5. Leakage inflation: pooled and isolate-matched ΔAUC/ΔPR-AUC/ΔVME"),
        "S6_Statistical_Tests": (d["tests"], "Table S6. DeLong and exact McNemar tests with Benjamini-Hochberg FDR"),
        "S7_SHAP_Stability": (d["stab"], "Table S7. SHAP stability, lineage/co-resistance classification and feature PPV"),
        "S8_WetLab_PCR_Targets": (d["wet"].merge(d["panel"][["antibiotic", "panel_sensitivity_in_R", "panel_ppv"]],
                                                 on="antibiotic"),
                                  "Table S8. Recommended PCR-amenable acquired-gene targets and panel coverage"),
    }
    readme = pd.DataFrame([{"Sheet": k, "Contents": v[1].split(". ", 1)[1], "Rows": len(v[0])}
                           for k, v in sheets.items()])
    readme.loc[len(readme)] = {"Sheet": "Provenance",
                               "Contents": f"NCBI Pathogen Detection {STATE['pdg_release']}; seed {CFG['random_seed']}; "
                                           f"built {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC",
                               "Rows": 0}
    out = ROOT / "results/Supplementary_Tables.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        style_sheet(xw.sheets["README"], readme, "Supplementary Tables — Explainable ML for E. coli AMR")
        for name, (df, title) in sheets.items():
            df = df.copy()
            for c in df.columns:  # Excel cannot hold pandas NA/extension types cleanly
                if str(df[c].dtype) in ("string", "str") or df[c].dtype == object:
                    df[c] = df[c].astype(object).where(df[c].notna(), None)
            df.to_excel(xw, sheet_name=name, index=False)
            style_sheet(xw.sheets[name], df, title)
    return out


# ---------------------------------------------------------------------------
# manuscript
# ---------------------------------------------------------------------------
def mrow(m, drug, split, model, tier="tier2", cal="none"):
    r = m[(m.antibiotic == drug) & (m.split_type == split) & (m.model_name == model)
          & (m.feature_tier == tier) & (m.calibration == cal)]
    assert len(r) == 1, (drug, split, model, tier, cal, len(r))
    return r.iloc[0]


def build_draft(d: dict) -> str:
    m, best, flow, feas = d["master"], d["best"], d["flow"], d["feas"]
    au = d["audit"]["completeness"]
    mp = d["mp"]
    iso = mp.drop_duplicates("biosample_acc")
    fin = flow[flow.step == "FINAL"].set_index("antibiotic")
    s7 = flow[flow.step == "S7"].set_index("antibiotic")
    s6 = flow[flow.step == "S6"].set_index("antibiotic")
    n_I = {dr: int(d["isens"][(d["isens"].antibiotic == dr)].n_I_added.max()) for dr in DRUGS}
    cnt = mp.groupby(["antibiotic", "y"]).size().unstack()
    feas_sel = feas.set_index("antibiotic")
    excluded = feas[(feas.priority_rank.notna()) & (~feas.selected.astype(bool))]

    L: list[str] = []
    A = L.append
    A("# Explainable machine learning for genotype-to-phenotype prediction of antimicrobial "
      "resistance in *Escherichia coli*: Methods and Results (draft)")
    A("")
    A(f"*Auto-generated {datetime.now(timezone.utc):%Y-%m-%d} from pipeline outputs "
      f"(NCBI Pathogen Detection release {STATE['pdg_release']}). Every number below is read "
      "programmatically from `results/`; do not edit numbers by hand — rerun "
      "`src/08_build_supplementary_and_draft.py` instead. Sections marked "
      f"{WETLAB} are filled after the local laboratory phase.*")
    A("")

    # ======================= METHODS =======================
    A("## Methods")
    A("")
    A("Reporting follows TRIPOD-AI (development and validation of a prediction model) and the "
      "MI-CLAIM minimum-information checklist; the item mapping is given at the end of this "
      "section.")
    A("")
    A("### Data source")
    A(f"Isolate metadata, antimicrobial susceptibility testing (AST) phenotypes and AMRFinderPlus "
      f"genotypes for the *Escherichia coli*/*Shigella* taxgroup were taken from NCBI Pathogen "
      f"Detection release `{STATE['pdg_release']}`, pinned via the versioned FTP directory and "
      f"verified by SHA-256 (Supplementary manifest). The release contains {I(au['n_isolates'])} "
      f"isolates ({I(au['n_biosamples'])} BioSamples), of which {I(au['n_ast_nonnull'])} carry an "
      f"AST record and {I(au['n_ast_real_biosamples'])} BioSamples have at least one interpretable "
      f"AST call. SNP-cluster membership (PDS accession) was joined from the release's "
      f"`reference_target.all_isolates.tsv`.")
    A("")
    A("### Antibiotic selection")
    A(f"Candidate antibiotics were screened in pre-specified priority order. An antibiotic was "
      f"eligible if it had ≥{I(CFG['min_isolates_per_drug'])} isolates with a resistant (R) or "
      f"susceptible (S) call and ≥{I(CFG['min_minority_class_count'])} isolates in the minority "
      f"class. Five antibiotics were selected, covering both mutation-driven "
      f"(ciprofloxacin) and acquired-gene-driven resistance: "
      + ", ".join(f"{NICE[x]} ({ABBR[x]})" for x in DRUGS) + ". "
      + " ".join(
          f"{r.antibiotic.capitalize()} was excluded "
          + (f"({I(r.n_RS)} R+S isolates < {I(CFG['min_isolates_per_drug'])})" if not r.passes_min_isolates
             else f"({I(r.minority_count)} minority-class isolates < {I(CFG['min_minority_class_count'])})") + "."
          for r in excluded.itertuples()) + " (Table S2.)")
    A("")
    A("### Cohort derivation and labels")
    A("For each antibiotic, isolates were retained if they had a target-level AST call, an "
      "assembly accession and an AMRFinderPlus genotype; BioSamples with discordant duplicate "
      "calls were removed, concordant duplicates collapsed, and *Shigella* spp. excluded. "
      "Resistant was coded 1 and susceptible 0. Intermediate (I) isolates were excluded from the "
      f"primary analysis and recoded as resistant in a pre-specified sensitivity analysis "
      f"(policy `{CFG['intermediate_policy']}`). Isolates without a SNP cluster were given a "
      "unique singleton group identifier so that no two unclustered isolates share a group. "
      "Final cohorts: " + "; ".join(
          f"{ABBR[x]} n={I(fin.loc[x, 'n_remaining'])} (R={I(cnt.loc[x, 1])}, S={I(cnt.loc[x, 0])}, "
          f"I excluded={I(n_I[x])})" for x in DRUGS) + " (Table S1).")
    A("")
    A("### Validation regimes")
    sd = d["sdiag"]
    a_share = sd[(sd.split == "A_random_cv") & (sd.role == "test")].pct_test_in_train_cluster
    ssel = d["ssel"]
    c_rows = ssel[ssel.split == "C"].set_index("antibiotic")
    d_rows = ssel[ssel.split == "D"].set_index("antibiotic")
    n_chk, n_pass = len(d["lchk"]), int(d["lchk"].passed.astype(bool).sum())
    A(f"Four out-of-sample regimes were evaluated for every antibiotic. **(A) Random CV**: "
      f"stratified {CFG['cv_folds']}-fold cross-validation ignoring population structure; "
      f"{F(a_share.min(), 1)}–{F(a_share.max(), 1)}% of validation isolates shared a SNP cluster "
      f"with the training folds. **(B) SNP-cluster CV**: StratifiedGroupKFold "
      f"({CFG['cv_folds']} folds) with SNP cluster as the group, so no cluster spans training and "
      f"validation. **(C) Temporal holdout**: training on isolates collected before a cutoff year "
      f"and testing on isolates collected in or after it; the default cutoff "
      f"({CFG['temporal_cutoff_year']}) was used unless it left <100 test isolates or <20 minority "
      f"isolates, in which case the year giving a test fraction closest to 20% was chosen "
      + "(" + "; ".join(f"{ABBR[x]} {c_rows.loc[x, 'choice'].replace('cutoff=', '')}, "
                        f"n_test={I(c_rows.loc[x, 'n_test'])}" for x in DRUGS) + "). "
      f"**(D) Geographic/BioProject holdout**: the largest region holding ≥15% of isolates and "
      f"≥50 minority-class isolates was held out entirely, with a fallback to all non-USA "
      f"BioProjects ("
      + "; ".join(f"{ABBR[x]} {d_rows.loc[x, 'choice'].replace('region:', '')}, "
                  f"n_test={I(d_rows.loc[x, 'n_test'])}" for x in DRUGS) + "). "
      f"Leakage assertions (no BioSample overlap in any regime; no SNP-cluster overlap in B; no "
      f"temporal or BioProject overlap in C/D) passed {n_pass}/{n_chk} checks (Table S3).")
    A("")
    A("### Genotypic features")
    tr = d["tiers"].copy()
    tr["tier_s"] = tr.tier.str.extract(r"^(tier\d)")
    dims = tr.pivot(index="antibiotic", columns="tier_s", values="n_features").reindex(DRUGS)
    A("AMRFinderPlus calls were parsed into binary presence/absence features. Three nested tiers "
      "were built: **tier 1**, acquired resistance genes only; **tier 2**, tier 1 plus "
      "chromosomal point mutations (AMRFinderPlus `=POINT` calls); **tier 3**, tier 2 plus 22 "
      "engineered summary features (determinant counts, efflux/porin and *ampC*-promoter flags, "
      "gene-family indicators). Columns that were all zero in a cohort were dropped; within each "
      "training fold, features present in fewer than 5 training isolates were removed "
      "(label-free filter, re-applied per fold). Dimensions (tier 1 / 2 / 3): "
      + "; ".join(f"{ABBR[x]} {I(dims.loc[x, 'tier1'])}/{I(dims.loc[x, 'tier2'])}/{I(dims.loc[x, 'tier3'])}"
                  for x in DRUGS) + ".")
    A("")
    A("### Models")
    A("A rule-based genotypic baseline called an isolate resistant if it carried any catalogued "
      "determinant for the drug class (for trimethoprim-sulfamethoxazole, a *dfr* gene **and** a "
      "*sul* gene). Four machine-learning models were trained: L2-penalised logistic regression "
      "(liblinear, balanced class weights, C ∈ {0.01, 0.1, 1, 10}); random forest (300 trees, "
      "balanced, max depth ∈ {10, 20, none} × min samples per leaf ∈ {2, 5}); XGBoost (histogram, "
      "300 rounds, subsample and column subsample 0.8, positive-class weighting; max depth ∈ "
      "{4, 6, 8} × learning rate ∈ {0.05, 0.1}); and LightGBM (300 rounds, balanced, deterministic; "
      "leaves ∈ {15, 31, 63} × learning rate ∈ {0.05, 0.1}). Hyperparameters were tuned by nested "
      "cross-validation inside each outer training set with GroupKFold(3) on SNP cluster, "
      f"optimising average precision; the selected values are listed per fold "
      f"({I(len(d['hyper']))} rows) in the supplementary materials. All randomness was seeded "
      f"({CFG['random_seed']}). For each antibiotic the tree model with the highest pooled "
      "out-of-fold PR-AUC under SNP-cluster CV on tier 2 was designated the best model: "
      + "; ".join(f"{ABBR[x]} {MODEL[best[x]]}" for x in DRUGS) + ".")
    A("")
    A("### Calibration")
    A("The best model was recalibrated with isotonic and sigmoid (Platt) calibration fitted by "
      "inner GroupKFold within each training set, and evaluated by Brier score and 10-bin expected "
      "calibration error (ECE).")
    A("")
    A("### Performance metrics and statistics")
    A(f"Discrimination was summarised by ROC-AUC and PR-AUC; clinical error rates followed FDA/CLSI "
      f"definitions: categorical agreement (CA), very major error (VME, resistant called "
      f"susceptible, per resistant isolate) and major error (ME, susceptible called resistant, per "
      f"susceptible isolate), with targets CA ≥90%, VME ≤1.5% and ME ≤3.0%. 95% confidence "
      f"intervals came from {I(CFG['bootstrap_iterations'])} class-stratified bootstrap resamples; "
      f"paired differences reused identical resample indices. Leakage inflation was quantified as "
      f"the difference between random CV and each structured regime, both pooled and on matched "
      f"isolates (random-CV predictions restricted to the comparator's test isolates). Paired "
      f"ROC-AUC differences were tested with DeLong's test and paired error-rate differences with "
      f"the exact McNemar test; p-values were adjusted with the Benjamini-Hochberg procedure "
      f"across all {I(len(d['tests']))} tests.")
    A("")
    A("### Explainability")
    sl = d["shaplog"]
    A(f"Exact Shapley values were computed with `shap.TreeExplainer` for the best gradient-boosted "
      f"model on tier 2 (XGBoost for all five antibiotics by PR-AUC; for drugs where random forest "
      f"was the overall best tree model, the XGBoost fit was reproduced from the hyperparameters "
      f"selected for the same fold) on every SNP-cluster validation fold and on the geographic "
      f"holdout, and with `shap.LinearExplainer` on the matching logistic regression "
      f"({I(len(sl))} explainer runs; up to {I(sl.n_explained.max())} isolates per run, so no "
      f"sub-sampling was required). Stability was summarised by the Jaccard index of top-15 "
      f"features between folds and between internal (B) and external (D) cohorts, and by the "
      f"Spearman correlation of mean |SHAP| over the union of top-30 features. A feature was "
      f"labelled a *universal causal candidate* if it belonged to a resistance class acting on the "
      f"antibiotic, appeared in the top 15 in ≥4 of 5 folds and in the external top 15; it was "
      f"labelled a *cross-class / co-resistance hitchhiker* if it was highly ranked but belonged to "
      f"a different antibiotic class.")
    A("")
    A("### Discordance and wet-lab target selection")
    A("Very major and major errors of the explained model under SNP-cluster CV and the geographic "
      "holdout were cross-referenced with each isolate's catalogued determinants for the drug. "
      "Candidate PCR targets were restricted to acquired genes detectable by conventional "
      "presence/absence PCR (point mutations excluded) that act on the antibiotic's class, and "
      "ranked by SHAP magnitude, fold stability, PPV for resistance and prevalence in low- and "
      "middle-income-country isolates; three targets per antibiotic were retained.")
    A("")
    A("### Local laboratory validation")
    A(f"{WETLAB} Source and number (target 40–50) of local *E. coli* isolates, AST method and "
      "breakpoint standard (CLSI/EUCAST version), DNA extraction, primer sequences and amplicon "
      "sizes, multiplex grouping, PCR cycling conditions, positive/negative/internal controls, "
      "and gel documentation.")
    A("")
    A("### Software and reproducibility")
    A(f"Analyses ran on CPU only in Python {platform.python_version()} with scikit-learn "
      f"{metadata.version('scikit-learn')}, XGBoost {metadata.version('xgboost-cpu') if _has('xgboost-cpu') else metadata.version('xgboost')}, "
      f"LightGBM {metadata.version('lightgbm')}, SHAP {metadata.version('shap')}, statsmodels "
      f"{metadata.version('statsmodels')}, pandas {metadata.version('pandas')} and DuckDB "
      f"{metadata.version('duckdb')}. The complete pipeline is reproduced by `run_all.sh`; exact "
      "package versions, data checksums and seeds are in `REPRODUCIBILITY_MANIFEST.md`.")
    A("")
    A("### TRIPOD-AI / MI-CLAIM mapping")
    A("| Item | Where addressed |")
    A("|---|---|")
    for item, where in [
        ("Source of data, dates, setting (TRIPOD-AI 5–6; MI-CLAIM data)", "Data source; Fig. 1; Table S1"),
        ("Outcome definition and handling of intermediates (TRIPOD-AI 7)", "Cohort derivation and labels; Results: sensitivity analysis"),
        ("Predictors and pre-processing (TRIPOD-AI 8)", "Genotypic features"),
        ("Sample size / class balance (TRIPOD-AI 9)", "Antibiotic selection; Table S2"),
        ("Missing data (TRIPOD-AI 10)", "Cohort derivation (missing assembly/genotype removed; singleton groups)"),
        ("Model building, tuning, leakage control (TRIPOD-AI 12; MI-CLAIM model)", "Models; Validation regimes; Table S3"),
        ("Performance measures and uncertainty (TRIPOD-AI 12e, 16)", "Performance metrics and statistics; Table S4"),
        ("Internal–external validation (TRIPOD-AI 10b, 16)", "Temporal and geographic holdouts; Fig. 2"),
        ("Calibration (TRIPOD-AI 16)", "Calibration; Fig. 4B"),
        ("Model explanation and its stability (MI-CLAIM interpretability)", "Explainability; Fig. 5; Table S7"),
        ("Error analysis / fairness across settings (TRIPOD-AI 20)", "Discordance; Fig. 6A"),
        ("Code and data availability (TRIPOD-AI 23; MI-CLAIM reproducibility)", "Software and reproducibility; manifest"),
    ]:
        A(f"| {item} | {where} |")
    A("")

    # ======================= RESULTS =======================
    A("## Results")
    A("")
    A("### Study cohort")
    yrs = iso.collection_year.dropna().astype(int)
    nreal = iso[~iso.cluster_id.str.startswith("SINGLETON_")].cluster_id.nunique()
    nsing = int(iso.is_singleton.sum())
    top_c = iso.country.value_counts()
    A(f"The five antibiotic cohorts comprised {I(iso.biosample_acc.nunique())} unique isolates "
      f"collected {yrs.min()}–{yrs.max()} ({I(iso.collection_year.isna().sum())} without a year) "
      f"from {I(iso.country.nunique())} countries; {top_c.index[0]} contributed "
      f"{I(top_c.iloc[0])} ({F(100 * top_c.iloc[0] / len(iso), 1)}%) and {top_c.index[1]} "
      f"{I(top_c.iloc[1])} ({F(100 * top_c.iloc[1] / len(iso), 1)}%). Isolates fell into "
      f"{I(nreal)} SNP clusters plus {I(nsing)} singletons. Resistance prevalence was "
      + ", ".join(f"{F(100 * cnt.loc[x, 1] / cnt.loc[x].sum(), 1)}% ({ABBR[x]})" for x in
                  sorted(DRUGS, key=lambda z: cnt.loc[z, 1] / cnt.loc[z].sum()))
      + " (Fig. 1; Table S1). Only "
      f"{I(iso.region.eq('Asia & Middle East').sum())} isolates came from Asia and the Middle East, "
      f"including {I(iso.country.eq('Pakistan').sum())} from Pakistan.")
    A("")

    A("### Predictive performance under SNP-cluster cross-validation")
    A("Table 1 gives the best model per antibiotic under SNP-cluster CV on tier 2, with the rule-"
      "based baseline for reference.")
    A("")
    A("**Table 1.** Best model vs rule-based baseline, SNP-cluster CV, tier 2 (95% bootstrap CI).")
    A("")
    A("| Antibiotic | Model | ROC-AUC | PR-AUC | CA (%) | VME (%) | ME (%) |")
    A("|---|---|---|---|---|---|---|")
    for x in DRUGS:
        for mn in (best[x], "rule_based"):
            r = mrow(m, x, "B_snp_cluster_cv", mn)
            pr_ci = (f" ({F(r.pr_auc_ci_lo)}–{F(r.pr_auc_ci_hi)})"
                     if math.isfinite(r.pr_auc_ci_lo) else "")
            A(f"| {ABBR[x]} | {MODEL[mn]} | {F(r.roc_auc)} ({F(r.roc_auc_ci_lo)}–{F(r.roc_auc_ci_hi)}) | "
              f"{F(r.pr_auc)}{pr_ci} | {F(r.CA_pct, 1)} | "
              f"{F(r.VME_pct, 1)} ({F(r.VME_pct_ci_lo, 1)}–{F(r.VME_pct_ci_hi, 1)}) | "
              f"{F(r.ME_pct, 1)} ({F(r.ME_pct_ci_lo, 1)}–{F(r.ME_pct_ci_hi, 1)}) |")
    A("")
    bm = pd.DataFrame([mrow(m, x, "B_snp_cluster_cv", best[x]) for x in DRUGS])
    allfda = m[m.meets_FDA_CA.astype(bool) & m.meets_FDA_VME.astype(bool) & m.meets_FDA_ME.astype(bool)]
    A(f"Best-model ROC-AUC ranged {F(bm.roc_auc.min())}–{F(bm.roc_auc.max())} and CA "
      f"{F(bm.CA_pct.min(), 1)}–{F(bm.CA_pct.max(), 1)}%, comfortably above the 90% CA target, but "
      f"VME was {F(bm.VME_pct.min(), 1)}–{F(bm.VME_pct.max(), 1)}% against a 1.5% target. Of the "
      f"{I(len(m))} model × regime × tier × calibration configurations evaluated, "
      f"{I(len(allfda))} met all three FDA targets on point estimates"
      + ("" if allfda.empty else
         " (" + "; ".join(f"{ABBR[r.antibiotic]} {MODEL[r.model_name]}, {r.feature_tier}, "
                          f"{r.split_type.split('_', 1)[1].replace('_', ' ')}: VME {F(r.VME_pct, 2)}%, "
                          f"95% CI upper bound {F(r.VME_pct_ci_hi, 2)}%"
                          for r in allfda.itertuples()) + ")")
      + f", and {('none' if int((allfda.VME_pct_ci_hi <= 1.5).sum()) == 0 else I(int((allfda.VME_pct_ci_hi <= 1.5).sum())))}"
      f" did so with the VME confidence interval below the limit. The VME criterion was the "
      f"binding constraint "
      f"({I(int(m.meets_FDA_VME.astype(bool).sum()))} configurations met it, against "
      f"{I(int(m.meets_FDA_CA.astype(bool).sum()))} meeting CA and "
      f"{I(int(m.meets_FDA_ME.astype(bool).sum()))} meeting ME).")
    A("")

    A("### Phylogenetic leakage and generalisation (Fig. 2)")
    lk = d["leak"]
    lk = lk[(lk.feature_tier == "tier2") & lk.is_best_model.astype(bool)]

    def lkv(drug, comp, col):
        return lk[(lk.antibiotic == drug) & (lk.comparison == comp)][col].iloc[0]
    cl = [lkv(x, "A_minus_Cluster", "matched_d_auc") for x in DRUGS]
    cl_lo = [lkv(x, "A_minus_Cluster", "matched_d_auc_ci_lo") for x in DRUGS]
    cl_hi = [lkv(x, "A_minus_Cluster", "matched_d_auc_ci_hi") for x in DRUGS]
    n_ci0 = sum(lo <= 0 <= hi for lo, hi in zip(cl_lo, cl_hi))
    A(f"Random CV inflated ROC-AUC over SNP-cluster CV by only {F(min(cl), 4)} to {F(max(cl), 4)}; "
      f"the 95% CI included zero for {n_ci0} of {len(DRUGS)} antibiotics. Temporal and geographic "
      f"shifts mattered more, but the conventional pooled comparison — random-CV AUC on all "
      f"isolates against holdout AUC on a different subset — overstated the loss. Scoring the random-CV "
      f"predictions on the same test isolates changed the temporal ΔAUC (pooled → matched) from "
      + "; ".join(f"{F(lkv(x, 'A_minus_Temporal', 'Delta_AUC_pooled'), 3)} to "
                  f"{F(lkv(x, 'A_minus_Temporal', 'matched_d_auc'), 3)} ({ABBR[x]})" for x in DRUGS)
      + ", and the geographic ΔAUC from "
      + "; ".join(f"{F(lkv(x, 'A_minus_Geo', 'Delta_AUC_pooled'), 3)} to "
                  f"{F(lkv(x, 'A_minus_Geo', 'matched_d_auc'), 3)} ({ABBR[x]})" for x in DRUGS)
      + f". For {sum(lkv(x, 'A_minus_Temporal', 'matched_d_auc') < lkv(x, 'A_minus_Temporal', 'Delta_AUC_pooled') for x in DRUGS)} "
      f"of {len(DRUGS)} antibiotics the matched temporal inflation was smaller than the pooled "
      f"estimate, and its 95% CI included zero for "
      f"{sum(lkv(x, 'A_minus_Temporal', 'matched_d_auc_ci_lo') <= 0 <= lkv(x, 'A_minus_Temporal', 'matched_d_auc_ci_hi') for x in DRUGS)}"
      f"; much of the apparent temporal decline therefore reflects a different case mix in later "
      "isolates rather than model decay. Geographic inflation was small in both analyses "
      f"(matched ΔAUC ≤ {F(max(lkv(x, 'A_minus_Geo', 'matched_d_auc') for x in DRUGS), 3)}) (Table S5).")
    A("")

    A("### Contribution of point mutations (Fig. 3)")
    ab = d["abl"][d["abl"].comparison == "tier2_vs_tier1"]
    cip = ab[ab.antibiotic == "ciprofloxacin"]
    oth = ab[ab.antibiotic != "ciprofloxacin"]
    t3 = d["abl"][d["abl"].comparison == "tier3_vs_tier2"]
    A(f"Adding chromosomal point mutations (tier 2 vs tier 1) raised ciprofloxacin ROC-AUC by "
      f"{F(cip.d_auc.min())}–{F(cip.d_auc.max())} across the four models (DeLong "
      f"{P(cip.delong_p.max())} for every model) and PR-AUC by {F(cip.d_prauc.min())}–"
      f"{F(cip.d_prauc.max())}. For the acquired-gene-driven antibiotics the gain was "
      f"{F(oth.d_auc.min())}–{F(oth.d_auc.max())}. Engineered features (tier 3 vs tier 2) changed "
      f"ROC-AUC by {F(t3.d_auc.min())} to {F(t3.d_auc.max())}. With tier 2, the best model "
      f"exceeded the rule-based baseline's ROC-AUC for every antibiotic, most for ciprofloxacin "
      f"({F(mrow(m, 'ciprofloxacin', 'B_snp_cluster_cv', 'rule_based').roc_auc)} → "
      f"{F(mrow(m, 'ciprofloxacin', 'B_snp_cluster_cv', best['ciprofloxacin']).roc_auc)}).")
    A("")

    A("### Model comparison")
    ts = d["tests"]
    dl = ts[(ts.test == "DeLong") & ts.comparison.str.endswith(" vs logreg")]
    mc = ts[(ts.test.str.startswith("McNemar")) & ts.comparison.str.contains(r"\(VME\)")
            & (ts.split_type == "B_snp_cluster_cv")]
    more = mc[(mc.n_ml_wrong_rule_right > mc.n_ml_right_rule_wrong) & mc["significant_fdr_0.05"].astype(bool)]
    fewer = mc[(mc.n_ml_wrong_rule_right < mc.n_ml_right_rule_wrong) & mc["significant_fdr_0.05"].astype(bool)]
    ns = mc[~mc["significant_fdr_0.05"].astype(bool)]
    A(f"Tree ensembles did not outperform logistic regression: the best tree model's ROC-AUC "
      f"differed significantly from logistic regression in "
      f"{I(int(dl['significant_fdr_0.05'].astype(bool).sum()))} of {I(len(dl))} antibiotic × regime "
      f"comparisons after FDR correction"
      + "".join(f" ({ABBR[r.antibiotic]}, {r.split_type.split('_', 1)[1].replace('_', ' ')}: "
                f"ΔAUC {F(r.effect, 3)}, {P(r.p_value_bh_fdr, 'q')})"
                for r in dl[dl['significant_fdr_0.05'].astype(bool)].itertuples())
      + f"; all other differences were ≤ "
      f"{F(dl[~dl['significant_fdr_0.05'].astype(bool)].effect.abs().max(), 4)}. Against the "
      f"rule-based baseline under SNP-cluster CV, the best model made significantly more very "
      f"major errors for "
      + ", ".join(f"{ABBR[r.antibiotic]} ({I(r.n_ml_wrong_rule_right)} resistant isolates missed only "
                  f"by the model vs {I(r.n_ml_right_rule_wrong)} missed only by the rule, "
                  f"{P(r.p_value_bh_fdr, 'q')})" for r in more.itertuples())
      + " and significantly fewer for "
      + ", ".join(f"{ABBR[r.antibiotic]} ({I(r.n_ml_wrong_rule_right)} vs {I(r.n_ml_right_rule_wrong)}, "
                  f"{P(r.p_value_bh_fdr, 'q')})" for r in fewer.itertuples())
      + (("; the difference was not significant for " + ", ".join(ABBR[a] for a in ns.antibiotic))
         if len(ns) else "")
      + f". Overall {I(int(ts['significant_fdr_0.05'].astype(bool).sum()))} of {I(len(ts))} tests "
      f"remained significant after FDR correction (Table S6).")
    A("")

    A("### Clinical error rates under distribution shift (Fig. 4A)")
    geo = pd.DataFrame([mrow(m, x, "D_geographic", best[x]) for x in DRUGS]).set_index("antibiotic")
    tmp = pd.DataFrame([mrow(m, x, "C_temporal", best[x]) for x in DRUGS]).set_index("antibiotic")
    A("On the geographic holdout, ROC-AUC stayed at "
      f"{F(geo.roc_auc.min())}–{F(geo.roc_auc.max())} but VME rose to "
      + ", ".join(f"{F(geo.loc[x, 'VME_pct'], 1)}% ({F(geo.loc[x, 'VME_pct_ci_lo'], 1)}–"
                  f"{F(geo.loc[x, 'VME_pct_ci_hi'], 1)}; {ABBR[x]})" for x in DRUGS)
      + ". Under the temporal holdout VME was "
      + ", ".join(f"{F(tmp.loc[x, 'VME_pct'], 1)}% ({ABBR[x]})" for x in DRUGS)
      + " and ME "
      + ", ".join(f"{F(tmp.loc[x, 'ME_pct'], 1)}% ({ABBR[x]})" for x in DRUGS)
      + ". Preserved discrimination therefore did not protect against missed resistance at the "
      "default 0.5 threshold.")
    A("")

    A("### Calibration (Fig. 4B)")
    cal = d["cal"]

    def ce(x, s, c, col="ece_10bin"):
        return cal[(cal.antibiotic == x) & (cal.split_type == s) & (cal.calibration == c)][col].iloc[0]
    worse = [x for x in DRUGS if ce(x, "D_geographic", "isotonic") > ce(x, "D_geographic", "none")]
    A("Under SNP-cluster CV, isotonic recalibration reduced ECE from "
      + ", ".join(f"{F(ce(x, 'B_snp_cluster_cv', 'none'))} to {F(ce(x, 'B_snp_cluster_cv', 'isotonic'))} ({ABBR[x]})"
                  for x in DRUGS)
      + f". On the geographic holdout, however, isotonic recalibration increased ECE for "
      f"{len(worse)} of {len(DRUGS)} antibiotics ("
      + ", ".join(f"{ABBR[x]} {F(ce(x, 'D_geographic', 'none'))} → {F(ce(x, 'D_geographic', 'isotonic'))}"
                  for x in worse)
      + "); calibration learned within the training distribution did not transfer.")
    A("")

    A("### Sensitivity analysis: intermediates recoded as resistant")
    isn = d["isens"]
    rows = []
    for x in DRUGS:
        g = isn[(isn.antibiotic == x) & (isn.model_name == best[x])].set_index("dataset")
        p0, p1 = g.loc["primary (I excluded)"], g.loc["sensitivity (I -> R)"]
        rows.append((x, int(p1.n_I_added), p1.CA_pct - p0.CA_pct, p0.VME_pct, p1.VME_pct))
    big = max(rows, key=lambda r: r[4] - r[3])
    A("Recoding intermediate isolates as resistant changed best-model CA by "
      f"{F(min(r[2] for r in rows), 2)} to {F(max(r[2] for r in rows), 2)} percentage points. The "
      f"largest effect was for {NICE[big[0]]} ({I(big[1])} intermediates added), where VME rose "
      f"from {F(big[3], 1)}% to {F(big[4], 1)}%, consistent with intermediate isolates sitting "
      "near the breakpoint and being predicted susceptible.")
    A("")

    A("### Explanations and their stability (Fig. 5)")
    st = d["stab"]
    g1 = st.groupby("antibiotic")[["top15_jaccard_mean_within_B", "top15_jaccard_B_vs_D",
                                    "spearman_top30_mean_within_B", "spearman_tree_vs_linear_B"]].first()
    top1 = st.sort_values("mean_abs_shap_B", ascending=False).groupby("antibiotic").head(1).set_index("antibiotic")
    all_on = (top1.feature_role == "Universal Causal Candidate").all()
    jw = g1.top15_jaccard_mean_within_B
    A(("The highest-ranked feature was a universal causal candidate for every antibiotic: "
       if all_on else "The highest-ranked features were: ")
      + ", ".join(f"*{top1.loc[x, 'feature']}* ({ABBR[x]}, mean |SHAP| {F(top1.loc[x, 'mean_abs_shap_B'], 2)})"
                  for x in DRUGS)
      + f". Explanations were most stable for {NICE[jw.idxmax()]} and least stable for "
      f"{NICE[jw.idxmin()]}: mean top-15 Jaccard across SNP-cluster folds was "
      + ", ".join(f"{F(g1.loc[x, 'top15_jaccard_mean_within_B'], 2)} ({ABBR[x]})" for x in DRUGS)
      + ", and between internal and geographic-holdout explanations "
      + ", ".join(f"{F(g1.loc[x, 'top15_jaccard_B_vs_D'], 2)} ({ABBR[x]})" for x in DRUGS)
      + ". Tree and linear explanations agreed with Spearman ρ "
      f"{F(g1.spearman_tree_vs_linear_B.min(), 2)}–{F(g1.spearman_tree_vs_linear_B.max(), 2)}.")
    A("")
    roles = st.feature_role.value_counts()
    hh = st[st.feature_role == "Cross-Class / Co-Resistance Hitchhiker"].sort_values("rank_B").head(8)
    A(f"Of {I(len(st))} highly ranked features, {I(roles.get('Universal Causal Candidate', 0))} "
      f"were classified as universal causal candidates and "
      f"{I(roles.get('Cross-Class / Co-Resistance Hitchhiker', 0))} as cross-class hitchhikers. "
      "The most prominent hitchhikers were "
      + "; ".join(f"*{r.feature}* ({r.antibiotic_class}) ranked #{I(r.rank_B)} for {ABBR[r.antibiotic]} "
                  f"(PPV {F(r.ppv_R_given_feature, 2)})" for r in hh.itertuples())
      + ". These reflect plasmid and integron co-carriage (e.g., *sul1* with aminoglycoside "
      "cassettes) and clonal structure (fluoroquinolone-resistance mutations in lineages that also "
      "carry ESBLs), not causal mechanisms (Table S7).")
    A("")

    A("### Failure-mode analysis (Fig. 6A)")
    dc = d["disc"]
    dcb = dc[(dc.split_type == "B_snp_cluster_cv") & (dc.model_name != "rule_based")].set_index("antibiotic")
    dcd = dc[(dc.split_type == "D_geographic") & (dc.model_name != "rule_based")].set_index("antibiotic")
    A("Under SNP-cluster CV, the share of very major errors in isolates carrying **no** catalogued "
      "determinant for the antibiotic was "
      + ", ".join(f"{F(dcb.loc[x, 'VME_pct_zero_known_determinants'], 1)}% "
                  f"({I(dcb.loc[x, 'VME_n_zero_known_determinants'])}/{I(dcb.loc[x, 'n_VME'])}; {ABBR[x]})"
                  for x in DRUGS)
      + ". These isolates are resistant through mechanisms absent from the feature set "
      "(uncatalogued genes, porin loss, efflux over-expression) or are mislabelled, and no model "
      "trained on these features can recover them. Conversely, "
      + ", ".join(f"{F(dcb.loc[x, 'ME_pct_carrying_known_gene'], 1)}% ({ABBR[x]})" for x in DRUGS)
      + " of major errors carried a known determinant, pointing to silent or poorly expressed "
      "genes, partial assemblies or MICs just below the breakpoint. On the geographic holdout the "
      f"ciprofloxacin VME count rose to {I(dcd.loc['ciprofloxacin', 'n_VME'])}, of which only "
      f"{F(dcd.loc['ciprofloxacin', 'VME_pct_zero_known_determinants'], 1)}% lacked a determinant — "
      "in that setting most misses were isolates whose determinants the model under-weighted.")
    A("")

    A("### PCR target prioritisation (Fig. 6B)")
    w, pn = d["wet"], d["panel"].set_index("antibiotic")
    A("Three PCR-amenable acquired-gene targets were prioritised per antibiotic (Table S8): "
      + "; ".join(f"{ABBR[x]}: " + ", ".join(f"*{g}*" for g in w[w.antibiotic == x].sort_values("priority").gene_target)
                  for x in DRUGS)
      + ". In the NCBI cohort the three-gene panel detected "
      + ", ".join(f"{F(100 * pn.loc[x, 'panel_sensitivity_in_R'], 0)}% ({ABBR[x]})" for x in DRUGS)
      + " of resistant isolates with PPV "
      + ", ".join(f"{F(pn.loc[x, 'panel_ppv'], 2)} ({ABBR[x]})" for x in DRUGS)
      + ". Because fluoroquinolone resistance is predominantly chromosomal, a conventional PCR "
      f"panel would miss {F(pn.loc['ciprofloxacin', 'R_isolates_missed_pct'], 0)}% of "
      "ciprofloxacin-resistant isolates; QRDR sequencing is required for that antibiotic.")
    A("")

    A("### Local laboratory validation")
    A(f"{WETLAB}")
    A("")
    A("**Table 2.** Expected vs observed PCR/AST concordance for the local isolate panel. Expected "
      "counts are scaled from the NCBI cohort for 45 isolates; observed counts are entered after "
      "the laboratory phase.")
    A("")
    A("| Antibiotic | Gene | Expected PCR+/R | Expected PCR+/S | Expected PCR−/R | Expected PCR−/S | Observed (PCR+/R, PCR+/S, PCR−/R, PCR−/S) | Cohen's κ |")
    A("|---|---|---|---|---|---|---|---|")
    for r in d["x2"].itertuples():
        A(f"| {ABBR[r.antibiotic]} | *{r.gene_target}* | {F(r.expected_PCRpos_ASTres, 1)} | "
          f"{F(r.expected_PCRpos_ASTsus, 1)} | {F(r.expected_PCRneg_ASTres, 1)} | "
          f"{F(r.expected_PCRneg_ASTsus, 1)} | [TO BE COMPLETED AFTER WET-LAB PHASE] | "
          f"[TO BE COMPLETED AFTER WET-LAB PHASE] |")
    A("")

    # ======================= FIGURE LEGENDS =======================
    A("## Figure legends")
    A("")
    A(f"**Figure 1. Study cohort.** (A) Resistant and susceptible isolates per antibiotic. "
      f"(B) Collection year of the {I(len(yrs))} isolates with a recorded year; dashed and dotted "
      f"lines mark the temporal holdout cutoffs. (C) The ten best-represented countries, coloured by "
      f"region. (D) SNP-cluster size distribution ({I(nreal)} clusters; {I(nsing)} singletons "
      f"not shown).")
    A("")
    A("**Figure 2. Leakage and generalisation benchmark.** (A) ROC-AUC and (B) PR-AUC of the best "
      "model (tier 2) under random CV, SNP-cluster CV, temporal holdout and geographic holdout; "
      "error bars are 95% bootstrap CIs. (C) ROC-AUC inflation of random CV relative to each "
      "structured regime: open circles, pooled comparison; filled circles with 95% CI, comparison "
      "on matched test isolates.")
    A("")
    A("**Figure 3. Feature-tier ablation.** (A) ROC-AUC and (B) PR-AUC under SNP-cluster CV for the "
      "rule-based baseline and the best model trained on tiers 1–3. (C) Paired ΔROC-AUC (tier 2 − "
      "tier 1) with 95% bootstrap CI for each model.")
    A("")
    A("**Figure 4. Clinical error rates and calibration.** (A) VME and ME (95% CI) for the rule-based "
      "baseline and the best model under SNP-cluster CV, temporal and geographic holdouts; dashed "
      "lines mark FDA limits (VME 1.5%, ME 3.0%). (B) Reliability diagrams for the best model "
      "under SNP-cluster CV, uncalibrated and isotonic-calibrated, annotated with Brier score and "
      "ECE.")
    A("")
    A("**Figure 5. SHAP explanations and stability.** (A–C) Exact TreeExplainer SHAP values of the "
      "top 15 features (pooled over five SNP-cluster folds) for ciprofloxacin, ceftriaxone and "
      "gentamicin; points are isolates, coloured by feature presence; feature labels are coloured by "
      "classification (green, universal causal candidate; vermillion, cross-class hitchhiker; grey, "
      "other). (D) Stability metrics per antibiotic.")
    A("")
    A("**Figure 6. Failure modes and wet-lab targets.** (A) Very major (left) and major (right) "
      "errors of the explained model, split by whether the isolate carried a catalogued determinant "
      "for the antibiotic. (B) PPV vs cohort prevalence of PCR-amenable on-class acquired genes; "
      "bubble area is proportional to the fraction of resistant isolates carrying the gene; "
      "recommended targets are outlined and numbered.")
    A("")
    return "\n".join(L) + "\n"


def _has(pkg: str) -> bool:
    try:
        metadata.version(pkg)
        return True
    except metadata.PackageNotFoundError:
        return False


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest() -> str:
    raw = ROOT / "data/raw"
    sums = dict(reversed(l.split("  ", 1)) for l in (raw / "SHA256SUMS").read_text().split("\n") if l.strip())
    pkgs = ["numpy", "pandas", "polars", "pyarrow", "duckdb", "scipy", "scikit-learn", "xgboost-cpu",
            "lightgbm", "shap", "statsmodels", "matplotlib", "seaborn", "openpyxl", "pyyaml",
            "requests", "tqdm", "joblib"]
    L = ["# Reproducibility manifest", "",
         f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by "
         "`src/08_build_supplementary_and_draft.py`.", "",
         "## Data", "",
         f"- **Source:** NCBI Pathogen Detection, taxgroup `{CFG['organism_taxgroup']}`",
         f"- **Release:** `{STATE['pdg_release']}` (versioned directory "
         f"`https://ftp.ncbi.nlm.nih.gov/pathogen/Results/{CFG['organism_taxgroup']}/{STATE['pdg_release']}/`)",
         "", "| File | Size (bytes) | Downloaded (file mtime, UTC) | SHA-256 | Verified now |",
         "|---|---|---|---|---|"]
    for name, h in sorted(sums.items()):
        p = raw / name
        if p.is_file():
            ok = "yes" if sha256(p) == h else "**MISMATCH**"
            mt = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).strftime("%Y-%m-%d %H:%M")
            L.append(f"| `{name}` | {p.stat().st_size:,} | {mt} | `{h}` | {ok} |")
    L += ["", "## Computational environment", "",
          f"- Python {platform.python_version()} ({platform.python_implementation()}), "
          f"virtualenv `.venv/` built by `setup_env.sh` (uv-managed CPython)",
          f"- OS: {platform.system()} {platform.release()} ({platform.machine()})",
          "- Hardware used: CPU only (Intel i7-1185G7, 4 cores / 8 threads); "
          "`OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=6`, `n_jobs=6`",
          "- `libgomp.so.1` vendored into `.venv/lib` and preloaded via a `.pth` file "
          "(LightGBM dependency; no system package needed)",
          "", "| Package | Version |", "|---|---|"]
    for p in pkgs:
        if _has(p):
            L.append(f"| {p} | {metadata.version(p)} |")
    L += ["", "Full pin list: `config/requirements_frozen.txt`.", "",
          "## Determinism", "",
          f"- Global seed `{CFG['random_seed']}` (`config/config.yaml`), passed to every splitter, "
          "model, bootstrap and SHAP sub-sampler; bootstrap streams are seeded per population with "
          "`[seed, crc32(key)]`.",
          "- `PYTHONHASHSEED=42` is exported by `run_all.sh`.",
          "- LightGBM runs with `deterministic=True, force_row_wise=True`; XGBoost uses `hist`.",
          "", "## Configuration", "", "```yaml", (ROOT / "config/config.yaml").read_text().rstrip(),
          "```", "", "## Pipeline", "",
          "| Session | Script | Gate | Main outputs |", "|---|---|---|---|",
          "| 0 | `setup_env.sh` | `verify_session0.py` | `.venv/`, `config/requirements_frozen.txt` |",
          "| 1 | `00_download.py`, `01_data_audit.py` | `verify_session1.py` | `data/raw/`, `data/audit/` |",
          "| 2 | `02_qc_and_splits.py` | `verify_session2.py` | `data/processed/`, `data/splits/` |",
          "| 3 | `03_feature_engineering.py` | `verify_session3.py` | `data/processed/features/` |",
          "| 4 | `04_train_models.py` | `verify_session4.py` | `models/`, `results/tables/all_predictions.parquet` |",
          "| 5 | `05_evaluation_and_stats.py` | `verify_session5.py` | `results/tables/*.csv` |",
          "| 6 | `06_shap_and_wetlab.py` | `verify_session6.py` | `results/shap/`, `results/wetlab/` |",
          "| 7 | `07_generate_figures.py`, `08_build_supplementary_and_draft.py` | `verify_session7.py` | "
          "`results/figures/`, `results/Supplementary_Tables.xlsx`, `manuscript/` |",
          "", "## Master script (`run_all.sh`)", "", "```bash",
          (ROOT / "run_all.sh").read_text().rstrip(), "```", ""]
    return "\n".join(L) + "\n"


def main() -> int:
    MAN.mkdir(exist_ok=True)
    d = load()
    xl = build_workbook(d)
    print(f"  wrote {xl.relative_to(ROOT)}")
    draft = build_draft(d)
    (MAN / "Methods_and_Results_Draft.md").write_text(draft)
    print(f"  wrote manuscript/Methods_and_Results_Draft.md ({len(draft.split()):,} words)")
    (ROOT / "REPRODUCIBILITY_MANIFEST.md").write_text(build_manifest())
    print("  wrote REPRODUCIBILITY_MANIFEST.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
