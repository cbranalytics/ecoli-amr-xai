# Leakage-aware explainable AMR prediction in *Escherichia coli*

Code for the study:

> **Phylogenetic leakage, feature representation, and clinical error rates in explainable
> machine-learning prediction of antimicrobial resistance in *Escherichia coli***
> Arif Ullah, Muhammad Imran, Javed Muhammad, Waqas Ahmad. *Manuscript under review.*

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
<!-- Replace XXXXXXX with the Zenodo DOI after the record is published. -->

The data and trained models are archived on Zenodo: **https://doi.org/10.5281/zenodo.XXXXXXX**

## What this repository does

This is a seeded, CPU-only pipeline that predicts resistant/susceptible phenotypes for five
antibiotics from AMRFinderPlus genotypes. The five antibiotics are ciprofloxacin, ceftriaxone,
gentamicin, trimethoprim-sulfamethoxazole and ampicillin. The 8,224 *E. coli* isolates come
from **NCBI Pathogen Detection release `PDG000000004.6484`**. The pipeline:

- compares four validation regimes: random 5-fold CV, SNP-cluster-grouped CV (StratifiedGroupKFold
  on PDS SNP cluster), a temporal holdout and a geographic/BioProject holdout, with zero-overlap
  assertions;
- uses three nested feature tiers: acquired genes only; acquired genes + chromosomal point
  mutations; + engineered features;
- runs a deterministic rule-based genotypic baseline and four ML models: L2 logistic
  regression, random forest, XGBoost and LightGBM, with isotonic or Platt calibration;
- reports ROC-AUC, PR-AUC, MCC, the FDA/CLSI categorical agreement, very major error and major
  error (CA / VME / ME) metrics, Brier score and ECE, with 1,000-resample bootstrap 95% CIs,
  DeLong and exact McNemar tests, and Benjamini–Hochberg FDR correction;
- computes exact TreeSHAP/LinearSHAP, measures explanation stability across folds and the external
  cohort (Jaccard/Spearman), separates drivers from co-resistance "hitchhikers" and audits
  discordant errors;
- ranks PCR-amenable acquired-gene markers *in silico* (computational only; no laboratory work).

## Repository layout

```
setup_env.sh                 build .venv (uv, python3.11/3.10 venv, or conda/mamba)
run_all.sh                   reproduce Sessions 0-7 end to end (supports --from N)
config/config.yaml           all analysis parameters (seed 42, thresholds, folds, bootstrap)
config/requirements_frozen.txt  exact package versions
PROJECT_STATE.json           pipeline state file read by every stage (do not delete)
REPRODUCIBILITY_MANIFEST.md  data release, SHA-256 checksums, software versions, seeds
src/
  00_download.py             parallel, resumable download of the pinned NCBI release
  01_data_audit.py           completeness and antibiotic feasibility audit
  02_qc_and_splits.py        cohort QC, phenotype harmonisation, 4 validation regimes
  03_feature_engineering.py  AMRFinderPlus parsing -> 3 feature tiers
  04_train_models.py         rule baseline + 4 models, nested group-CV tuning, calibration
  05_evaluation_and_stats.py metrics, bootstrap CIs, leakage inflation, DeLong/McNemar
  06_shap_and_wetlab.py      SHAP, stability, discordance audit, in silico PCR markers
  07_generate_figures.py     Figures 1-6 (PNG 600 dpi + PDF)
  08_build_supplementary_and_draft.py  Supplementary Tables S1-S8, manifest
  verify_session*.py         gate checks run after each stage
data/raw/SHA256SUMS          checksums of the NCBI input files (files themselves not included)
data/audit/                  feasibility and completeness audit outputs
results/figures/             Figures 1-6
results/tables/, results/shap/, results/wetlab/   summary result tables (CSV/JSON)
results/Supplementary_Tables.xlsx                 Supplementary Tables S1-S8
```

Prediction-level outputs, processed feature matrices, split assignments, per-fold SHAP arrays and
trained models are too large for git; they are in the Zenodo archive.

## Requirements

- Linux or WSL2 (tested on Ubuntu under WSL2, kernel 6.18), x86-64, CPU only
- ~2 GB free disk (raw NCBI files ~600 MB, virtualenv ~1.1 GB), 8 GB RAM recommended
- One of: `uv` (preferred), Python 3.11/3.10 with `venv`, or `conda`/`mamba`
- LightGBM needs `libgomp.so.1` (`sudo apt install libgomp1`); `setup_env.sh` can also copy it
  from an existing conda/mamba installation

## Reproduce

```bash
bash setup_env.sh          # creates .venv and installs pinned packages
bash run_all.sh            # downloads PDG000000004.6484, then Sessions 1-7 with gate checks
bash run_all.sh --from 4   # resume from a given session
```

Expected wall time on a 4-core / 8-thread laptop: about 25 min to download (NCBI throttles), about
45 min of model training (Session 4), and a few minutes for everything else. Every stage ends with a
`verify_session*.py` gate, and a failed gate stops the run. Downloads are checked against
`data/raw/SHA256SUMS`.

All randomness is seeded (`random_seed: 42`; `PYTHONHASHSEED=42`; LightGBM `deterministic=True`).

## Mapping to the manuscript

| Manuscript item | Source file |
|---|---|
| Figure 1–6 | `results/figures/fig1_…` – `fig6_…` (`.png`, `.pdf`) |
| Table 1 (cohort & splits) | `results/tables/cohort_flow_diagram_counts.csv`, `split_selection_log.csv`, `split_diagnostics.csv` |
| Table 2 (leakage inflation) | `results/tables/leakage_inflation_table.csv`, `master_performance_table.csv` |
| Table 3 (models vs rule baseline) | `results/tables/master_performance_table.csv` |
| Table 4 (SHAP drivers vs hitchhikers) | `results/shap/shap_stability_summary.csv` |
| Supplementary Tables S1–S8 | `results/Supplementary_Tables.xlsx` |

## Data source and licence

Input data are public: NCBI Pathogen Detection, *Escherichia coli*/*Shigella* taxgroup, release
`PDG000000004.6484`:
<https://ftp.ncbi.nlm.nih.gov/pathogen/Results/Escherichia_coli_Shigella/PDG000000004.6484/>.

Code: MIT licence (`LICENSE`). Derived data, figures and models (Zenodo): CC BY 4.0.

## Citation

If you use this code, please cite the article (when published) and the Zenodo archive; see
`CITATION.cff`.

## Contact

Arif Ullah, Department of Microbiology, The University of Haripur, Pakistan
(arif.ullah@uoh.edu.pk).
