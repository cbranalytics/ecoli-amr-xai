# Reproducibility manifest

Generated 2026-12-02 10:55 UTC by `src/08_build_supplementary_and_draft.py`.

## Data

- **Source:** NCBI Pathogen Detection, taxgroup `Escherichia_coli_Shigella`
- **Release:** `PDG000000004.6484` (versioned directory `https://ftp.ncbi.nlm.nih.gov/pathogen/Results/Escherichia_coli_Shigella/PDG000000004.6484/`)

| File | Size (bytes) | Downloaded (file mtime, UTC) | SHA-256 | Verified now |
|---|---|---|---|---|
| `PDG000000004.6484.amr.metadata.tsv` | 558,714,106 | 2026-12-01 19:37 | `f9b357e1ef5541e12a500c8cb05f1f0ad6bbd09e17f0eb29dfef8d82ff523f50` | yes |
| `PDG000000004.6484.final.descriptor.xml` | 372 | 2026-12-01 18:30 | `c29e65fe43b68512b9ce24e331546bc5fb921ff9f0b44825435d966e562c7121` | yes |
| `PDG000000004.6484.reference_target.all_isolates.tsv` | 21,064,697 | 2026-12-01 18:39 | `c36abd16395522003981ef81ad0c26600373791654c36a9a2e2b23adc03317e1` | yes |
| `PDG000000004.6484.reference_target.cluster_list.tsv` | 22,367,712 | 2026-12-01 18:48 | `d71ab63a279bb333d4e158e1561ccc318fe38010052b8cd063ca8af48b976666` | yes |
| `PDG000000004.6484.snps.descriptor.xml` | 433 | 2026-12-01 18:30 | `9647fa8c79d2cd432db859c033495a06cf930a0e36491371aa7e633d4a5eaa82` | yes |

## Computational environment

- Python 3.11.14 (CPython), virtualenv `.venv/` built by `setup_env.sh` (uv-managed CPython)
- OS: Linux 6.18.58.1-microsoft-standard-WSL2 (x86_64)
- Hardware used: CPU only (Intel i7-1185G7, 4 cores / 8 threads); `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=6`, `n_jobs=6`
- `libgomp.so.1` vendored into `.venv/lib` and preloaded via a `.pth` file (LightGBM dependency; no system package needed)

| Package | Version |
|---|---|
| numpy | 2.4.6 |
| pandas | 3.1.2 |
| polars | 2.2.0 |
| pyarrow | 26.0.1 |
| duckdb | 2.0.1 |
| scipy | 1.17.1 |
| scikit-learn | 1.9.1 |
| xgboost-cpu | 3.2.0 |
| lightgbm | 4.7.0 |
| shap | 0.51.0 |
| statsmodels | 0.15.0 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| openpyxl | 3.1.5 |
| pyyaml | 6.0.4 |
| requests | 2.34.2 |
| tqdm | 4.70.1 |
| joblib | 1.6.0 |

Full pin list: `config/requirements_frozen.txt`.

## Determinism

- Global seed `42` (`config/config.yaml`), passed to every splitter, model, bootstrap and SHAP sub-sampler; bootstrap streams are seeded per population with `[seed, crc32(key)]`.
- `PYTHONHASHSEED=42` is exported by `run_all.sh`.
- LightGBM runs with `deterministic=True, force_row_wise=True`; XGBoost uses `hist`.

## Configuration

```yaml
random_seed: 42
n_jobs: 6
organism_taxgroup: "Escherichia_coli_Shigella"
min_isolates_per_drug: 1500
min_minority_class_count: 250
target_drugs_priority:
  - "ciprofloxacin"
  - "ceftriaxone"
  - "cefotaxime"
  - "gentamicin"
  - "trimethoprim-sulfamethoxazole"
  - "ampicillin"
  - "meropenem"
intermediate_policy: "exclude_primary_sensitivity_secondary"
temporal_cutoff_year: 2023
cv_folds: 5
bootstrap_iterations: 1000
```

## Pipeline

| Session | Script | Gate | Main outputs |
|---|---|---|---|
| 0 | `setup_env.sh` | `verify_session0.py` | `.venv/`, `config/requirements_frozen.txt` |
| 1 | `00_download.py`, `01_data_audit.py` | `verify_session1.py` | `data/raw/`, `data/audit/` |
| 2 | `02_qc_and_splits.py` | `verify_session2.py` | `data/processed/`, `data/splits/` |
| 3 | `03_feature_engineering.py` | `verify_session3.py` | `data/processed/features/` |
| 4 | `04_train_models.py` | `verify_session4.py` | `models/`, `results/tables/all_predictions.parquet` |
| 5 | `05_evaluation_and_stats.py` | `verify_session5.py` | `results/tables/*.csv` |
| 6 | `06_shap_and_wetlab.py` | `verify_session6.py` | `results/shap/`, `results/wetlab/` |
| 7 | `07_generate_figures.py`, `08_build_supplementary_and_draft.py` | `verify_session7.py` | `results/figures/`, `results/Supplementary_Tables.xlsx`, `manuscript/` |

## Master script (`run_all.sh`)

```bash
#!/usr/bin/env bash
# Reproduce the full computational pipeline (Sessions 0-7) from a clean checkout.
#
#   bash run_all.sh            # everything, skipping downloads already present and verified
#   bash run_all.sh --from 4   # resume from session 4 (needs earlier outputs on disk)
#
# CPU-only. Expected wall time on a 4-core / 8-thread laptop: ~25 min download (NCBI throttles),
# ~45 min model training (Session 4), a few minutes for everything else.
set -euo pipefail
cd "$(dirname "$0")"

FROM=0
if [[ "${1:-}" == "--from" ]]; then FROM="${2:?session number}"; fi

export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
export PYTHONHASHSEED=42
PY=.venv/bin/python
RELEASE=PDG000000004.6484
BASE="https://ftp.ncbi.nlm.nih.gov/pathogen/Results/Escherichia_coli_Shigella/${RELEASE}"
mkdir -p logs data/raw

step() { echo; echo "=== $* ==="; }

# --- Session 0: environment ---------------------------------------------------------------
if (( FROM <= 0 )); then
  step "Session 0: environment"
  [[ -x "$PY" ]] || bash setup_env.sh
  "$PY" src/verify_session0.py | tee logs/session0_gate.log
fi

# --- Session 1: download (pinned release, checksum-verified) + feasibility audit ------------
if (( FROM <= 1 )); then
  step "Session 1: download ${RELEASE}"
  fetch() {  # url out parts
    if [[ -s "$2" ]] && grep -q "  $(basename "$2")\$" data/raw/SHA256SUMS 2>/dev/null \
        && (cd data/raw && grep "  $(basename "$2")\$" SHA256SUMS | sha256sum -c --status); then
      echo "  ok (cached) $(basename "$2")"
    else
      "$PY" src/00_download.py "$1" "$2" --parts "$3" --workers 8 | tee -a logs/session1_download.log
    fi
  }
  fetch "${BASE}/AMR/${RELEASE}.amr.metadata.tsv"                          "data/raw/${RELEASE}.amr.metadata.tsv" 24
  fetch "${BASE}/Clusters/${RELEASE}.reference_target.all_isolates.tsv"    "data/raw/${RELEASE}.reference_target.all_isolates.tsv" 8
  fetch "${BASE}/Clusters/${RELEASE}.reference_target.cluster_list.tsv"    "data/raw/${RELEASE}.reference_target.cluster_list.tsv" 8
  if [[ -f data/raw/SHA256SUMS ]]; then
    (cd data/raw && grep -E "amr\.metadata|reference_target" SHA256SUMS | sha256sum -c)
  fi
  step "Session 1: audit"
  "$PY" src/01_data_audit.py | tee logs/session1_audit.log
  "$PY" src/verify_session1.py | tee logs/session1_gate.log
fi

run() {  # session script gate log
  if (( FROM <= $1 )); then
    step "Session $1: $2"
    "$PY" "src/$2" | tee "logs/$4"
    "$PY" "src/$3" | tee "logs/session$1_gate.log"
  fi
}
run 2 02_qc_and_splits.py         verify_session2.py session2_qc_splits.log
run 3 03_feature_engineering.py   verify_session3.py session3_features.log
run 4 04_train_models.py          verify_session4.py session4_train.log
run 5 05_evaluation_and_stats.py  verify_session5.py session5_eval.log
run 6 06_shap_and_wetlab.py       verify_session6.py session6_shap.log

if (( FROM <= 7 )); then
  step "Session 7: figures, supplementary workbook, manuscript draft"
  "$PY" src/07_generate_figures.py | tee logs/session7_figures.log
  "$PY" src/08_build_supplementary_and_draft.py | tee logs/session7_build.log
  "$PY" src/verify_session7.py | tee logs/session7_gate.log
fi
echo; echo "Pipeline finished."
```

