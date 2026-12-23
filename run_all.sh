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
