#!/usr/bin/env bash
# Session 0: build ~/amr_ecoli_ml/.venv (Python 3.11/3.10), install packages,
# freeze versions, log system info, and run the completion gate.
#
# Needs ONE of the following already on the machine:
#   - uv       (preferred; fetches its own Python 3.11)
#   - python3.11 or python3.10 with the venv module
#   - mamba / conda
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
LOG="$ROOT/EXECUTION_LOG.md"
export PATH="$HOME/.local/bin:$PATH"

# xgboost-cpu: same `xgboost` module, without the CUDA/NCCL wheels.
PKGS=(duckdb polars pandas numpy scipy scikit-learn xgboost-cpu lightgbm shap
      statsmodels matplotlib seaborn openpyxl pyarrow pyyaml requests tqdm python-docx)
FIXES=()

# ---- 1. create the environment ------------------------------------------
if [[ -x .venv/bin/python ]]; then
  echo "Reusing existing .venv"
elif command -v uv >/dev/null; then
  uv python install 3.11
  uv venv --python 3.11 .venv
  FIXES+=("Env built with uv ($(uv --version)) using a uv-managed CPython 3.11.")
elif PY=$(command -v python3.11 || command -v python3.10); then
  "$PY" -m venv .venv
  FIXES+=("Env built with $PY -m venv.")
elif CONDA=$(command -v mamba || command -v conda); then
  "$CONDA" create -y -p "$ROOT/.venv" python=3.11 pip
  FIXES+=("Env built with $CONDA at prefix .venv.")
else
  echo "ERROR: need uv, python3.11/3.10, or conda/mamba. See EXECUTION_LOG.md." >&2
  exit 1
fi
PYV="$ROOT/.venv/bin/python"

# ---- 2. install packages (binary wheels fallback) -----------------------
if command -v uv >/dev/null; then
  PIP=(uv pip install --python "$PYV")
else
  "$PYV" -m pip install -q --upgrade pip
  PIP=("$PYV" -m pip install)
fi
if ! "${PIP[@]}" "${PKGS[@]}"; then
  echo "Normal install failed; retrying with --only-binary=:all:"
  "${PIP[@]}" --only-binary=:all: "${PKGS[@]}"
  FIXES+=("Initial install failed; succeeded with --only-binary=:all:.")
fi

# ---- 2b. OpenMP runtime for LightGBM -------------------------------------
# lightgbm's wheel links against the system libgomp.so.1 (apt: libgomp1).
# Without sudo, vendor a conda-forge copy into the venv and preload it.
if ! ldconfig -p | grep -q 'libgomp.so.1 '; then
  SITE=$("$PYV" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  if [[ ! -f "$ROOT/.venv/lib/libgomp.so.1" ]]; then
    SRC=$(ls -1 "$HOME"/{micromamba,miniforge3,mambaforge,miniconda3,anaconda3}/envs/*/lib/libgomp.so.1 \
                "$HOME"/{micromamba,miniforge3,mambaforge,miniconda3,anaconda3}/lib/libgomp.so.1 2>/dev/null | head -1 || true)
    if [[ -n "$SRC" ]]; then
      cp -L "$SRC" "$ROOT/.venv/lib/libgomp.so.1"
      FIXES+=("System libgomp.so.1 missing (no sudo for apt libgomp1); vendored $SRC into .venv/lib and preloaded via _preload_libgomp.pth.")
    else
      echo "ERROR: libgomp.so.1 not found. Run: sudo apt install libgomp1" >&2
      exit 1
    fi
  fi
  echo "import ctypes, os, sys; p = os.path.join(sys.prefix, 'lib', 'libgomp.so.1'); os.path.exists(p) and ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)" \
    > "$SITE/_preload_libgomp.pth"
fi

# ---- 3. freeze ----------------------------------------------------------
if command -v uv >/dev/null; then
  uv pip freeze --python "$PYV" > config/requirements_frozen.txt
else
  "$PYV" -m pip freeze > config/requirements_frozen.txt
fi

# ---- 4. smoke test -----------------------------------------------------
SMOKE=$("$PYV" src/smoke_test.py 2>&1) || { echo "$SMOKE"; exit 1; }
echo "$SMOKE"

# ---- 5. log ------------------------------------------------------------
{
  echo
  echo "## Session 0 — environment build — $(date -Iseconds)"
  echo
  echo "- OS: $(. /etc/os-release && echo "$PRETTY_NAME"), kernel $(uname -r)"
  echo "- venv Python: $("$PYV" --version 2>&1) ($PYV)"
  echo "- CPU: $(lscpu | sed -n 's/^Model name: *//p'), $(nproc) logical cores"
  echo "- RAM: $(free -h | awk '/^Mem:/{print $2" total, "$7" available"}')"
  echo "- Disk (~): $(df -h "$HOME" | awk 'NR==2{print $4" free of "$2}')"
  for f in "${FIXES[@]}"; do echo "- Note: $f"; done
  echo
  echo "### Smoke test"
  echo '```'
  echo "$SMOKE"
  echo '```'
  echo
  echo "### Installed packages (config/requirements_frozen.txt)"
  echo '```'
  cat config/requirements_frozen.txt
  echo '```'
} >> "$LOG"

# ---- 6. gate (must be the final output) ----------------------------------
GATE=$("$PYV" src/verify_session0.py 2>&1) && rc=0 || rc=$?
printf '\n### Gate\n```\n%s\n```\n' "$GATE" >> "$LOG"
echo "$GATE"
exit $rc
