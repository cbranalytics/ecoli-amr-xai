"""Session 0 completion gate.

Checks directories, Python version, package imports, config.yaml and
PROJECT_STATE.json. On success it marks session 0 complete in
PROJECT_STATE.json and prints the gate line last.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

DIRS = [
    "config", "data/raw", "data/processed", "data/splits", "data/audit", "src",
    "models", "results/tables", "results/figures", "results/shap",
    "results/wetlab", "logs", "manuscript",
]
EXPECTED_CONFIG = {
    "random_seed": 42,
    "n_jobs": 6,
    "organism_taxgroup": "Escherichia_coli_Shigella",
    "min_isolates_per_drug": 1500,
    "min_minority_class_count": 250,
    "target_drugs_priority": [
        "ciprofloxacin", "ceftriaxone", "cefotaxime", "gentamicin",
        "trimethoprim-sulfamethoxazole", "ampicillin", "meropenem",
    ],
    "intermediate_policy": "exclude_primary_sensitivity_secondary",
    "temporal_cutoff_year": 2023,
    "cv_folds": 5,
    "bootstrap_iterations": 1000,
}
STATE_KEYS = {"project", "seed", "env_path", "completed_sessions", "gates",
              "artifacts", "selected_drugs"}


def main() -> int:
    errors = []

    missing = [d for d in DIRS if not (ROOT / d).is_dir()]
    if missing:
        errors.append(f"missing directories: {missing}")
    print(f"[dirs]    {len(DIRS) - len(missing)}/{len(DIRS)} present")

    if sys.version_info[:2] not in {(3, 10), (3, 11)}:
        errors.append(f"Python {sys.version_info[0]}.{sys.version_info[1]} (need 3.10/3.11)")
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        errors.append(f"not running inside {ROOT / '.venv'} (sys.prefix={sys.prefix})")
    print(f"[python]  {sys.version.split()[0]} prefix={sys.prefix}")

    print("[imports]")
    import smoke_test
    fails = smoke_test.run()
    errors += [f"import {f}" for f in fails]

    import yaml
    cfg = yaml.safe_load((ROOT / "config/config.yaml").read_text())
    bad = {k: cfg.get(k) for k, v in EXPECTED_CONFIG.items() if cfg.get(k) != v}
    if bad:
        errors.append(f"config.yaml mismatches: {bad}")
    print(f"[config]  {len(EXPECTED_CONFIG) - len(bad)}/{len(EXPECTED_CONFIG)} keys correct")

    state_path = ROOT / "PROJECT_STATE.json"
    state = json.loads(state_path.read_text())
    if not STATE_KEYS <= state.keys() or state.get("seed") != 42 \
            or state.get("project") != "Ecoli_AMR_XAI":
        errors.append("PROJECT_STATE.json malformed")
    print("[state]   PROJECT_STATE.json parsed")

    if not (ROOT / "config/requirements_frozen.txt").is_file():
        errors.append("config/requirements_frozen.txt missing")

    if errors:
        print("\nGATE FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1

    state["gates"]["session_0_env_passed"] = True
    if 0 not in state["completed_sessions"]:
        state["completed_sessions"].append(0)
    state_path.write_text(json.dumps(state, indent=2) + "\n")
    print("SESSION 0 COMPLETE — GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
