"""Session 0 smoke test: import every required package and report its version."""
import importlib
import sys

# (import name, distribution label)
PACKAGES = [
    ("duckdb", "duckdb"), ("polars", "polars"), ("pandas", "pandas"),
    ("numpy", "numpy"), ("scipy", "scipy"), ("sklearn", "scikit-learn"),
    ("xgboost", "xgboost"), ("lightgbm", "lightgbm"), ("shap", "shap"),
    ("statsmodels", "statsmodels"), ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"), ("openpyxl", "openpyxl"), ("pyarrow", "pyarrow"),
    ("yaml", "pyyaml"), ("requests", "requests"), ("tqdm", "tqdm"),
]


def run() -> list[str]:
    """Import each package; return a list of failure messages (empty = all OK)."""
    import matplotlib
    matplotlib.use("Agg")  # headless backend for WSL
    failures = []
    for mod, label in PACKAGES:
        try:
            m = importlib.import_module(mod)
            print(f"  OK   {label:<14} {getattr(m, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001
            failures.append(f"{label}: {type(e).__name__}: {e}")
            print(f"  FAIL {label:<14} {type(e).__name__}: {e}")
    return failures


if __name__ == "__main__":
    print(f"Python {sys.version.split()[0]} at {sys.executable}")
    fails = run()
    if fails:
        print(f"SMOKE TEST FAILED ({len(fails)} packages)")
        sys.exit(1)
    print(f"SMOKE TEST PASSED ({len(PACKAGES)} packages)")
