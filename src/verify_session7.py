"""Session 7 gate: figures, supplementary workbook, manuscript draft, manifest; mark pipeline complete."""
import json
import re
import sys
from pathlib import Path

from openpyxl import load_workbook
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SP = ROOT / "PROJECT_STATE.json"
STATE = json.loads(SP.read_text())
FIG = ROOT / "results/figures"
FIGS = ["fig1_cohort_and_study_design", "fig2_leakage_inflation_benchmark",
        "fig3_feature_ablation_and_baselines", "fig4_clinical_errors_and_calibration",
        "fig5_shap_summary_and_stability", "fig6_discordance_and_wetlab_targets"]
SHEETS = ["S1_Cohort_Flow", "S2_Drug_Feasibility", "S3_Split_Diagnostics", "S4_Master_Metrics",
          "S5_Leakage_Inflation", "S6_Statistical_Tests", "S7_SHAP_Stability", "S8_WetLab_PCR_Targets"]
DRAFT = ROOT / "manuscript/Methods_and_Results_Draft.md"
MANIFEST = ROOT / "REPRODUCIBILITY_MANIFEST.md"
# Tokens that betray a missing value leaking into prose.
BAD = re.compile(r"\b(?:NaN|nan|None|NaT|<NA>|inf|-inf)\b")


def main() -> int:
    errs = []
    for f in FIGS:
        png, pdf = FIG / f"{f}.png", FIG / f"{f}.pdf"
        if not png.is_file() or not pdf.is_file():
            errs.append(f"{f}: missing png or pdf")
            continue
        with Image.open(png) as im:
            dpi = im.info.get("dpi", (0, 0))
            w, h = im.size
        if min(dpi) <= 300:
            errs.append(f"{f}.png: {dpi} dpi (need >300)")
        if pdf.read_bytes()[:5] != b"%PDF-" or pdf.stat().st_size < 10_000:
            errs.append(f"{f}.pdf: not a valid PDF")
        print(f"  {f:<42} png {w}x{h} @ {round(dpi[0])} dpi; pdf {pdf.stat().st_size / 1024:,.0f} KB")

    xl = ROOT / "results/Supplementary_Tables.xlsx"
    try:
        wb = load_workbook(xl, read_only=True)
        for s in SHEETS:
            if s not in wb.sheetnames:
                errs.append(f"workbook: missing sheet {s}")
            elif wb[s].max_row < 4:
                errs.append(f"workbook: {s} has no data rows")
        print(f"  Supplementary_Tables.xlsx opened: {len(wb.sheetnames)} sheets "
              f"({', '.join(f'{s}={wb[s].max_row - 3}' for s in SHEETS if s in wb.sheetnames)})")
        wb.close()
    except Exception as e:  # noqa: BLE001
        errs.append(f"workbook failed to open: {e}")

    text = DRAFT.read_text() if DRAFT.is_file() else ""
    if not text:
        errs.append("manuscript draft missing")
    for h in ("## Methods", "## Results", "## Figure legends", "TRIPOD-AI"):
        if h not in text:
            errs.append(f"draft: missing '{h}'")
    hits = BAD.findall(text)
    if hits:
        errs.append(f"draft: missing-value tokens present {sorted(set(hits))}")
    n_ph = text.count("[TO BE COMPLETED AFTER WET-LAB PHASE]")
    if n_ph == 0:
        errs.append("draft: no wet-lab placeholders")
    n_num = len(re.findall(r"\d+\.\d+", text))
    print(f"  manuscript draft: {len(text.split()):,} words, {n_num} decimal numbers, "
          f"{n_ph} wet-lab placeholders, 0 missing-value tokens" if not hits else "")

    man = MANIFEST.read_text() if MANIFEST.is_file() else ""
    if STATE["pdg_release"] not in man or "MISMATCH" in man or "run_all.sh" not in man:
        errs.append("manifest incomplete or checksum mismatch")
    if not (ROOT / "run_all.sh").is_file():
        errs.append("run_all.sh missing")

    if errs:
        print("GATE FAILED:\n  - " + "\n  - ".join(errs))
        return 1

    STATE["artifacts"].update({
        "figures": {f: [f"results/figures/{f}.png", f"results/figures/{f}.pdf"] for f in FIGS},
        "supplementary_tables": "results/Supplementary_Tables.xlsx",
        "manuscript_draft": "manuscript/Methods_and_Results_Draft.md",
        "reproducibility_manifest": "REPRODUCIBILITY_MANIFEST.md",
        "run_all": "run_all.sh",
    })
    STATE["gates"]["session_7_figures_manuscript_passed"] = True
    if 7 not in STATE["completed_sessions"]:
        STATE["completed_sessions"].append(7)
    STATE["pipeline_complete"] = True
    STATE["pending_external"] = ["wet-lab PCR/AST validation of 40-50 local isolates "
                                 "(manuscript placeholders)"]
    SP.write_text(json.dumps(STATE, indent=2) + "\n")
    print("SESSION 7 COMPLETE — FULL COMPUTATIONAL PIPELINE FINISHED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
