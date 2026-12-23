"""Session 3: genomic feature tiers from NCBI AMRFinderPlus genotypes.

Token syntax in AMR_genotypes (comma-separated):
  gene                      complete/exact call (no suffix)
  gene=PARTIAL | =PARTIAL_END_OF_CONTIG | =HMM
  gene_X123Y=POINT          point mutation (also promoter, frameshift, stop)
  gene=MISTRANSLATION / =INTERNAL_STOP   excluded from positive calls (logged)

Feature types
  POINT_MUTATION       any =POINT token
  ACQUIRED_GENE        non-point AMRFinderPlus *core* element (plus mcr-*)
  STRESS_OR_VIRULENCE  non-point element seen only in the *plus* scope
                       (intrinsic blaEC, efflux acrF/mdtM/emrD, qseB/C, ...).
                       Catalogued but not used in any tier.

Tiers (one CSR matrix per drug; rows == rows of data/splits/<drug>_splits.parquet)
  tier1_acquired_only       binary ACQUIRED_GENE
  tier2_acquired_plus_point binary ACQUIRED_GENE + POINT_MUTATION
  tier3_full_engineered     tier2 + per-isolate derived features (counts, family flags)

Leakage safety: only columns that are all-zero within a drug's cohort are
dropped. Frequency/variance filtering is left to the training folds (Session 4).
Every derived feature is a function of the isolate's own genotype only.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data/processed"
FEAT = PROC / "features"
TABLES = ROOT / "results/tables"
STATE = json.loads((ROOT / "PROJECT_STATE.json").read_text())
DRUGS = STATE["selected_drugs"]
TIERS = ["tier1_acquired_only", "tier2_acquired_plus_point", "tier3_full_engineered"]

EXCLUDED_QUALITY = {"MISTRANSLATION", "INTERNAL_STOP"}
QUALITY_MAP = {"": "COMPLETE", "PARTIAL": "PARTIAL",
               "PARTIAL_END_OF_CONTIG": "PARTIAL_END_OF_CONTIG", "HMM": "HMM"}

# ---- curated drug-class mapping -------------------------------------------
# Point mutations: gene prefix -> class
POINT_CLASS = [
    (r"^(gyrA|gyrB|parC|parE)_", "quinolone"),
    (r"^(ampC|blaTEMp|ftsI|ompC|ompF)_", "beta-lactam"),
    (r"^(marR|acrR|soxR|soxS|acrB|ramR|envR)_", "efflux/porin (multidrug)"),
    (r"^(pmrA|pmrB|mgrB|phoP|phoQ|eptA)_", "colistin"),
    (r"^(uhpT|uhpA|glpT|cyaA|ptsI|murA)_", "fosfomycin"),
    (r"^(nfsA|nfsB|ribE)_", "nitrofuran"),
    (r"^cirA_", "cefiderocol/siderophore"),
    (r"^rpoB_", "rifamycin"),
    (r"^folP_", "sulfonamide"),
    (r"^(16S|rrs|rrsB|rrsC|rrsH)_", "aminoglycoside"),
    (r"^(23S|rrl|rplD|rplV)_", "macrolide"),
    (r"^(fusA)_", "fusidic acid"),
    (r"^rpsL_", "aminoglycoside"),
    (r"^basR_", "colistin"),
    (r"^fabI_", "efflux/biocide"),
]
GENE_CLASS = [
    (r"^bla(KPC|NDM|VIM|IMP|OXA-48|OXA-181|OXA-232|OXA-244|GES-5)", "beta-lactam (carbapenemase)"),
    (r"^bla(CTX-M|SHV|TEM|PER|VEB|GES)", "beta-lactam (ESBL/broad-spectrum)"),
    (r"^bla(CMY|DHA|ACT|FOX|MOX|ACC|LAT)", "beta-lactam (plasmid AmpC)"),
    (r"^bla", "beta-lactam"),
    (r"^aac\(6'\)-Ib-cr", "aminoglycoside+quinolone"),
    (r"^(aac|aad|aph|ant|str[AB]|rmt|arm|npm)", "aminoglycoside"),
    (r"^(qnr|qep|oqx)", "quinolone"),
    (r"^dfr", "trimethoprim"),
    (r"^sul", "sulfonamide"),
    (r"^tet", "tetracycline"),
    (r"^(cat|cml|floR|fexA)", "phenicol"),
    (r"^(mph|mrx|erm|mef|msr|ere|lnu|estT)", "macrolide/lincosamide"),
    (r"^gar", "aminoglycoside"),
    (r"^cfr", "phenicol"),
    (r"^mcr", "colistin"),
    (r"^fos", "fosfomycin"),
    (r"^arr", "rifamycin"),
    (r"^(ble)", "bleomycin"),
    (r"^sat", "streptothricin"),
    (r"^(qac|emr|mdt|acr|mdf|oqx|tol|ade|sit|rdmC|qse)", "efflux/biocide"),
]

# Tier 3 gene-family indicators (applied to ACQUIRED_GENE names) and point groups.
FAMILY_FLAGS = {
    "any_blaCTX-M": r"^blaCTX-M", "any_blaTEM": r"^blaTEM", "any_blaSHV": r"^blaSHV",
    "any_blaOXA": r"^blaOXA", "any_blaCMY": r"^blaCMY",
    "any_carbapenemase": r"^bla(?:KPC|NDM|VIM|IMP|OXA-48|OXA-181|OXA-232|OXA-244)",
    "any_qnr": r"^qnr", "any_aac6Ib-cr": r"^aac\(6'\)-Ib-cr",
    "any_dfrA": r"^dfrA", "any_sul": r"^sul", "any_aac3": r"^aac\(3\)",
    "any_aph": r"^aph", "any_aadA": r"^aadA", "any_tet": r"^tet", "any_mcr": r"^mcr",
}
QRDR = r"^(?:gyrA|gyrB|parC|parE)_"
EFFLUX_PORIN = r"^(?:marR|acrR|soxR|soxS|acrB|ramR|envR|ompC|ompF)_"
AMPC_PROMOTER = r"^ampC_[A-Z]-\d+[A-Z]"


def drug_class(name: str, ftype: str) -> str:
    for pat, cls in (POINT_CLASS if ftype == "POINT_MUTATION" else GENE_CLASS):
        if re.search(pat, name):
            return cls
    return "other"


def parse_tokens(raw: str | None) -> list[tuple[str, str, str]]:
    """Return [(feature_name, suffix, raw_token)] for a genotype string."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)) or raw == "":
        return []
    out = []
    for tok in raw.split(","):
        tok = tok.strip().strip('"')
        if not tok:
            continue
        name, _, suffix = tok.partition("=")
        out.append((name.strip(), suffix.strip().upper(), tok))
    return out


def build_genotype_long() -> tuple[pd.DataFrame, dict]:
    prim = pd.read_parquet(PROC / "modeling_primary.parquet")
    sens = pd.read_parquet(PROC / "modeling_sensitivity_I_as_R.parquet")
    iso = (pd.concat([prim, sens])[["biosample_acc", "amr_genotypes_raw", "amr_genotypes_core_raw"]]
             .drop_duplicates("biosample_acc"))
    if not iso.biosample_acc.is_unique:
        raise RuntimeError("genotype strings differ for one biosample across cohorts")

    # Core scope = any element name that ever appears in AMR_genotypes_core.
    core_names = {n for raw in iso.amr_genotypes_core_raw.dropna() for n, _, _ in parse_tokens(raw)}

    rows, qual = [], Counter()
    for bs, raw in zip(iso.biosample_acc, iso.amr_genotypes_raw):
        for name, suffix, tok in parse_tokens(raw):
            if suffix in EXCLUDED_QUALITY:
                qual[f"excluded_{suffix}"] += 1
                continue
            if suffix == "POINT":
                ftype, quality = "POINT_MUTATION", "EXACT"
            else:
                if suffix not in QUALITY_MAP:
                    qual[f"excluded_unknown_suffix_{suffix}"] += 1
                    continue
                quality = QUALITY_MAP[suffix]
                ftype = ("ACQUIRED_GENE" if name in core_names or name.startswith("mcr")
                         else "STRESS_OR_VIRULENCE")
            qual[f"kept_{ftype}_{quality}"] += 1
            rows.append((bs, name, ftype, quality))
    g = pd.DataFrame(rows, columns=["biosample_acc", "feature", "feature_type", "call_quality"])
    # A gene may be called twice (e.g. complete + partial copy): keep best quality.
    rank = {"COMPLETE": 0, "EXACT": 0, "PARTIAL": 1, "PARTIAL_END_OF_CONTIG": 2, "HMM": 3}
    g["_r"] = g.call_quality.map(rank)
    n_before = len(g)
    g = g.sort_values("_r").drop_duplicates(["biosample_acc", "feature"]).drop(columns="_r")
    qual["collapsed_duplicate_calls"] = n_before - len(g)
    qual["n_biosamples"] = int(iso.biosample_acc.nunique())
    qual["n_biosamples_no_retained_tokens"] = int(
        iso.biosample_acc.nunique() - g.biosample_acc.nunique())
    return g.sort_values(["biosample_acc", "feature"]).reset_index(drop=True), dict(qual)


def derived_features(g: pd.DataFrame, biosamples: pd.Index) -> pd.DataFrame:
    """Per-isolate summary features computed from that isolate's genotype only."""
    acq = g[g.feature_type == "ACQUIRED_GENE"]
    pt = g[g.feature_type == "POINT_MUTATION"]
    d = pd.DataFrame(index=biosamples)
    d["n_acquired_genes"] = acq.groupby("biosample_acc").size()
    d["n_point_mutations"] = pt.groupby("biosample_acc").size()
    d["n_betalactamase_genes"] = acq[acq.feature.str.startswith("bla")].groupby("biosample_acc").size()
    d["n_qrdr_mutations"] = pt[pt.feature.str.contains(QRDR)].groupby("biosample_acc").size()
    d["n_drug_classes_acquired"] = (acq.assign(c=acq.feature.map(lambda f: drug_class(f, "ACQUIRED_GENE")))
                                       .groupby("biosample_acc").c.nunique())
    d["efflux_porin_mutation_flag"] = pt[pt.feature.str.contains(EFFLUX_PORIN)].groupby("biosample_acc").size()
    d["ampC_promoter_mutation_flag"] = pt[pt.feature.str.contains(AMPC_PROMOTER)].groupby("biosample_acc").size()
    for flag, pat in FAMILY_FLAGS.items():
        d[flag] = acq[acq.feature.str.contains(pat)].groupby("biosample_acc").size()
    d = d.fillna(0)
    for c in d.columns:
        if c.endswith("_flag") or c.startswith("any_"):
            d[c] = (d[c] > 0).astype(float)
    return d.astype(np.float32)


def binary_matrix(g: pd.DataFrame, biosamples: pd.Index, types: set) -> tuple[sp.csr_matrix, list]:
    x = g[g.feature_type.isin(types) & g.biosample_acc.isin(biosamples)]
    cols = sorted(x.feature.unique())
    ci = {c: i for i, c in enumerate(cols)}
    ri = pd.Series(np.arange(len(biosamples)), index=biosamples)
    m = sp.csr_matrix((np.ones(len(x), dtype=np.float32),
                       (ri[x.biosample_acc].to_numpy(), x.feature.map(ci).to_numpy())),
                      shape=(len(biosamples), len(cols)), dtype=np.float32)
    m.sum_duplicates()
    m.data[:] = 1.0
    return m, cols


def main() -> int:
    FEAT.mkdir(parents=True, exist_ok=True)
    g, qual = build_genotype_long()
    g.to_parquet(FEAT / "genotype_long.parquet", index=False)
    print("token QC:", json.dumps(qual, indent=1))

    prim = pd.read_parquet(PROC / "modeling_primary.parquet")
    catalog_rows, summary, manifest = [], [], {}
    for d in DRUGS:
        spl = pd.read_parquet(ROOT / "data/splits" / f"{d}_splits.parquet", columns=["biosample_acc", "y"])
        bs = pd.Index(spl.biosample_acc)
        if not bs.is_unique:
            raise RuntimeError(f"{d}: duplicate biosamples in splits")
        missing = set(bs) - set(prim.loc[prim.antibiotic == d, "biosample_acc"])
        if missing:
            raise RuntimeError(f"{d}: {len(missing)} split isolates missing from primary cohort")

        t1, c1 = binary_matrix(g, bs, {"ACQUIRED_GENE"})
        t2, c2 = binary_matrix(g, bs, {"ACQUIRED_GENE", "POINT_MUTATION"})
        der = derived_features(g, bs)
        t3 = sp.hstack([t2, sp.csr_matrix(der.to_numpy())], format="csr", dtype=np.float32)
        c3 = c2 + [f"DERIVED::{c}" for c in der.columns]

        manifest[d] = {}
        for tier, m, cols in zip(TIERS, (t1, t2, t3), (c1, c2, c3)):
            nz = np.asarray((m != 0).sum(axis=0)).ravel()
            keep = nz > 0  # drop only exact-zero columns (fold-safe)
            m, cols = m[:, keep].tocsr(), [c for c, k in zip(cols, keep) if k]
            m.eliminate_zeros()
            path = FEAT / f"{d}__{tier}.npz"
            sp.save_npz(path, m, compressed=True)
            (FEAT / f"{d}__{tier}.columns.json").write_text(json.dumps(cols))
            manifest[d][tier] = {"matrix": str(path.relative_to(ROOT)),
                                 "columns": str((FEAT / f"{d}__{tier}.columns.json").relative_to(ROOT)),
                                 "shape": list(m.shape)}
            types = Counter("DERIVED" if c.startswith("DERIVED::")
                            else g.loc[g.feature == c, "feature_type"].iat[0] for c in cols)
            colnnz = np.asarray((m != 0).sum(axis=0)).ravel()
            summary.append({
                "antibiotic": d, "tier": tier, "n_isolates": m.shape[0], "n_features": m.shape[1],
                "n_acquired_gene": types.get("ACQUIRED_GENE", 0),
                "n_point_mutation": types.get("POINT_MUTATION", 0),
                "n_derived": types.get("DERIVED", 0),
                "n_features_count_ge5": int((colnnz >= 5).sum()),
                "n_singleton_features": int((colnnz == 1).sum()),
                "density": round(m.nnz / max(1, m.shape[0] * m.shape[1]), 5),
                "median_features_per_isolate": float(np.median(np.diff(m.indptr))),
                "isolates_with_zero_features": int((np.diff(m.indptr) == 0).sum()),
            })

        # Per-drug prevalence for the catalog (tier-2 features).
        prev = pd.Series(np.asarray(t2.sum(axis=0)).ravel(), index=c2)
        for f, n in prev.items():
            catalog_rows.append({"feature": f, "antibiotic": d, "n_isolates": int(n),
                                 "prevalence": n / t2.shape[0]})

    # ---- feature catalog -----------------------------------------------------
    allf = (g.groupby(["feature", "feature_type"])
              .agg(n_isolates_total=("biosample_acc", "nunique"),
                   n_complete=("call_quality", lambda s: int(s.isin(["COMPLETE", "EXACT"]).sum())),
                   n_partial=("call_quality", lambda s: int(s.str.startswith("PARTIAL").sum())),
                   n_hmm=("call_quality", lambda s: int((s == "HMM").sum())))
              .reset_index())
    n_bs = g.biosample_acc.nunique() + qual["n_biosamples_no_retained_tokens"]
    allf["prevalence_total"] = allf.n_isolates_total / n_bs
    allf["gene"] = allf.feature.str.split("_").str[0].where(allf.feature_type == "POINT_MUTATION", allf.feature)
    allf["antibiotic_class"] = [drug_class(f, t) for f, t in zip(allf.feature, allf.feature_type)]
    allf["pcr_detectable_presence_absence"] = allf.feature_type != "POINT_MUTATION"
    allf["used_in_tiers"] = allf.feature_type.map(
        {"ACQUIRED_GENE": "tier1,tier2,tier3", "POINT_MUTATION": "tier2,tier3",
         "STRESS_OR_VIRULENCE": "none"})
    per = pd.DataFrame(catalog_rows).pivot(index="feature", columns="antibiotic", values="prevalence")
    per.columns = [f"prevalence_{c}" for c in per.columns]
    cat = allf.merge(per, left_on="feature", right_index=True, how="left")
    der_rows = pd.DataFrame({
        "feature": [f"DERIVED::{c}" for c in derived_features(g.iloc[:0], pd.Index([])).columns],
        "feature_type": "DERIVED", "antibiotic_class": "summary",
        "pcr_detectable_presence_absence": False, "used_in_tiers": "tier3"})
    cat = pd.concat([cat.sort_values(["feature_type", "n_isolates_total"], ascending=[True, False]),
                     der_rows], ignore_index=True)
    cat.to_csv(FEAT / "feature_catalog.csv", index=False)
    cat.to_json(FEAT / "feature_catalog.json", orient="records", indent=1)

    TABLES.mkdir(parents=True, exist_ok=True)
    summ = pd.DataFrame(summary)
    summ.to_csv(TABLES / "feature_tier_summary.csv", index=False)
    (FEAT / "feature_manifest.json").write_text(json.dumps(
        {"tiers": TIERS, "matrices": manifest, "token_qc": qual,
         "row_order": "identical to data/splits/<drug>_splits.parquet"}, indent=2))
    print(summ.to_string(index=False))
    print(cat.feature_type.value_counts().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
