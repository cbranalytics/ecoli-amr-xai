"""Session 1: feasibility audit of NCBI Pathogen Detection E. coli/Shigella data.

Inputs  (data/raw/): <PDG>.amr.metadata.tsv, <PDG>.reference_target.all_isolates.tsv
Outputs: data/processed/isolates_clean.parquet
         data/processed/ast_long.parquet
         data/audit/antibiotic_feasibility_summary.csv
         data/audit/geographic_temporal_summary.csv
         data/audit/country_summary.csv
         data/audit/audit_summary.json
         data/audit/feasibility_report.md

Phenotype handling
  * "ND" (not determined) and empty tokens are treated as missing.
  * One row per (biosample, antibiotic). If a biosample carries conflicting
    calls for the same drug (e.g. two assemblies), the pair is dropped and
    counted in `n_conflict_dropped`.
  * intermediate_policy = exclude_primary_sensitivity_secondary: the binary
    R-vs-S task excludes I/SDD; I counts are reported for the sensitivity
    analysis.
"""
import datetime as dt
import json
import re
import sys
from pathlib import Path

import duckdb
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
RAW, PROC, AUDIT = ROOT / "data/raw", ROOT / "data/processed", ROOT / "data/audit"
CFG = yaml.safe_load((ROOT / "config/config.yaml").read_text())

TEMPORAL_MIN = 100  # min minority-class isolates after the temporal cutoff
MUTATION_DRIVEN = {"ciprofloxacin"}  # gyrA/parC/parE QRDR point mutations dominate
SOUTH_ASIA = {"Pakistan", "India", "Bangladesh", "Nepal", "Sri Lanka", "Bhutan",
              "Maldives", "Afghanistan"}
# World Bank high-income economies (FY2025 list, sovereign states + territories
# that appear in NCBI geo_loc_name). Everything else with a valid country is
# flagged LMIC. Approximate: re-check against the current WB list before
# publication.
HIGH_INCOME = {
    "Andorra", "Antigua and Barbuda", "Aruba", "Australia", "Austria", "Bahamas",
    "Bahrain", "Barbados", "Belgium", "Bermuda", "British Virgin Islands",
    "Brunei", "Bulgaria", "Canada", "Cayman Islands", "Channel Islands", "Chile",
    "Croatia", "Curacao", "Cyprus", "Czechia", "Czech Republic", "Denmark",
    "Estonia", "Faroe Islands", "Finland", "France", "French Polynesia",
    "Germany", "Gibraltar", "Greece", "Greenland", "Guam", "Guyana", "Hong Kong",
    # French overseas departments are part of France (HIC)
    "Guadeloupe", "Martinique", "French Guiana", "Reunion", "Mayotte",
    "Hungary", "Iceland", "Ireland", "Isle of Man", "Israel", "Italy", "Japan",
    "Kuwait", "Latvia", "Liechtenstein", "Lithuania", "Luxembourg", "Macau",
    "Malta", "Monaco", "Nauru", "Netherlands", "New Caledonia", "New Zealand",
    "Northern Mariana Islands", "Norway", "Oman", "Panama", "Poland", "Portugal",
    "Puerto Rico", "Qatar", "Romania", "Russia", "San Marino", "Saudi Arabia",
    "Seychelles", "Singapore", "Sint Maarten", "Slovakia", "Slovenia",
    "South Korea", "Spain", "Saint Kitts and Nevis", "Sweden", "Switzerland",
    "Taiwan", "Trinidad and Tobago", "Turks and Caicos Islands",
    "United Arab Emirates", "United Kingdom", "UK", "Uruguay", "USA",
    "Virgin Islands",
}
MISSING_GEO = ("missing", "not collected", "not applicable", "not provided",
               "unknown", "na", "n/a", "null", "none", "restricted access",
               "not available", "")


def find_one(pattern: str) -> Path:
    hits = sorted(RAW.glob(pattern))
    if len(hits) != 1:
        sys.exit(f"expected exactly one {pattern} in {RAW}, found {hits}")
    return hits[0]


def main() -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    meta_path = find_one("PDG*.amr.metadata.tsv")
    clus_path = find_one("PDG*.reference_target.all_isolates.tsv")
    pdg = re.match(r"(PDG\d+\.\d+)", meta_path.name).group(1)
    max_year = dt.date.today().year
    print(f"PDG release: {pdg}")

    con = duckdb.connect()
    con.execute(f"SET threads={CFG['n_jobs']}; SET memory_limit='8GB';")

    # quote='' : NCBI writes lists like "a","b" that are not RFC-4180 quoted.
    con.execute(f"""
        CREATE TABLE raw AS
        SELECT * FROM read_csv('{meta_path}', delim='\t', header=true, quote='',
                               escape='', all_varchar=true, nullstr='NULL')""")
    con.execute(f"""
        CREATE TABLE clus AS
        SELECT target_acc, nullif(PDS_acc, 'NULL') AS pds_acc
        FROM read_csv('{clus_path}', delim='\t', header=true, all_varchar=true)""")
    n_raw = con.execute("SELECT count(*) FROM raw").fetchone()[0]
    print(f"rows in metadata: {n_raw:,}")

    missing_geo_sql = ", ".join(f"'{m}'" for m in MISSING_GEO)
    con.execute(f"""
        CREATE TABLE iso AS
        WITH b AS (
          SELECT r.target_acc,
                 r.biosample_acc,
                 nullif(r.asm_acc, '')                      AS assembly_acc,
                 r.bioproject_acc,
                 r.scientific_name,
                 r.epi_type,
                 r.host,
                 r.isolation_source,
                 r.geo_loc_name,
                 r.collection_date,
                 trim(split_part(r.geo_loc_name, ':', 1))    AS country_raw,
                 try_cast(regexp_extract(r.collection_date, '^(\\d{{4}})', 1) AS INT) AS yr,
                 nullif(trim(r.AST_phenotypes, '"'), '')     AS ast_raw,
                 nullif(trim(r.AMR_genotypes, '"'), '')      AS amr_genotypes_raw,
                 nullif(trim(r.AMR_genotypes_core, '"'), '') AS amr_genotypes_core_raw,
                 c.pds_acc
          FROM raw r LEFT JOIN clus c USING (target_acc))
        SELECT * EXCLUDE (country_raw, yr),
               CASE WHEN lower(country_raw) IN ({missing_geo_sql})
                    THEN NULL ELSE country_raw END            AS country,
               CASE WHEN yr BETWEEN 1900 AND {max_year} THEN yr END AS collection_year
        FROM b""")

    # AST tokens: "drug=R,drug2=S". Explode, drop ND/empty.
    con.execute("""
        CREATE TABLE ast_tok AS
        SELECT target_acc, biosample_acc,
               lower(trim(split_part(tok, '=', 1))) AS antibiotic,
               upper(trim(split_part(tok, '=', 2))) AS phenotype
        FROM (SELECT target_acc, biosample_acc, unnest(string_split(ast_raw, ',')) AS tok
              FROM iso WHERE ast_raw IS NOT NULL)""")
    tok_stats = con.execute("""
        SELECT count(*) AS n_tokens,
               count(*) FILTER (WHERE phenotype IN ('ND', '')) AS n_nd,
               count(DISTINCT biosample_acc) FILTER (WHERE phenotype NOT IN ('ND', ''))
                 AS n_biosamples_real_ast
        FROM ast_tok""").df().iloc[0].to_dict()
    pheno_vocab = con.execute("""
        SELECT phenotype, count(*) n FROM ast_tok GROUP BY 1 ORDER BY 2 DESC""").df()
    print("phenotype vocabulary:\n" + pheno_vocab.to_string(index=False))

    # One call per (biosample, antibiotic); drop conflicting calls.
    con.execute("""
        CREATE TABLE ast_bs AS
        SELECT biosample_acc, antibiotic,
               any_value(phenotype) AS phenotype,
               count(DISTINCT phenotype) AS n_distinct,
               min(target_acc) AS target_acc
        FROM ast_tok WHERE phenotype NOT IN ('ND', '')
        GROUP BY 1, 2""")
    n_conflict = con.execute(
        "SELECT count(*) FROM ast_bs WHERE n_distinct > 1").fetchone()[0]

    con.execute("""
        CREATE TABLE ast_long AS
        SELECT a.biosample_acc, i.assembly_acc, i.pds_acc, i.bioproject_acc,
               i.country, i.collection_year, i.epi_type,
               a.antibiotic, a.phenotype, i.amr_genotypes_raw,
               i.amr_genotypes_core_raw, a.target_acc, i.scientific_name,
               i.host, i.isolation_source
        FROM ast_bs a JOIN iso i USING (target_acc)
        WHERE a.n_distinct = 1
        ORDER BY a.antibiotic, a.biosample_acc""")
    con.execute(f"COPY ast_long TO '{PROC / 'ast_long.parquet'}' (FORMAT parquet, COMPRESSION zstd)")
    con.execute(f"COPY iso TO '{PROC / 'isolates_clean.parquet'}' (FORMAT parquet, COMPRESSION zstd)")

    # ---- isolate-level completeness -------------------------------------
    comp = con.execute("""
        SELECT count(*)                                         AS n_isolates,
               count(DISTINCT biosample_acc)                    AS n_biosamples,
               count(*) FILTER (WHERE ast_raw IS NOT NULL)      AS n_ast_nonnull,
               count(*) FILTER (WHERE amr_genotypes_raw IS NOT NULL) AS n_amr_genotypes,
               count(*) FILTER (WHERE pds_acc IS NOT NULL)      AS n_snp_cluster,
               count(DISTINCT pds_acc)                          AS n_unique_snp_clusters,
               count(*) FILTER (WHERE collection_year IS NOT NULL) AS n_valid_year,
               count(*) FILTER (WHERE country IS NOT NULL)      AS n_valid_country,
               count(DISTINCT country)                          AS n_countries
        FROM iso""").df().iloc[0].astype(int).to_dict()
    comp["n_ast_real_biosamples"] = int(tok_stats["n_biosamples_real_ast"])
    comp["n_ast_tokens_nd"] = int(tok_stats["n_nd"])
    comp["n_conflict_dropped"] = int(n_conflict)
    comp["n_ast_long_rows"] = con.execute("SELECT count(*) FROM ast_long").fetchone()[0]
    comp["n_ast_long_biosamples"] = con.execute(
        "SELECT count(DISTINCT biosample_acc) FROM ast_long").fetchone()[0]
    print(json.dumps(comp, indent=2))

    # ---- per-antibiotic feasibility --------------------------------------
    cutoff = CFG["temporal_cutoff_year"]
    sa = ", ".join(f"'{c}'" for c in SOUTH_ASIA)
    feas = con.execute(f"""
        SELECT antibiotic,
               count(*)                                         AS n_tested,
               count(*) FILTER (WHERE phenotype = 'R')          AS n_R,
               count(*) FILTER (WHERE phenotype = 'S')          AS n_S,
               count(*) FILTER (WHERE phenotype = 'I')          AS n_I,
               count(*) FILTER (WHERE phenotype NOT IN ('R','S','I')) AS n_other,
               count(DISTINCT pds_acc) FILTER (WHERE phenotype IN ('R','S')) AS n_snp_clusters,
               count(*) FILTER (WHERE phenotype IN ('R','S') AND pds_acc IS NULL) AS n_singletons,
               count(DISTINCT bioproject_acc) FILTER (WHERE phenotype IN ('R','S')) AS n_bioprojects,
               count(DISTINCT country) FILTER (WHERE phenotype IN ('R','S')) AS n_countries,
               count(*) FILTER (WHERE phenotype IN ('R','S') AND country IN ({sa})) AS n_south_asia,
               count(*) FILTER (WHERE phenotype IN ('R','S') AND country = 'Pakistan') AS n_pakistan,
               count(*) FILTER (WHERE phenotype IN ('R','S') AND collection_year IS NOT NULL
                                  AND collection_year <  {cutoff}) AS n_RS_pre_cutoff,
               count(*) FILTER (WHERE phenotype IN ('R','S') AND collection_year >= {cutoff}) AS n_RS_post_cutoff,
               count(*) FILTER (WHERE phenotype = 'R' AND collection_year >= {cutoff}) AS n_R_post_cutoff,
               count(*) FILTER (WHERE phenotype = 'S' AND collection_year >= {cutoff}) AS n_S_post_cutoff,
               count(*) FILTER (WHERE phenotype IN ('R','S') AND amr_genotypes_raw IS NOT NULL) AS n_RS_with_genotype
        FROM ast_long GROUP BY 1""").df()
    top_bp = con.execute("""
        SELECT antibiotic, max(n)::DOUBLE / sum(n) AS top_bioproject_share
        FROM (SELECT antibiotic, bioproject_acc, count(*) n FROM ast_long
              WHERE phenotype IN ('R','S') GROUP BY 1, 2) GROUP BY 1""").df()
    top_cty = con.execute("""
        SELECT antibiotic, arg_max(country, n) AS top_country,
               max(n)::DOUBLE / sum(n) AS top_country_share
        FROM (SELECT antibiotic, country, count(*) n FROM ast_long
              WHERE phenotype IN ('R','S') AND country IS NOT NULL GROUP BY 1, 2)
        GROUP BY 1""").df()
    feas = feas.merge(top_bp, on="antibiotic", how="left").merge(top_cty, on="antibiotic", how="left")
    feas["n_RS"] = feas.n_R + feas.n_S
    feas["minority_count"] = feas[["n_R", "n_S"]].min(axis=1)
    feas["prevalence_R"] = (feas.n_R / feas.n_RS).round(4)
    feas["minority_post_cutoff"] = feas[["n_R_post_cutoff", "n_S_post_cutoff"]].min(axis=1)
    feas["passes_min_isolates"] = feas.n_RS >= CFG["min_isolates_per_drug"]
    feas["passes_minority"] = feas.minority_count >= CFG["min_minority_class_count"]
    feas["eligible"] = feas.passes_min_isolates & feas.passes_minority
    prio = {d: i + 1 for i, d in enumerate(CFG["target_drugs_priority"])}
    feas["priority_rank"] = feas.antibiotic.map(prio)
    feas["mechanism_class"] = feas.antibiotic.map(
        lambda d: "mutation" if d in MUTATION_DRIVEN
        else ("acquired_gene" if d in prio else ""))

    # ---- drug selection ---------------------------------------------------
    elig = feas[feas.eligible & feas.priority_rank.notna()].sort_values("priority_rank")
    selected = list(elig.antibiotic[:6])
    has_mut = any(d in MUTATION_DRIVEN for d in selected)
    has_acq = any(d not in MUTATION_DRIVEN for d in selected)
    feas["selected"] = feas.antibiotic.isin(selected)
    feas = feas.sort_values(["selected", "priority_rank", "n_RS"],
                            ascending=[False, True, False], na_position="last")
    feas.to_csv(AUDIT / "antibiotic_feasibility_summary.csv", index=False)
    print(feas[["antibiotic", "n_R", "n_S", "n_I", "n_snp_clusters", "eligible",
                "selected"]].head(25).to_string(index=False))

    # ---- geography / time -------------------------------------------------
    sel_sql = ", ".join(f"'{d}'" for d in selected) or "''"
    geo = con.execute(f"""
        WITH tot AS (SELECT country, collection_year, count(*) AS n_isolates_total
                     FROM iso GROUP BY 1, 2),
             ast AS (SELECT country, collection_year,
                            count(DISTINCT biosample_acc) AS n_biosamples_with_ast,
                            count(DISTINCT biosample_acc) FILTER (
                              WHERE antibiotic IN ({sel_sql}) AND phenotype IN ('R','S'))
                              AS n_biosamples_selected_drugs
                     FROM ast_long GROUP BY 1, 2)
        SELECT coalesce(t.country, '(missing)') AS country,
               t.collection_year, t.n_isolates_total,
               coalesce(a.n_biosamples_with_ast, 0) AS n_biosamples_with_ast,
               coalesce(a.n_biosamples_selected_drugs, 0) AS n_biosamples_selected_drugs
        FROM tot t LEFT JOIN ast a
          ON t.country IS NOT DISTINCT FROM a.country
         AND t.collection_year IS NOT DISTINCT FROM a.collection_year
        ORDER BY country, collection_year""").df()

    def region(c: str) -> str:
        if c == "(missing)":
            return "missing"
        if c in SOUTH_ASIA:
            return "South Asia"
        return "HIC" if c in HIGH_INCOME else "LMIC (approx.)"

    geo["south_asia"] = geo.country.isin(SOUTH_ASIA)
    geo["income_group"] = geo.country.map(region)
    geo["pre_post_cutoff"] = geo.collection_year.map(
        lambda y: "missing" if pd.isna(y) else ("post" if y >= cutoff else "pre"))
    geo.to_csv(AUDIT / "geographic_temporal_summary.csv", index=False)

    cty = (geo.groupby(["country", "income_group", "south_asia"], as_index=False)
              [["n_isolates_total", "n_biosamples_with_ast", "n_biosamples_selected_drugs"]]
              .sum().sort_values("n_biosamples_with_ast", ascending=False))
    cty.to_csv(AUDIT / "country_summary.csv", index=False)
    grp = (geo.groupby("income_group")[["n_isolates_total", "n_biosamples_with_ast",
                                         "n_biosamples_selected_drugs"]].sum())
    yrs = (geo.groupby("pre_post_cutoff")[["n_isolates_total", "n_biosamples_with_ast",
                                           "n_biosamples_selected_drugs"]].sum())

    summary = {
        "pdg_release": pdg, "source_file": meta_path.name,
        "cluster_file": clus_path.name, "generated": dt.datetime.now().isoformat(),
        "completeness": {k: int(v) for k, v in comp.items()},
        "phenotype_vocabulary": dict(zip(pheno_vocab.phenotype, pheno_vocab.n.astype(int))),
        "selected_drugs": selected,
        "has_mutation_driven": has_mut, "has_acquired_gene_driven": has_acq,
    }
    (AUDIT / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    write_report(summary, feas, cty, grp, yrs, selected)
    print(f"selected drugs: {selected}")
    if len(selected) < 4 or not (has_mut and has_acq):
        sys.exit("FEASIBILITY FAILED: need >=4 drugs incl. mutation- and gene-driven")


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(
            f"{v:,}" if isinstance(v, (int,)) and not isinstance(v, bool)
            else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(lines)


def write_report(s, feas, cty, grp, yrs, selected) -> None:
    c = s["completeness"]
    n = c["n_isolates"]
    pct = lambda k: f"{c[k]:,} ({100 * c[k] / n:.1f}%)"  # noqa: E731
    prio = feas[feas.priority_rank.notna()].sort_values("priority_rank")
    cols = ["antibiotic", "mechanism_class", "n_R", "n_S", "n_I", "prevalence_R",
            "n_snp_clusters", "n_bioprojects", "n_countries", "top_bioproject_share",
            "n_R_post_cutoff", "n_S_post_cutoff", "eligible", "selected"]
    pr = prio[cols].copy()
    for k in ["n_R", "n_S", "n_I", "n_snp_clusters", "n_bioprojects", "n_countries",
              "n_R_post_cutoff", "n_S_post_cutoff"]:
        pr[k] = pr[k].astype(int)
    others = feas[feas.priority_rank.isna() & feas.eligible][
        ["antibiotic", "n_R", "n_S", "n_I"]].head(15).copy()
    for k in ["n_R", "n_S", "n_I"]:
        others[k] = others[k].astype(int)
    top = cty.head(20).copy()
    for k in ["n_isolates_total", "n_biosamples_with_ast", "n_biosamples_selected_drugs"]:
        top[k] = top[k].astype(int)
    sa = cty[cty.south_asia].copy()
    for k in ["n_isolates_total", "n_biosamples_with_ast", "n_biosamples_selected_drugs"]:
        sa[k] = sa[k].astype(int)
    g = grp.astype(int).reset_index()
    y = yrs.astype(int).reset_index()

    cutoff = CFG["temporal_cutoff_year"]
    tmp = feas[feas.selected][["antibiotic", "n_R_post_cutoff", "n_S_post_cutoff",
                               "minority_post_cutoff"]].copy()
    for k in tmp.columns[1:]:
        tmp[k] = tmp[k].astype(int)
    tmp["adequate"] = tmp.minority_post_cutoff >= TEMPORAL_MIN
    thin = list(tmp.antibiotic[~tmp.adequate])
    tmp_warn = (f"**Warning:** temporal hold-out is thin for {', '.join(thin)}. "
                "Use grouped (SNP-cluster) CV as the primary evaluation for these drugs "
                "and report the temporal test as exploratory, or lower the cutoff year."
                if thin else "All selected drugs have an adequate temporal hold-out.")
    rpt = f"""# Session 1 feasibility report — E. coli / Shigella AMR

*Generated {s['generated'][:19]} by `src/01_data_audit.py`.*

## Data release
- **NCBI Pathogen Detection release:** `{s['pdg_release']}`
- Source tables: `{s['source_file']}`, `{s['cluster_file']}`
  (downloaded from the versioned release directory, not `latest_snps/`, so this
  release is pinned; SHA-256 in `data/raw/SHA256SUMS`).

## Isolate-level completeness
| Field | Isolates |
|---|---|
| Total isolates (targets) in release | {n:,} |
| Unique BioSamples | {c['n_biosamples']:,} |
| (a) `AST_phenotypes` non-null | {pct('n_ast_nonnull')} |
| (a') BioSamples with ≥1 real AST call (excl. `ND`) | {c['n_ast_real_biosamples']:,} |
| (b) `AMR_genotypes` non-null | {pct('n_amr_genotypes')} |
| (c) assigned to a SNP cluster (`PDS_acc`) | {pct('n_snp_cluster')} |
| Unique SNP clusters | {c['n_unique_snp_clusters']:,} |
| (d) valid collection year | {pct('n_valid_year')} |
| (e) valid country | {pct('n_valid_country')} |
| Countries | {c['n_countries']:,} |

AST tokens marked `ND` (not determined): {c['n_ast_tokens_nd']:,} — treated as
missing. Conflicting (BioSample, drug) calls dropped: {c['n_conflict_dropped']:,}.
`ast_long.parquet`: {c['n_ast_long_rows']:,} rows covering
{c['n_ast_long_biosamples']:,} BioSamples.

Phenotype vocabulary: `{s['phenotype_vocabulary']}`

## Priority drugs: class balance and diversity
Thresholds: R+S ≥ {CFG['min_isolates_per_drug']:,}, minority class ≥
{CFG['min_minority_class_count']}. Intermediate (I) excluded from the primary
binary task (`{CFG['intermediate_policy']}`). Post-cutoff = collection year ≥ {cutoff}.

{md_table(pr)}

### Selected drugs ({len(selected)})
{', '.join(f'**{d}**' for d in selected) or '_none_'}

- Mutation-driven represented: {s['has_mutation_driven']}
- Acquired-gene-driven represented: {s['has_acquired_gene_driven']}

Other eligible drugs outside the priority list (for reference):

{md_table(others) if len(others) else '_none_'}

## Geography
By income group (World Bank high-income list embedded in the script; *approximate,
verify before publication*):

{md_table(g)}

Top 20 countries by BioSamples with AST:

{md_table(top)}

South Asia:

{md_table(sa) if len(sa) else '_no South Asian isolates_'}

## Temporal split (cutoff {cutoff})
{md_table(y)}

Temporal hold-out adequacy for selected drugs (minority class among isolates
collected ≥ {cutoff}; < {TEMPORAL_MIN} flagged as too thin for a reliable
temporal test set):

{md_table(tmp)}

{tmp_warn}

## Caveats for downstream sessions
- AST in Pathogen Detection is submitter-provided; breakpoint standard (CLSI vs
  EUCAST) and year are not harmonised in this metadata column. Session 2 should
  pull per-isolate antibiograms (BioSample AST packages) if breakpoint
  harmonisation is needed.
- Phenotypes other than R/S/I (e.g. `DD` dose-dependent, `NS` non-susceptible)
  are kept in `ast_long.parquet` but excluded from the binary R-vs-S task.
- High `top_bioproject_share` means a single study dominates a drug — use
  BioProject- or SNP-cluster-grouped CV to avoid leakage.
- Isolates without `PDS_acc` are singletons (no close relative within the SNP
  threshold); treat each as its own group in grouped CV.
"""
    (AUDIT / "feasibility_report.md").write_text(rpt)


if __name__ == "__main__":
    main()
