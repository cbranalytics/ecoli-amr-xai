# Session 1 feasibility report — E. coli / Shigella AMR

*Generated 2026-12-02T00:38:09 by `src/01_data_audit.py`.*

## Data release
- **NCBI Pathogen Detection release:** `PDG000000004.6484`
- Source tables: `PDG000000004.6484.amr.metadata.tsv`, `PDG000000004.6484.reference_target.all_isolates.tsv`
  (downloaded from the versioned release directory, not `latest_snps/`, so this
  release is pinned; SHA-256 in `data/raw/SHA256SUMS`).

## Isolate-level completeness
| Field | Isolates |
|---|---|
| Total isolates (targets) in release | 598,007 |
| Unique BioSamples | 597,858 |
| (a) `AST_phenotypes` non-null | 11,107 (1.9%) |
| (a') BioSamples with ≥1 real AST call (excl. `ND`) | 8,753 |
| (b) `AMR_genotypes` non-null | 597,989 (100.0%) |
| (c) assigned to a SNP cluster (`PDS_acc`) | 386,596 (64.6%) |
| Unique SNP clusters | 60,303 |
| (d) valid collection year | 496,142 (83.0%) |
| (e) valid country | 519,825 (86.9%) |
| Countries | 186 |

AST tokens marked `ND` (not determined): 36,843 — treated as
missing. Conflicting (BioSample, drug) calls dropped: 8.
`ast_long.parquet`: 134,900 rows covering
8,753 BioSamples.

Phenotype vocabulary: `{'S': 103430, 'ND': 36843, 'R': 28899, 'I': 2514, 'DD': 54, 'NS': 21}`

## Priority drugs: class balance and diversity
Thresholds: R+S ≥ 1,500, minority class ≥
250. Intermediate (I) excluded from the primary
binary task (`exclude_primary_sensitivity_secondary`). Post-cutoff = collection year ≥ 2023.

| antibiotic | mechanism_class | n_R | n_S | n_I | prevalence_R | n_snp_clusters | n_bioprojects | n_countries | top_bioproject_share | n_R_post_cutoff | n_S_post_cutoff | eligible | selected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ciprofloxacin | mutation | 1,655 | 6,521 | 163 | 0.202 | 1,784 | 66 | 28 | 0.327 | 391 | 287 | True | True |
| ceftriaxone | acquired_gene | 1,709 | 5,591 | 12 | 0.234 | 1,629 | 50 | 19 | 0.368 | 183 | 16 | True | True |
| cefotaxime | acquired_gene | 778 | 302 | 21 | 0.720 | 279 | 42 | 18 | 0.313 | 46 | 136 | False | False |
| gentamicin | acquired_gene | 1,309 | 6,539 | 112 | 0.167 | 1,740 | 67 | 30 | 0.333 | 67 | 312 | True | True |
| trimethoprim-sulfamethoxazole | acquired_gene | 1,583 | 6,013 | 1 | 0.208 | 1,671 | 54 | 23 | 0.354 | 221 | 313 | True | True |
| ampicillin | acquired_gene | 4,052 | 4,208 | 18 | 0.491 | 1,803 | 59 | 25 | 0.325 | 552 | 214 | True | True |
| meropenem | acquired_gene | 106 | 6,540 | 15 | 0.016 | 1,489 | 62 | 26 | 0.405 | 4 | 441 | False | False |

### Selected drugs (5)
**ciprofloxacin**, **ceftriaxone**, **gentamicin**, **trimethoprim-sulfamethoxazole**, **ampicillin**

- Mutation-driven represented: True
- Acquired-gene-driven represented: True

Other eligible drugs outside the priority list (for reference):

| antibiotic | n_R | n_S | n_I |
|---|---|---|---|
| tetracycline | 3,289 | 4,198 | 47 |
| amoxicillin-clavulanic acid | 971 | 5,721 | 494 |
| cefoxitin | 1,052 | 4,416 | 137 |
| nalidixic acid | 426 | 4,420 | 4 |
| chloramphenicol | 509 | 4,221 | 75 |
| streptomycin | 1,500 | 2,666 | 0 |
| sulfisoxazole | 1,475 | 2,638 | 4 |
| cefepime | 805 | 3,050 | 91 |
| ceftazidime | 1,087 | 2,671 | 114 |
| levofloxacin | 1,020 | 2,190 | 113 |
| tobramycin | 348 | 2,734 | 187 |
| cefazolin | 1,066 | 1,720 | 182 |
| aztreonam | 403 | 2,084 | 63 |

## Geography
By income group (World Bank high-income list embedded in the script; *approximate,
verify before publication*):

| income_group | n_isolates_total | n_biosamples_with_ast | n_biosamples_selected_drugs |
|---|---|---|---|
| HIC | 438,249 | 8,137 | 7,951 |
| LMIC (approx.) | 70,150 | 415 | 394 |
| South Asia | 11,426 | 70 | 67 |
| missing | 78,182 | 131 | 131 |

Top 20 countries by BioSamples with AST:

| country | income_group | south_asia | n_isolates_total | n_biosamples_with_ast | n_biosamples_selected_drugs |
|---|---|---|---|---|---|
| USA | HIC | False | 205,778 | 6,031 | 6,028 |
| Canada | HIC | False | 16,583 | 1,292 | 1,292 |
| Netherlands | HIC | False | 13,127 | 508 | 338 |
| Mexico | LMIC (approx.) | False | 1,031 | 154 | 154 |
| (missing) | missing | False | 78,182 | 131 | 131 |
| Thailand | LMIC (approx.) | False | 3,400 | 108 | 87 |
| Germany | HIC | False | 10,142 | 91 | 90 |
| Australia | HIC | False | 16,625 | 89 | 89 |
| Brazil | LMIC (approx.) | False | 1,813 | 63 | 63 |
| Pakistan | South Asia | True | 1,728 | 60 | 57 |
| Portugal | HIC | False | 1,261 | 39 | 39 |
| Zambia | LMIC (approx.) | False | 238 | 36 | 36 |
| Ireland | HIC | False | 2,453 | 31 | 20 |
| Guadeloupe | HIC | False | 197 | 28 | 28 |
| Algeria | LMIC (approx.) | False | 137 | 25 | 25 |
| Chile | HIC | False | 1,602 | 13 | 13 |
| Greece | HIC | False | 216 | 8 | 8 |
| Nepal | South Asia | True | 274 | 8 | 8 |
| Nigeria | LMIC (approx.) | False | 998 | 7 | 7 |
| Kazakhstan | LMIC (approx.) | False | 17 | 6 | 6 |

South Asia:

| country | income_group | south_asia | n_isolates_total | n_biosamples_with_ast | n_biosamples_selected_drugs |
|---|---|---|---|---|---|
| Pakistan | South Asia | True | 1,728 | 60 | 57 |
| Nepal | South Asia | True | 274 | 8 | 8 |
| India | South Asia | True | 4,130 | 2 | 2 |
| Bhutan | South Asia | True | 27 | 0 | 0 |
| Bangladesh | South Asia | True | 4,975 | 0 | 0 |
| Afghanistan | South Asia | True | 98 | 0 | 0 |
| Maldives | South Asia | True | 120 | 0 | 0 |
| Sri Lanka | South Asia | True | 74 | 0 | 0 |

## Temporal split (cutoff 2023)
| pre_post_cutoff | n_isolates_total | n_biosamples_with_ast | n_biosamples_selected_drugs |
|---|---|---|---|
| missing | 101,865 | 197 | 131 |
| post | 132,103 | 815 | 805 |
| pre | 364,039 | 7,741 | 7,607 |

Temporal hold-out adequacy for selected drugs (minority class among isolates
collected ≥ 2023; < 100 flagged as too thin for a reliable
temporal test set):

| antibiotic | n_R_post_cutoff | n_S_post_cutoff | minority_post_cutoff | adequate |
|---|---|---|---|---|
| ciprofloxacin | 391 | 287 | 287 | True |
| ceftriaxone | 183 | 16 | 16 | False |
| gentamicin | 67 | 312 | 67 | False |
| trimethoprim-sulfamethoxazole | 221 | 313 | 221 | True |
| ampicillin | 552 | 214 | 214 | True |

**Warning:** temporal hold-out is thin for ceftriaxone, gentamicin. Use grouped (SNP-cluster) CV as the primary evaluation for these drugs and report the temporal test as exploratory, or lower the cutoff year.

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
