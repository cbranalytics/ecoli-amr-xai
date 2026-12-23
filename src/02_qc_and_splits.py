"""Session 2: QC, deduplication, phenotype standardisation and leakage-audited splits.

The cohort is rebuilt from data/processed/isolates_clean.parquet (all targets
in the release, as written by 01_data_audit.py) so the flow table starts at
the full release and every exclusion is counted.

Outputs
  data/processed/modeling_primary.parquet          R=1 / S=0 (I excluded)
  data/processed/modeling_sensitivity_I_as_R.parquet  R or I = 1 / S = 0
  data/splits/<drug>_splits.parquet                one row per isolate, 4 splits
  results/tables/cohort_flow_diagram_counts.csv
  results/tables/split_diagnostics.csv
  results/tables/split_selection_log.csv
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "config/config.yaml").read_text())
STATE = json.loads((ROOT / "PROJECT_STATE.json").read_text())
DRUGS = STATE["selected_drugs"]
SEED, K = CFG["random_seed"], CFG["cv_folds"]
CUTOFF = CFG["temporal_cutoff_year"]
PROC, SPLITS, TABLES = ROOT / "data/processed", ROOT / "data/splits", ROOT / "results/tables"

# Split C: minimum temporal test set before the cutoff is moved.
C_MIN_TEST, C_MIN_MINORITY, C_TARGET_FRAC = 100, 20, 0.20
# Split D: minimum holdout size.
D_MIN_FRAC, D_MIN_MINORITY = 0.15, 50

REGION = {
    "USA": "USA",
    "Canada": "Canada",
    **dict.fromkeys(["Netherlands", "Germany", "Portugal", "Ireland", "Greece", "Italy",
                     "Sweden", "Spain", "France", "United Kingdom", "UK", "Belgium",
                     "Denmark", "Switzerland", "Austria", "Poland", "Norway", "Finland",
                     "Czechia", "Czech Republic", "Hungary", "Romania", "Croatia"], "Europe"),
    **dict.fromkeys(["Mexico", "Brazil", "Chile", "Ecuador", "Guadeloupe", "Argentina",
                     "Colombia", "Peru", "Uruguay", "Venezuela", "Guatemala",
                     "Martinique", "French Guiana"], "Latin America & Caribbean"),
    **dict.fromkeys(["Thailand", "Pakistan", "Nepal", "India", "China", "Hong Kong",
                     "Taiwan", "Kazakhstan", "United Arab Emirates", "Bangladesh", "Japan",
                     "South Korea", "Viet Nam", "Vietnam", "Singapore", "Malaysia",
                     "Indonesia", "Philippines", "Saudi Arabia", "Lebanon", "Iran",
                     "Turkey", "Israel", "Sri Lanka"], "Asia & Middle East"),
    **dict.fromkeys(["Zambia", "Algeria", "Nigeria", "Egypt", "Tunisia", "South Africa",
                     "Botswana", "Kenya", "Ghana", "Tanzania", "Uganda", "Ethiopia",
                     "Morocco", "Malawi", "Mozambique"], "Africa"),
    **dict.fromkeys(["Australia", "New Zealand"], "Oceania"),
}

flow: list[dict] = []


def log_step(step: str, desc: str, drug: str, before: int, after: int) -> None:
    flow.append({"step": step, "description": desc, "antibiotic": drug,
                 "n_removed": before - after, "n_remaining": after})


# ---------------------------------------------------------------------------
# 1–2. Cohort construction and QC
# ---------------------------------------------------------------------------
def build_cohort() -> tuple[pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect()
    con.execute(f"SET threads={CFG['n_jobs']}")
    con.execute(f"CREATE VIEW iso AS SELECT * FROM '{PROC / 'isolates_clean.parquet'}'")
    n_all = con.execute("SELECT count(*) FROM iso").fetchone()[0]
    n_ast = con.execute("SELECT count(*) FROM iso WHERE ast_raw IS NOT NULL").fetchone()[0]
    log_step("S0", "Isolates (targets) in release", "ALL", n_all, n_all)
    log_step("S1", "With non-null AST_phenotypes", "ALL", n_all, n_ast)

    drugs_sql = ", ".join(f"'{d}'" for d in DRUGS)
    calls = con.execute(f"""
        WITH tok AS (
          SELECT i.*, unnest(string_split(ast_raw, ',')) AS t FROM iso i
          WHERE ast_raw IS NOT NULL)
        SELECT target_acc, biosample_acc, assembly_acc, bioproject_acc, scientific_name,
               country, collection_year, pds_acc, amr_genotypes_raw, amr_genotypes_core_raw,
               lower(trim(split_part(t, '=', 1))) AS antibiotic,
               upper(trim(split_part(t, '=', 2))) AS phenotype
        FROM tok""").df()
    calls = calls[calls.antibiotic.isin(DRUGS) & ~calls.phenotype.isin(["ND", ""])]

    primary, sens = [], []
    for d in DRUGS:
        x = calls[calls.antibiotic == d]
        n = len(x)
        log_step("S2", "Target-level AST call for drug (ND excluded)", d, n_ast, n)

        x = x[x.assembly_acc.notna() & (x.assembly_acc != "")]
        log_step("S3", "Removed: missing assembly accession", d, n, len(x)); n = len(x)
        x = x[x.amr_genotypes_raw.notna() & (x.amr_genotypes_raw != "")]
        log_step("S4", "Removed: missing AMR_genotypes", d, n, len(x)); n = len(x)

        # Deduplicate by BioSample. Discordant = >1 distinct phenotype for one BioSample.
        n_pheno = x.groupby("biosample_acc").phenotype.transform("nunique")
        disc = x[n_pheno > 1].biosample_acc.nunique()
        x = x[n_pheno == 1]
        log_step("S5a", f"Removed: discordant calls within BioSample ({disc} BioSamples)",
                 d, n, len(x)); n = len(x)
        x = x.sort_values(["biosample_acc", "target_acc"]).drop_duplicates("biosample_acc")
        log_step("S5b", "Removed: duplicate targets of same BioSample (concordant)",
                 d, n, len(x)); n = len(x)

        x = x[~x.scientific_name.fillna("").str.contains("shigella", case=False)]
        log_step("S6", "Removed: Shigella spp.", d, n, len(x)); n = len(x)

        n_i = int((x.phenotype == "I").sum())
        other = x[~x.phenotype.isin(["R", "S", "I"])].phenotype.value_counts().to_dict()
        s = x[x.phenotype.isin(["R", "S", "I"])].copy()
        s["y"] = (s.phenotype != "S").astype(int)
        sens.append(s)
        x = x[x.phenotype.isin(["R", "S"])].copy()
        log_step("S7", f"Removed: non-R/S phenotypes (I={n_i} -> sensitivity set; other={other})",
                 d, n, len(x))
        x["y"] = (x.phenotype == "R").astype(int)
        log_step("FINAL", f"Primary cohort (R={int(x.y.sum())}, S={int((1 - x.y).sum())})",
                 d, len(x), len(x))
        primary.append(x)

    def finish(df: pd.DataFrame) -> pd.DataFrame:
        df = pd.concat(df, ignore_index=True)
        df["is_singleton"] = df.pds_acc.isna()
        df["cluster_id"] = df.pds_acc.where(~df.is_singleton,
                                            "SINGLETON_" + df.biosample_acc)
        reg = df.country.map(REGION)
        df["region"] = reg.where(reg.notna(), np.where(df.country.isna(), "Unknown", "Other"))
        return df.drop(columns=["target_acc"]).reset_index(drop=True)

    return finish(primary), finish(sens)


# ---------------------------------------------------------------------------
# 3. Splits
# ---------------------------------------------------------------------------
def split_a(df: pd.DataFrame) -> np.ndarray:
    fold = np.full(len(df), -1)
    for k, (_, va) in enumerate(StratifiedKFold(K, shuffle=True, random_state=SEED)
                                .split(df, df.y)):
        fold[va] = k
    return fold


def split_b(df: pd.DataFrame) -> np.ndarray:
    fold = np.full(len(df), -1)
    sgk = StratifiedGroupKFold(K, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(sgk.split(df, df.y, groups=df.cluster_id)):
        fold[va] = k
    return fold


def split_c(df: pd.DataFrame, drug: str, sel_log: list) -> tuple[pd.Series, int]:
    has_year = df.collection_year.notna()
    dy = df[has_year]

    def stats(year):
        te = dy[dy.collection_year >= year]
        tr = dy[dy.collection_year < year]
        return dict(year=int(year), n_test=len(te), n_train=len(tr),
                    test_frac=len(te) / len(dy),
                    test_minority=int(min(te.y.sum(), (1 - te.y).sum())),
                    train_minority=int(min(tr.y.sum(), (1 - tr.y).sum())))

    default = stats(CUTOFF)
    ok = lambda s: (s["n_test"] >= C_MIN_TEST and s["test_minority"] >= C_MIN_MINORITY  # noqa: E731
                    and s["train_minority"] >= C_MIN_MINORITY)
    if ok(default):
        chosen, reason = default, "default cutoff"
    else:
        years = sorted(dy.collection_year.unique().astype(int))
        cands = [s for s in (stats(y) for y in years[1:]) if ok(s)]
        if not cands:
            raise RuntimeError(f"{drug}: no temporal cutoff satisfies the thresholds")
        chosen = min(cands, key=lambda s: (abs(s["test_frac"] - C_TARGET_FRAC), -s["year"]))
        reason = (f"default {CUTOFF} failed (n_test={default['n_test']}, "
                  f"minority={default['test_minority']}); closest to 80/20")
    sel_log.append({"antibiotic": drug, "split": "C", "choice": f"cutoff={chosen['year']}",
                    "reason": reason, **{k: v for k, v in chosen.items() if k != 'year'}})
    s = pd.Series("excluded_no_year", index=df.index)
    s[has_year & (df.collection_year < chosen["year"])] = "train"
    s[has_year & (df.collection_year >= chosen["year"])] = "test"
    return s, chosen["year"]


def bioproject_region(df: pd.DataFrame) -> pd.Series:
    """Majority known region per BioProject (BioProjects never split across sides)."""
    known = df[~df.region.isin(["Unknown"])]
    maj = (known.groupby(["bioproject_acc", "region"]).size().reset_index(name="n")
                .sort_values(["bioproject_acc", "n"], ascending=[True, False])
                .drop_duplicates("bioproject_acc").set_index("bioproject_acc").region)
    return df.bioproject_acc.map(maj).fillna("Unknown")


def split_d(df: pd.DataFrame, drug: str, sel_log: list) -> tuple[pd.Series, str]:
    bp_reg = bioproject_region(df)
    n = len(df)

    def evaluate(mask: pd.Series, label: str) -> dict:
        te, tr = df[mask], df[~mask]
        return dict(label=label, n_test=int(mask.sum()), test_frac=mask.sum() / n,
                    test_minority=int(min(te.y.sum(), (1 - te.y).sum())),
                    train_minority=int(min(tr.y.sum(), (1 - tr.y).sum())))

    ok = lambda s: (s["test_frac"] >= D_MIN_FRAC and s["test_minority"] >= D_MIN_MINORITY  # noqa: E731
                    and s["train_minority"] >= D_MIN_MINORITY)
    regions = [r for r in bp_reg.unique() if r not in ("USA", "Unknown", "Other")]
    cands = [evaluate(bp_reg == r, f"region:{r}") for r in regions]
    good = sorted([c for c in cands if ok(c)], key=lambda c: -c["n_test"])
    if good:
        chosen, reason = good[0], "largest single region meeting thresholds"
        mask = bp_reg == chosen["label"].split(":", 1)[1]
    else:
        mask = ~bp_reg.isin(["USA", "Unknown"])
        chosen = evaluate(mask, "region:non-USA (all international BioProjects)")
        reason = ("no single region met >=15% and >=50 minority; "
                  "held out all non-USA BioProjects")
        if not ok(chosen):
            # Fallback: largest BioProjects (excluding the biggest) until ~20%.
            sizes = df.groupby("bioproject_acc").size().sort_values(ascending=False)
            picked, tot = [], 0
            for bp, c in sizes.iloc[1:].items():
                if tot >= 0.2 * n:
                    break
                picked.append(bp); tot += c
            mask = df.bioproject_acc.isin(picked)
            chosen = evaluate(mask, f"bioprojects:{'+'.join(picked)}")
            reason = "geographic holdout infeasible; held out independent BioProjects ~20%"
            if not ok(chosen):
                raise RuntimeError(f"{drug}: no valid Split D holdout")
    sel_log.append({"antibiotic": drug, "split": "D", "choice": chosen["label"],
                    "reason": reason, "n_test": chosen["n_test"],
                    "test_frac": chosen["test_frac"], "test_minority": chosen["test_minority"],
                    "train_minority": chosen["train_minority"],
                    "candidates": "; ".join(f"{c['label']}: n={c['n_test']}, "
                                            f"frac={c['test_frac']:.3f}, "
                                            f"min={c['test_minority']}" for c in cands)})
    return pd.Series(np.where(mask, "test", "train"), index=df.index), chosen["label"]


def unseen(df: pd.DataFrame, set_col: str) -> pd.Series:
    """True for test isolates whose SNP cluster never appears in train."""
    train_cl = set(df.loc[df[set_col] == "train", "cluster_id"])
    out = pd.Series(pd.NA, index=df.index, dtype="boolean")
    te = df[set_col] == "test"
    out[te] = ~df.loc[te, "cluster_id"].isin(train_cl)
    return out


# ---------------------------------------------------------------------------
# 4. Leakage checks and diagnostics
# ---------------------------------------------------------------------------
def overlap(a: pd.Series, b: pd.Series) -> int:
    return len(set(a.dropna()) & set(b.dropna()))


def diagnostics(df: pd.DataFrame, drug: str) -> tuple[list, list]:
    rows, checks = [], []

    def describe(split, part, tr, te):
        for role, x in (("train", tr), ("test", te)):
            rows.append({
                "antibiotic": drug, "split": split, "partition": part, "role": role,
                "n": len(x), "n_R": int(x.y.sum()), "n_S": int((1 - x.y).sum()),
                "prevalence_R": round(x.y.mean(), 4) if len(x) else np.nan,
                "n_clusters": x.cluster_id.nunique(),
                "n_real_snp_clusters": x.loc[~x.is_singleton, "cluster_id"].nunique(),
                "n_bioprojects": x.bioproject_acc.nunique(),
                "n_countries": x.country.nunique(),
                "biosample_overlap": overlap(tr.biosample_acc, te.biosample_acc) if role == "test" else np.nan,
                "cluster_overlap": overlap(tr.cluster_id, te.cluster_id) if role == "test" else np.nan,
                "pct_test_in_train_cluster": round(100 * te.cluster_id.isin(set(tr.cluster_id)).mean(), 2)
                    if role == "test" else np.nan,
                "bioproject_overlap": overlap(tr.bioproject_acc, te.bioproject_acc) if role == "test" else np.nan,
            })

    def check(name, value):
        checks.append({"antibiotic": drug, "check": name, "value": value, "passed": value == 0})

    for col, split in (("split_A_fold", "A_random_cv"), ("split_B_fold", "B_snp_cluster_cv")):
        for k in range(K):
            tr, te = df[df[col] != k], df[df[col] == k]
            describe(split, f"fold{k}", tr, te)
            check(f"{split} fold{k}: BioSample overlap", overlap(tr.biosample_acc, te.biosample_acc))
            if split.startswith("B"):
                check(f"{split} fold{k}: SNP-cluster overlap", overlap(tr.cluster_id, te.cluster_id))
    for col, split in (("split_C_set", "C_temporal"), ("split_D_set", "D_geographic")):
        tr, te = df[df[col] == "train"], df[df[col] == "test"]
        describe(split, "holdout", tr, te)
        check(f"{split}: BioSample overlap", overlap(tr.biosample_acc, te.biosample_acc))
        if split.startswith("D"):
            check(f"{split}: BioProject overlap", overlap(tr.bioproject_acc, te.bioproject_acc))
    # Every isolate assigned exactly once in CV splits.
    check("A: unassigned isolates", int((df.split_A_fold < 0).sum()))
    check("B: unassigned isolates", int((df.split_B_fold < 0).sum()))
    return rows, checks


def main() -> int:
    for p in (PROC, SPLITS, TABLES):
        p.mkdir(parents=True, exist_ok=True)
    primary, sens = build_cohort()
    primary.to_parquet(PROC / "modeling_primary.parquet", index=False)
    sens.to_parquet(PROC / "modeling_sensitivity_I_as_R.parquet", index=False)
    pd.DataFrame(flow).to_csv(TABLES / "cohort_flow_diagram_counts.csv", index=False)

    diag, checks, sel_log, manifests = [], [], [], {}
    for d in DRUGS:
        df = primary[primary.antibiotic == d].sort_values("biosample_acc").reset_index(drop=True)
        df["split_A_fold"] = split_a(df)
        df["split_B_fold"] = split_b(df)
        df["split_C_set"], cyear = split_c(df, d, sel_log)
        df["split_C_cutoff_year"] = cyear
        df["split_C_test_unseen_cluster"] = unseen(df, "split_C_set")
        df["split_D_set"], dlabel = split_d(df, d, sel_log)
        df["split_D_holdout"] = dlabel
        df["split_D_test_unseen_cluster"] = unseen(df, "split_D_set")
        cols = ["biosample_acc", "assembly_acc", "antibiotic", "phenotype", "y", "cluster_id",
                "is_singleton", "pds_acc", "bioproject_acc", "country", "region",
                "collection_year", "split_A_fold", "split_B_fold", "split_C_set",
                "split_C_cutoff_year", "split_C_test_unseen_cluster", "split_D_set",
                "split_D_holdout", "split_D_test_unseen_cluster"]
        out = SPLITS / f"{d}_splits.parquet"
        df[cols].to_parquet(out, index=False)
        manifests[d] = str(out.relative_to(ROOT))
        r, c = diagnostics(df, d)
        diag += r; checks += c
        for s in ("C", "D"):
            te = df[df[f"split_{s}_set"] == "test"]
            sel_log[-1 if s == "D" else -2][f"test_unseen_cluster_n"] = int(
                te[f"split_{s}_test_unseen_cluster"].sum())
            sel_log[-1 if s == "D" else -2][f"test_unseen_cluster_pct"] = round(
                100 * te[f"split_{s}_test_unseen_cluster"].mean(), 2)

    pd.DataFrame(diag).to_csv(TABLES / "split_diagnostics.csv", index=False)
    pd.DataFrame(sel_log).to_csv(TABLES / "split_selection_log.csv", index=False)
    chk = pd.DataFrame(checks)
    chk.to_csv(TABLES / "leakage_checks.csv", index=False)
    (PROC / "session2_manifest.json").write_text(json.dumps({
        "splits": manifests, "selection": sel_log,
        "n_checks": len(chk), "n_failed": int((~chk.passed).sum())}, indent=2, default=str))

    print(pd.DataFrame(flow).to_string(index=False))
    print(pd.DataFrame(sel_log).drop(columns=["candidates"], errors="ignore").to_string(index=False))
    failed = chk[~chk.passed]
    # Hard assertions (gate).
    assert failed.empty, f"LEAKAGE CHECKS FAILED:\n{failed.to_string(index=False)}"
    print(f"leakage checks: {len(chk)} passed, 0 failed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
