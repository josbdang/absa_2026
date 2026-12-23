"""READ-ONLY over runs/. Writes only analysis/explanation_audit/PROVENANCE.json.
"""
import os, sys, json, hashlib, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bootstrap as bs
import manifest

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
ROWS = os.path.join(ROOT, "runs", "explanation_audit", "rows")
OUT = os.path.join(ROOT, "analysis", "tables")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


input_files = ["faithfulness.csv", "plausibility.csv", "agreement.csv", "binding.csv",
               "stability.csv", "stability_cross_explainer.csv", "seed_independence_check.csv",
               "truncation_stratum.csv", "preadapted.csv", "seed_sensitivity.csv",
               "seed_sensitivity_plausibility.csv"]
input_digests = {f: sha256_of(os.path.join(ROWS, f)) for f in input_files}

output_tables = sorted(manifest.read())
if not output_tables:
    raise SystemExit(
        "analysis/explanation_audit/_run_manifest.json is empty or missing -- this script certifies what the "
        "writer scripts recorded, and cannot run standalone against a manifest nobody wrote. "
        "Run `python analysis/explanation_audit/run_all.py --promote` (which resets the manifest and re-runs "
        "compute_contrasts.py / assemble_tables.py / absolute_levels.py / verdicts.py into "
        "analysis/tables/ before this script), not write_provenance.py on its own.")

run_started = manifest.started_utc()
mtime_check = {"performed": run_started is not None, "run_started_utc": run_started, "violations": []}
if run_started is not None:
    started_dt = datetime.datetime.fromisoformat(run_started.rstrip("Z"))
    started_ts = started_dt.replace(tzinfo=datetime.timezone.utc).timestamp()
    for f in output_tables:
        p = os.path.join(OUT, f)
        if not os.path.exists(p):
            mtime_check["violations"].append(f"{f}: MISSING from analysis/tables/")
            continue
        mtime = os.path.getmtime(p)
        if mtime < started_ts - 2:
            mtime_check["violations"].append(
                f"{f}: mtime {datetime.datetime.utcfromtimestamp(mtime).isoformat()}Z predates "
                f"this run's start {run_started} -- NOT written by this run")
    if mtime_check["violations"]:
        raise SystemExit(
            "write_provenance.py: freshness check FAILED -- the manifest lists a table this run "
            "did not actually write into analysis/tables/ (or a table missing there entirely). "
            "This is exactly the class of defect fixed; refusing to certify. Violations:\n  "
            + "\n  ".join(mtime_check["violations"]))
else:
    print("WARNING: no run_started_utc recorded (manifest was not reset by run_all.py this "
          "session) -- mtime freshness could NOT be verified. output_tables is still read from "
          "the manifest, so it cannot list a table nothing wrote, but staleness of an "
          "individual file against THIS invocation is unchecked.", file=sys.stderr)

provenance = {
    "round": "explanation_audit",
    "round_id": "R3",
    "analysis_generator": {
        "entry_point": "analysis/explanation_audit/run_all.py --promote",
        "steps": ["compute_contrasts.py", "assemble_tables.py", "absolute_levels.py", "verdicts.py",
                 "write_provenance.py"],
        "engine": "analysis/explanation_audit/bootstrap.py, calling absa_xai.metrics.cluster_bootstrap_statistic directly "
                  "(not re-derived by hand) -- mirrors analysis/classifier/common.py's boot_with_mc_sd/mc_sd_gate pattern",
        "absa_xai_metrics_py_sha256_frozen_readonly": sha256_of(os.path.join(ROOT, "absa_xai", "metrics.py")),
    },
    "rng_and_resampling": {
        "resample_unit": "review (cluster), never instance -- design effect explicit stratum ~4.10-4.22, "
                         "implicit ~1.54-1.60 (measured on VAL population and re-derived on TEST in table 20b). "
                         "Clustered on review_id WITHOUT an astype(str) cast (int64, pandas-inferred) -- the "
                         "package-wide convention this certificate declares. absa_xai.metrics."
                         "cluster_bootstrap_statistic now RETURNS cluster_id_dtype / cluster_order_digest on "
                         "every call (independent code review, 2026-09-22 dtype finding: the cluster ORDER np.unique produces, "
                         "and hence which resample stream a fixed seed draws, depends on this dtype -- the "
                         "point estimate is exactly invariant, only CI bounds move, by <1 Monte-Carlo SD on "
                         "every interval checked); these two fields are not yet threaded through into the explanation audit "
                         "table columns (analysis/explanation_audit/compute_contrasts.py's add() does not surface them), so "
                         "this package-wide int64 statement is the disclosure for now.",
        "B_primary_bootstrap": bs.B,
        "primary_bootstrap_seed_convention": bs.BOOT_SEED,
        "diff_of_diff_seeds": "seed_a=42 (explicit/first stratum), seed_b=542 (implicit/second stratum) -- "
                              "independent RNG streams, required for the diff-of-diff validity argument "
                              "(F3, P3)",
        "MC_SD_RESAMPLES_nested_bootstrap_of_replicates": bs.MC_SD_RESAMPLES,
        "MC_SD_SEED": bs.MC_SD_SEED,
        "alpha": "0.05 (95% CI) for all contrasts except F3e, which is declared as a 90% CI (TOST)",
    },
    "input_row_file_digests_sha256": input_digests,
    "output_tables": output_tables,
    "output_tables_source": "analysis/explanation_audit/manifest.py -- the filenames the writer scripts recorded "
                            "THIS run, not a directory listing (fix, independent code review 2026-09-22).",
    "freshness_check": mtime_check,
    "reproducibility_statement": (
        "Every table listed under output_tables is regenerated bit-for-bit by "
        "`python analysis/explanation_audit/run_all.py --promote` from the inputs digested above, given the same "
        "absa_xai/metrics.py (frozen at the sha256 recorded here) and the same code_hash-locked "
        "runs/explanation_audit/rows/*.csv -- WITH ONE DISCLOSED, DELIBERATE EXCEPTION: "
        "54c_companion_deciles_edurabsa.csv's CI bounds (ci95_lo/ci95_hi only) do NOT "
        "reproduce the file currently banked in analysis/tables/, because this turn (independent code review, "
        "2026-09-22, 'also owed') dropped an `.astype(str)` cluster-id cast that made 54c "
        "inconsistent with this package's own declared int64 convention (see rng_and_resampling "
        "above). Checked directly: the POINT estimate is bit-identical on all 11 rows (max diff "
        "0.0), positive_point's sign pattern is unchanged on all 11 rows, and the CI bounds shift "
        "by at most 0.00198 -- a re-seeding-sized move under the dtype finding above, not a "
        "different result. A future `--promote` will move 54c's banked CI digits by that much; "
        "nothing else in the explanation audit is affected. This is the only round in this project for which "
        "'bit-for-bit' is claimed; the generalisation runs and the OATS replication are reproduced-and-compared instead (see their own "
        "PROVENANCE.json), not bit-for-bit. The one known source of possible non-determinism: IG's own "
        "upstream attribution values are documented as not bit-reproducible under CUDA at long "
        "sequences -- this affects only the ATTRIBUTION inputs already banked in "
        "rows/faithfulness.csv etc, not this analysis pipeline, which is deterministic given those "
        "inputs and the seeds above. output_tables above is exactly what this run wrote (see "
        "output_tables_source); a table with no writer can no longer appear here. "
        "TWO TABLES EXIST OUTSIDE THIS LIST BY DESIGN: 61_repeated_gold_string_by_stratum.csv "
        "and 61b_repeated_gold_string_rescoring_bound.csv are written by "
        "analysis/explanation_audit/repeated_string_bound.py, a STANDALONE script (Package-A item 5, "
        "2026-09-23) NOT wired into run_all.py's STEPS -- it reads an additional, much larger "
        "input (runs/explanation_audit/attributions/attributions.jsonl, 136 MB of raw "
        "per-word attribution vectors) that the other 5 steps never touch, and it is an "
        "occasional bound, not part of the routine reproduction. It carries its own read-only "
        "guarantee and a bit-exact self-check (1,312/1,312 first-occurrence re-derivations "
        "against the banked plausibility.csv token_f1 -- 328 rescorable instances x 4 series: "
        "shap/lime/ig plus the re-scored random control, the generalisation runs-4, independent code review; this "
        "count was 984 = 328x3 before the generalisation runs-4 added the random control's own re-scoring) printed "
        "at run time; re-run it directly (python analysis/explanation_audit/repeated_string_bound.py) to "
        "reproduce or refresh it, and analysis/explanation_audit/compare_regenerated.py's TABLES list includes "
        "both tables. 54d_density_weighted_summary.csv (Package-A item 3, 2026-09-23, "
        " -- NOT DECLARED, a descriptive re-analysis of banked 54c rows) carries its "
        "own joint review-clustered bootstrap CI on the SHARE-of-raw-gap-removed estimand "
        "(share_of_raw_gap_removed / share_of_raw_gap_removed_ci95_lo / _ci95_hi columns, "
        "independent code review), not a combination of the composite's and the raw reference's "
        "separately-computed CIs -- see compute_contrasts.py's 54d block for the estimand "
        "definitions and the joint-bootstrap construction; it is part of the regular "
        "compute_contrasts.py / assemble_tables.py output and IS in output_tables above, unlike "
        "61/61b."
    ),
    "generated_utc": datetime.datetime.utcnow().isoformat() + "Z",
}

with open(os.path.join(HERE, "PROVENANCE.json"), "w", encoding="utf-8") as fh:
    json.dump(provenance, fh, indent=2)
print("wrote analysis/explanation_audit/PROVENANCE.json")
print(json.dumps({k: v for k, v in provenance.items() if k != "input_row_file_digests_sha256"}, indent=2))
