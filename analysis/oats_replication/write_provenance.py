"""Writes analysis/oats_replication/PROVENANCE.json. Mirrors analysis/explanation_audit/write_provenance.py
and analysis/generalisation/write_provenance.py. READ-ONLY over runs/ and
data/processed/; writes only analysis/oats_replication/PROVENANCE.json."""
import os, sys, json, hashlib, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bootstrap as bs

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
ROWS = os.path.join(ROOT, "runs", "oats_replication", "faithfulness", "rows")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


input_files = {
    "faithfulness.csv": os.path.join(ROWS, "faithfulness.csv"),
    "plausibility.csv": os.path.join(ROWS, "plausibility.csv"),
    "oats_test.csv": os.path.join(ROOT, "data", "processed", "oats_test.csv"),
    "oats_val.csv": os.path.join(ROOT, "data", "processed", "oats_val.csv"),
    "oats_manifest.json": os.path.join(ROOT, "data", "processed", "oats_manifest.json"),
    "oats_train_run_seed46.json": os.path.join(ROOT, "runs", "oats_replication", "train", "runs",
                                               "deberta-v3-base_wce_text_pair_oats_seed46.json"),
}
input_digests = {k: sha256_of(v) for k, v in input_files.items()}

output_tables = ["53_oats_control_separation.csv", "54_oats_implicit_reversal.csv",
                 "54b_oats_companion_deciles.csv", "55_oats_faithfulness_plausibility_corr.csv",
                 "55b_oats_companion_tokenf1.csv",
                 "56_oats_locator_validation.csv", "57_oats_aspect_swap_rate_and_ceiling.csv",
                 "58_oats_comparability_flags.csv", "59_oats_verdicts.csv"]

provenance = {
    "round": "oats_replication (analysis-stage generator; no writer existed anywhere in the repository "
            "before this turn)",
    "scope": "The entire external replication: + its evidence-density-decile companion, "
            " (banked, not re-litigated), the G6 rate + licensed ceiling, the "
            "cross-corpus comparability flags, and the round's own verdicts table.",
    "analysis_generator": {
        "entry_point": "analysis/oats_replication/run_all.py",
        "steps": ["compute_tables.py"],
        "engine": "analysis/oats_replication/bootstrap.py, calling absa_xai.metrics.cluster_bootstrap_statistic "
                 "directly",
        "absa_xai_metrics_py_sha256_frozen_readonly": sha256_of(os.path.join(ROOT, "absa_xai", "metrics.py")),
        "absa_xai_foils_py_sha256_frozen_readonly": sha256_of(os.path.join(ROOT, "absa_xai", "foils.py")),
    },
    "rng_and_resampling": {
        "resample_unit": "review (cluster), cast to str -- LOAD-BEARING FIX this turn made: "
                         "clustering on the pandas-inferred int64 review_id reproduces the POINT "
                         "estimate of every interval in this package exactly but NOT the CI bounds "
                         "(np.unique sorts int and str review_id into different cluster orders, so "
                         "the same RNG seed draws a different resample stream). Casting review_id "
                         "to str before bootstrapping reproduces every banked CI "
                         "bound to the last printed digit; this closes the R5OATS-PO3-IG-RHO "
                         "discrepancy on the BANKED side (see run report).",
        "B": bs.B, "bootstrap_seed": bs.BOOT_SEED,
        "P_O2_companion_decile_binning": "pd.qcut(ratio, 10, labels=False) on n_gold/n_words for the "
                                         "1,277 has_gold_annotation==1 instances -- VERIFIED to "
                                         "reproduce the banked table's exact bin sizes "
                                         "(129/130/146/119/158/120/104/154/125/92); np.searchsorted "
                                         "was NOT used and would give a different partition (task's "
                                         "known issue).",
    },
    "input_row_file_digests_sha256": input_digests,
    "output_tables": output_tables,
    "reproducibility_statement": (
        "TABLE 55b -- ADDED 2026-09-23 (review finding companion, "
        "docs/review_entries/2026-09-23_review_job4-final-gate-and-job6-r4-rebank.md section 2, "
        "and Package-A item 2 of the analysis turn that banked it). is declared and banked "
        "on rationale AUPRC (table 55); main.tex DEFINES plausibility as word-level F1 at gold "
        "length (the same quantity the explanation audit's P13/C1 uses on EduRABSA), and never says used a "
        "different metric. Table 55b is the DESCRIPTIVE, NOT-DECLARED token-F1 companion: same "
        "construction, bootstrap convention, seed and B as table 55, with rho computed against "
        "`token_f1` instead of `auprc`. Values: shap +0.057215 [0.001312, 0.113024], lime "
        "-0.095206 [-0.153551, -0.037560], ig +0.349507 [0.289728, 0.405542], n=1277 per "
        "explainer. SHAP's SIGN FLIPS relative to the declared AUPRC reading (-0.058672 vs "
        "+0.057215); all three token-F1 intervals ALSO lie wholly inside (-0.5, +0.5), so had "
        " been declared on token-F1 the verdict would still read CONFIRMED, but the "
        "per-explainer sign pattern quoted in prose is metric-dependent declared "
        "verdict stands on AUPRC alone (table 55, unchanged by this addition). Table 55b feeds "
        "NO verdict table (table 59 is unchanged) and carries `declared=False` on every row. "
        "The OATS replication is REPRODUCED-AND-COMPARED, NOT bit-for-bit ('bit-for-bit' is the explanation audit's claim alone, "
        "after the explanation audit's own fix -- see analysis/explanation_audit/PROVENANCE.json). The original 8 tables (53-59, "
        "excluding the new 55b) were independently recomputed this turn from the input files "
        "digested above and compared column-by-column, row-by-row against the banked "
        "analysis/tables/*.csv via analysis/compare_regenerated.py -- 55b is EXCLUDED from that "
        "comparison because it is new this turn (no prior banked version exists to compare "
        "against; `analysis/compare_regenerated.py`'s TABLES list does not yet carry it). Per that "
        "tool's own comparison_report.csv (corrected here 2026-09-22, independent code review: an earlier "
        "hand-back reported 'all 24 reproduce, only free-form note prose differing', which the "
        "tool's own output does not support), 3 of the "
        "8 the OATS replication tables carry MISMATCH status: 56 and 59 differ ONLY in free-text status/wording "
        "columns (every numeric cell agrees); 57 differs in one sub-count, described next. The "
        "other 5 tables (53, 54, 54b, 55, 58) reproduce with zero mismatched cells, and every "
        "verdict word (CONFIRMED INCONCLUSIVE CONFIRMED CONFIRMED) "
        "reproduces exactly. Table 57's headline G6 numbers (rate 6/142, licensed ceiling 22/142 "
        "conservative and 23/142 liberal) reproduce exactly; n_pairs_where_conventions_disagree=1, "
        "the count the 22/142-vs-23/142 caption rests on, also reproduces exactly. What did NOT "
        "reproduce under its old name, n_tied_foil_groups (banked 10, generator 1), was an "
        "AMBIGUOUS column name for two different, both-correct quantities over the same 142 "
        "pairs -- resolved by independent code review review (2026-09-22, seven candidate definitions re-derived "
        "independently): banked 10 = count of foil-surface candidate groups with >1 MEMBER; "
        "generator 1 = count of those groups carrying >1 DISTINCT SENTIMENT. The generator now "
        "computes and names both explicitly, n_foil_surface_groups_multi_candidate (=10, matches "
        "the banked table's n_tied_foil_groups under its old name) and "
        "n_foil_surface_groups_disagreeing_sentiment (=1). The banked "
        "57_oats_aspect_swap_rate_and_ceiling.csv still carries the OLD ambiguous column name pending "
        "The authors' decision whether to rename it there or leave the generator's clearer schema as the "
        "forward-looking one (docs/review_entries/"
        "2026-09-22_review_job6-r5-r5oats-r3ext-generators.md) -- no manuscript number depends "
        "on either reading."
    ),
    "generated_utc": datetime.datetime.utcnow().isoformat() + "Z",
}

with open(os.path.join(HERE, "PROVENANCE.json"), "w", encoding="utf-8") as fh:
    json.dump(provenance, fh, indent=2)
print("wrote analysis/oats_replication/PROVENANCE.json")
