"""Writes analysis/generalisation/PROVENANCE.json: seeds, B, sha256 of every input row
file this pipeline read, and the reproducibility statement. Mirrors
analysis/explanation_audit/write_provenance.py. READ-ONLY over runs/; writes only
analysis/generalisation/PROVENANCE.json."""
import os, sys, json, hashlib, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bootstrap as bs

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


input_files = {
    "q2_faithfulness.csv": os.path.join(ROOT, "runs", "generalisation", "ranking_robustness",
                                        "rows", "q2_faithfulness.csv"),
    "q2_binding.csv": os.path.join(ROOT, "runs", "generalisation", "ranking_robustness",
                                   "rows", "q2_binding.csv"),
    "r3_plausibility.csv": os.path.join(ROOT, "runs", "explanation_audit", "rows", "plausibility.csv"),
    "02_headline_benchmark.csv": os.path.join(ROOT, "analysis", "tables", "02_headline_benchmark.csv"),
}
for cond in ["matched", "noteacher"]:
    for seed in range(42, 47):
        input_files[f"a2_{cond}_seed{seed}.csv"] = os.path.join(
            ROOT, "runs", "generalisation", "training_composition", "testeval", "preds",
            f"{cond}_seed{seed}.csv")
for seed in range(42, 47):
    input_files[f"r1_champion_preds_seed{seed}.csv"] = os.path.join(
        ROOT, "runs", "classifier_benchmark", "evaluation", "preds",
        f"deberta-v3-base_wce_text_pair_seed{seed}.csv")
w6_dir = os.path.join(ROOT, "runs", "generalisation", "prompted_llm_test")
for f in os.listdir(w6_dir):
    if f.startswith("preds_") and f.endswith(".csv"):
        input_files[f"w6_{f}"] = os.path.join(w6_dir, f)
input_files["w6_runs.json"] = os.path.join(w6_dir, "runs.json")

input_digests = {k: sha256_of(v) for k, v in input_files.items()}

output_tables = ["44_training_composition_per_seed.csv", "44b_training_composition_per_seed_full_split.csv",
                 "45_training_composition_stats.csv", "45b_training_composition_stats_full_split.csv",
                 "45c_training_composition_mcnemar_teacher_per_seed.csv",
                 "45d_training_composition_mcnemar_full_split_per_seed.csv", "46_prompted_llm_test.csv",
                 "46b_verdicts.csv", "47_comp_bound_calibration_teacher.csv",
                 "48_ranking_robustness_within_model.csv", "48b_random_control_separation.csv",
                 "49_cross_model_agreement.csv", "50_g7a_masking_operability.csv",
                 "50b_g7b_nondegeneracy.csv", "51_ranking_robustness_contrasts.csv",
                 "52_evidence_density_by_explicitness.csv"]

provenance = {
    "round": "generalisation (analysis-stage generator for tables not written by any round driver)",
    "scope": "Tables 44-52 -- the composition ablation, its per-seed McNemar companions, "
            "the LLM test run LLM baseline, the seed-vs-seed calibration, the cross-encoder "
            "arm, and the M1 evidence-density table. NONE of these 16 tables had a writer "
            "anywhere in the repository before this turn.",
    "analysis_generator": {
        "entry_point": "analysis/generalisation/run_all.py",
        "steps": ["compute_tables.py"],
        "engine": "analysis/generalisation/bootstrap.py, calling absa_xai.metrics.cluster_bootstrap_statistic "
                 "directly (not re-derived by hand)",
        "absa_xai_metrics_py_sha256_frozen_readonly": sha256_of(os.path.join(ROOT, "absa_xai", "metrics.py")),
    },
    "rng_and_resampling": {
        "resample_unit": "review (cluster), cast to str -- see analysis/generalisation/extract.py module "
                         "docstring for why the dtype is load-bearing",
        "training_composition_B": bs.A2_B, "training_composition_seed": bs.A2_BOOT_SEED,
        "prompted_llm_test_B": bs.W6_B, "prompted_llm_test_seed": bs.W6_BOOT_SEED,
        "d55_calibration_B": bs.D55_CALIB_B, "d55_calibration_seed": bs.D55_CALIB_SEED,
        "ranking_robustness_B": bs.Q2_B, "ranking_robustness_seed": bs.Q2_BOOT_SEED,
    },
    "input_row_file_digests_sha256": input_digests,
    "output_tables": output_tables,
    "reproducibility_statement": (
        "The generalisation runs is REPRODUCED-AND-COMPARED, NOT bit-for-bit. 'Bit-for-bit' is a claim made for the explanation audit alone (analysis/explanation_audit/PROVENANCE.json, after its own fix) -- corrected here "
        "2026-09-22 (independent code review) after the statement below was found false as written: it claimed "
        "'every numeric quantity reproduces to within 1e-6 absolute difference', but the tool's own "
        "output (runs_smoke/_analysis_scratch/comparison_report.csv) records table "
        "52_evidence_density_by_explicitness.csv at worst_abs_diff = 4.285714e-05 across 13 "
        "cells -- 43x the stated tolerance. Cause, diffed: the BANKED table 52 was written with "
        "values rounded to 4-5 dp (e.g. n_words_mean 57.9246, ratio_mean 0.0961, ratio_median "
        "0.1429, rank_biserial -0.44151); the generator is full float precision (57.92456359102244, "
        "0.0961389988011454, 0.1428571428571428, -0.441505796978201). The generator is right; the "
        "banked file is a rounded RENDERING of the same numbers, not a different result. "
        "All 16 tables were independently recomputed this turn from the input files digested above "
        "and compared column-by-column, row-by-row against the banked analysis/tables/*.csv via "
        "analysis/compare_regenerated.py. Per that tool's own comparison_report.csv, 5 of the 16 "
        "The generalisation runs tables carry MISMATCH status: 45c, 45d and 51 differ ONLY in free-text note columns "
        "(every numeric and boolean cell agrees to <1e-15, i.e. full float precision / effectively "
        "bit-exact); 50 differs only in free-text formatting of the 'model' column and its "
        "n_maskable_eq1_instance detail-row notes; 52 is the real numeric difference described "
        "above (rounding only -- the underlying quantity is unchanged). The remaining 10 tables "
        "(44, 44b, 45, 45b, 46, 46b, 47, 48, 48b, 50b) reproduce with zero mismatched cells. "
        "Table 51 implements only the observed all-S1/rung-7 branch of the decision ladder "
        "PLUS, since independent code review (2026-09-22), the S5 gate and the REFERENCE-NOT-REPRODUCED check in "
        "full (both orthogonal to the ladder and declared as evaluated independently of it) -- "
        "see the note column of that table -- still not a general re-implementation of "
        "The project record's full multi-page rule. "
        "TABLE 49 -- REBANKED 2026-09-23 (review finding, distinct from table 51's independent code review "
        "above; docs/review_entries/2026-09-23_review_job4-final-gate-and-job6-r4-rebank.md and the "
        "Package-A analysis turn that fixed it): `share_tau_eq_1` at compute_tables.py:392 tested "
        "exact float equality (`taus == 1`), which misses every instance where Kendall tau-b is "
        "mathematically 1 (both models tie the same pair of explainers) but lands at "
        "0.9999999999999999 in float arithmetic. Fixed with `np.isclose(taus, 1.0, atol=1e-9)`; the "
        "3 cross-model shares move from the understated 0.3655/0.3077/0.2692 to the correct "
        "0.3677/0.3111/0.2704 (mean_kendall_tau_b, the point estimate the ranking omnibus reads, is "
        "UNCHANGED to full float precision). `scripts/ranking_robustness.py:304` carries the identical "
        "defect for any FUTURE round re-run; per the already-banked round rows are not "
        "re-run, only this analysis-side table. Table 49 is now REPRODUCED-AND-COMPARED like every "
        "other the generalisation runs table: 0 mismatched cells against the currently banked analysis/tables/49_"
        "cross_model_agreement.csv, which was rebanked from this fixed generator in the same "
        "turn. See tests/test_r5_tau_tie.py for the permanent regression check (Governance section "
        "2b)."
    ),
    "generated_utc": datetime.datetime.utcnow().isoformat() + "Z",
}

with open(os.path.join(HERE, "PROVENANCE.json"), "w", encoding="utf-8") as fh:
    json.dump(provenance, fh, indent=2)
print("wrote analysis/generalisation/PROVENANCE.json")
