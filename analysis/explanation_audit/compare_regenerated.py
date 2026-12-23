"""Run: python analysis/explanation_audit/compare_regenerated.py <scratch_dir>
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
BANKED = os.path.join(ROOT, "analysis", "tables")

TABLES = [
    "20_join_verification.csv", "20b_cluster_sizes.csv",
    "21_random_control_separation.csv", "22_comprehensiveness_vs_random.csv",
    "23_sufficiency_vs_random.csv", "24_soft_masking_vs_random.csv",
    "25_pairwise_comprehensiveness.csv", "26_implicit_vs_explicit_gap.csv",
    "27_implicit_tost.csv", "28_plausibility_explicit.csv",
    "28b_absolute_levels.csv", "29_plausibility_implicit.csv",
    "30_auprc_vs_random.csv", "31_plausibility_gap.csv",
    "32_agreement_minus_control.csv", "32b_random_random_floor.csv",
    "33_raw_agreement.csv", "33b_clauseg_inertness_diagnostic.csv",
    "34_plausibility_faithfulness_correlation.csv",
    "35_operator_robustness_delete.csv", "35b_sign_comparison.csv",
    "36_lime_stability.csv", "37_per_category_omnibus.csv",
    "37b_per_category_detail.csv", "37c_per_category_over_control.csv",
    "38_preadapted_vs_champion.csv", "39_seed_sensitivity.csv",
    "39b_seed_sensitivity_plausibility.csv", "39c_seed_sensitivity_perseed.csv",
    "40_verdicts.csv", "41_table_index.csv", "42_b181_truncation_lead.csv",
    "54c_companion_deciles_edurabsa.csv",
    "54d_density_weighted_summary.csv",
    "61_repeated_gold_string_by_stratum.csv",
    "61b_repeated_gold_string_rescoring_bound.csv",
]

SORT_KEYS = {}


def compare_one(name, mine, banked):
    if mine is None:
        return dict(file=name, status="NOT REGENERATED", rows=len(banked), exact=0,
                   mismatch=0, worst_abs_diff=None, missing_cols=[])
    key = SORT_KEYS.get(name)
    m = mine.copy()
    b = banked.copy()
    if key:
        try:
            m = m.sort_values(key).reset_index(drop=True)
            b = b.sort_values(key).reset_index(drop=True)
        except Exception:
            pass
    if len(m) != len(b):
        return dict(file=name, status="ROW COUNT MISMATCH (mine=%d banked=%d)" % (len(m), len(b)),
                   rows=len(b), exact=0, mismatch=len(b), worst_abs_diff=None, missing_cols=[])
    common_cols = [c for c in b.columns if c in m.columns]
    missing_in_mine = [c for c in b.columns if c not in m.columns]
    extra_in_mine = [c for c in m.columns if c not in b.columns]
    worst = 0.0
    n_exact = 0
    n_mismatch = 0
    for c in common_cols:
        bcol = b[c]
        mcol = m[c]
        if pd.api.types.is_numeric_dtype(bcol) or pd.api.types.is_bool_dtype(bcol):
            bv = pd.to_numeric(bcol, errors="coerce").to_numpy(dtype=float)
            mv = pd.to_numeric(mcol, errors="coerce").to_numpy(dtype=float)
            both_nan = np.isnan(bv) & np.isnan(mv)
            diff = np.abs(bv - mv)
            diff[both_nan] = 0.0
            diff[np.isnan(diff)] = np.inf
            worst = max(worst, float(np.nanmax(np.where(np.isinf(diff), 0, diff))))
            close = diff < 1e-6
            n_exact += int(close.sum())
            n_mismatch += int((~close).sum())
        else:
            bv = bcol.astype(str).fillna("")
            mv = mcol.astype(str).fillna("")
            eq = (bv.to_numpy() == mv.to_numpy())
            n_exact += int(eq.sum())
            n_mismatch += int((~eq).sum())
    status = "OK" if n_mismatch == 0 and not missing_in_mine and not extra_in_mine else \
        ("OK (col set differs: missing=%s extra=%s)" % (missing_in_mine, extra_in_mine)
         if n_mismatch == 0 else "MISMATCH")
    return dict(file=name, status=status, rows=len(b), exact=n_exact, mismatch=n_mismatch,
               worst_abs_diff=worst, missing_cols=missing_in_mine, extra_cols=extra_in_mine)


def main(scratch_dir):
    results = []
    for name in TABLES:
        banked_path = os.path.join(BANKED, name)
        if not os.path.exists(banked_path):
            results.append(dict(file=name, status="NO BANKED FILE", rows=0, exact=0, mismatch=0,
                                worst_abs_diff=None, missing_cols=[]))
            continue
        banked = pd.read_csv(banked_path)
        mine_path = os.path.join(scratch_dir, name)
        mine = pd.read_csv(mine_path) if os.path.exists(mine_path) else None
        results.append(compare_one(name, mine, banked))
    df = pd.DataFrame(results)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)
    print(df.to_string(index=False))
    out_path = os.path.join(ROOT, "runs_smoke", "_analysis_scratch", "r3_comparison_report.csv")
    df.to_csv(out_path, index=False)
    print("\nwrote", out_path)
    return df


if __name__ == "__main__":
    scratch = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        ROOT, "runs_smoke", "_analysis_scratch", "r3")
    main(scratch)
