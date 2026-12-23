"""WHAT IS COMPUTED, FROM RAW FILES
  Per seed s in 42..46 and per arm, test macro-F1 (absa_xai.metrics.macro_f1, all three labels)
  from runs/classifier_benchmark/evaluation/preds/<arm>_text_pair_seed<s>.csv; the paired
  difference d_s = F1_a(s) - F1_b(s) (seeds paired by index, as table 04's Wilcoxon was).
  Asserted equal to table 03's per-seed values and to table 04's delta.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common as C
from absa_xai.metrics import macro_f1

PARAMS = {"item": "6", "ruling": "paired t primary, Welch sensitivity", "alpha": 0.05, "seeds": list(C.SEEDS), "pairing": "seed index",
          "primary_interval": "paired Student t, df=4",
          "sensitivity_interval": "Welch unpaired t", "family_source": "table 04 rows"}
TABLES = C.ROOT / "analysis" / "tables"


def per_seed_f1(arm: str) -> list[float]:
    out = []
    for s in C.SEEDS:
        p = C.load_preds(C.test_pred_file(f"{arm}_text_pair", s))
        out.append(macro_f1(p["gold"], p["pred"]))
    return out


def main() -> None:
    t03 = {r["arm_tag"]: float(r["test_macro_f1"])
           for r in C.read_csv_rows(TABLES / "03_seed_level_metrics.csv")}
    fam = C.read_csv_rows(TABLES / "04_encoder_pairs.csv")
    cache: dict[str, list[float]] = {}
    rows = []
    for r in fam:
        a, b = r["arm_a"], r["arm_b"]
        for arm in (a, b):
            if arm not in cache:
                cache[arm] = per_seed_f1(arm)
                for s, v in zip(C.SEEDS, cache[arm]):
                    ref = t03[f"{arm}_text_pair_seed{s}"]
                    if abs(ref - v) > 1e-12:
                        raise AssertionError(f"{arm} seed {s}: {v} != table 03 {ref}")
        fa, fb = np.array(cache[a]), np.array(cache[b])
        d = fa - fb
        if abs(d.mean() - float(r["delta"])) > 1e-12:
            raise AssertionError(f"{r['pair']}: delta {d.mean()} != table 04 {r['delta']}")
        m, sd, lo, hi = C.t_interval(d)
        se_w = np.sqrt(fa.var(ddof=1) / 5 + fb.var(ddof=1) / 5)
        df_w = se_w ** 4 / ((fa.var(ddof=1) / 5) ** 2 / 4 + (fb.var(ddof=1) / 5) ** 2 / 4)
        hw = stats.t.ppf(0.975, df_w) * se_w
        rows.append({
            "pair": r["pair"], "definition": r["definition"],
            "family": "primary" if r["definition"].startswith("validation-best") else "sensitivity",
            "arm_a": a, "arm_b": b,
            "f1_a_by_seed": [round(x, 6) for x in fa], "f1_b_by_seed": [round(x, 6) for x in fb],
            "delta_by_seed": [round(x, 6) for x in d],
            "delta_mean": m, "delta_sd_over_seeds": sd,
            "t_crit_df4": float(stats.t.ppf(0.975, 4)),
            "seed_t95_lo": lo, "seed_t95_hi": hi, "seed_t95_excludes_0": int(lo > 0 or hi < 0),
            "seed_t95_role": "PRIMARY seed-level interval",
            "seed_min_delta": float(d.min()), "seed_max_delta": float(d.max()),
            "seed_range_coverage_for_median": 1 - 2 / 32,
            "n_seeds_delta_positive": int((d > 0).sum()),
            "welch_t95_lo": m - hw, "welch_t95_hi": m + hw, "welch_df": float(df_w),
            "welch_t95_excludes_0": int(m - hw > 0 or m + hw < 0),
            "welch_role": "sensitivity only",
            "review_clustered_ci_lo_table04": float(r["c1p_ci_lo"]),
            "review_clustered_ci_hi_table04": float(r["c1p_ci_hi"]),
            "wilcoxon_p_holm_table04_replaced": float(r["c1_wilcoxon_p_holm"]),
            "note": "seed interval = training variability given the fixed test set; the "
                    "review-clustered CI (table 04) = test-set sampling. McNemar+Holm unchanged.",
        })
    pred_files = sorted({C.test_pred_file(f"{arm}_text_pair", s) for arm in cache
                         for s in C.SEEDS})
    prov = C.provenance(__file__, PARAMS, None,
                        [TABLES / "03_seed_level_metrics.csv",
                         TABLES / "04_encoder_pairs.csv", *pred_files])
    p = C.write_table("t06_seed_intervals", rows, prov)
    for r in rows:
        print(f"{r['family']:11s} {r['pair']:45s} d={r['delta_mean']:.4f} "
              f"t95=[{r['seed_t95_lo']:.4f},{r['seed_t95_hi']:.4f}] "
              f"range=[{r['seed_min_delta']:.4f},{r['seed_max_delta']:.4f}] "
              f"welch=[{r['welch_t95_lo']:.4f},{r['welch_t95_hi']:.4f}] pos={r['n_seeds_delta_positive']}")
    print("wrote", p)


if __name__ == "__main__":
    C.run_main(main)
