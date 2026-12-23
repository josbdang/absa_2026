"""
brief item 9 (optional; external review
3.5(a); descriptive): a TWO-LEVEL (seed x review) bootstrap for the headline test macro-F1 of
the 12 ASC arms, and for the six primary encoder-pair differences of table 04.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common as C

ENCODERS = ("deberta-v3-base", "roberta-base", "bert-base-uncased", "distilbert-base-uncased")
LOSSES = ("ce", "wce", "focal_g2")
PARAMS = {"item": "9", "B": 10000, "review_seed": 42, "seed_stream_seed": 4242,
          "alpha": 0.05, "arms": [f"{e}_{l}" for e in ENCODERS for l in LOSSES]}
TABLES = C.ROOT / "analysis" / "tables"


def main() -> None:
    B = PARAMS["B"]
    arms = PARAMS["arms"]
    preds = {a: [C.load_preds(C.test_pred_file(f"{a}_text_pair", s)) for s in C.SEEDS]
             for a in arms}
    ref = preds[arms[0]][0]
    y = ref["gold"]
    rid = np.array([int(r) for r in ref["review_id"]])
    for a in arms:
        for p in preds[a]:
            if list(p["instance_id"]) != list(ref["instance_id"]) or not np.array_equal(p["gold"], y):
                raise AssertionError(f"{a}: instance order or gold differs")
    C.assert_fast_macro_f1(y, preds[arms[0]][0]["pred"], rid, seed=PARAMS["review_seed"])
    uniq, inv, W = C.cluster_count_matrix(rid, B, PARAMS["review_seed"])
    Wf = W.astype(np.float64)
    F = {}
    full = {}
    for a in arms:
        F[a] = np.column_stack([C.macro_f1_from_conf(
            Wf @ C.review_confusions(y, p["pred"], inv, len(uniq))) for p in preds[a]])
        full[a] = np.array([C.macro_f1_from_conf(
            C.review_confusions(y, p["pred"], inv, len(uniq)).sum(axis=0)) for p in preds[a]])
    rng = np.random.default_rng(PARAMS["seed_stream_seed"])
    S = {a: rng.integers(0, 5, (B, 5)) for a in arms}
    S_shared = rng.integers(0, 5, (B, 5))
    rows_b = np.arange(B)[:, None]

    def two_level(a, draws):
        return F[a][rows_b, draws].mean(axis=1)

    rows = []
    for a in arms:
        pt = float(full[a].mean())
        lo_r, hi_r = C.pct_ci(F[a].mean(axis=1))
        lo_2, hi_2 = C.pct_ci(two_level(a, S[a]))
        rows.append({"row": "arm", "arm": a, "point_seed_mean_macro_f1": pt,
                     "seed_sd": float(full[a].std(ddof=1)),
                     "review_only_ci_lo": lo_r, "review_only_ci_hi": hi_r,
                     "two_level_ci_lo": lo_2, "two_level_ci_hi": hi_2,
                     "width_ratio_two_level_over_review_only": (hi_2 - lo_2) / (hi_r - lo_r)})
    fam = [r for r in C.read_csv_rows(TABLES / "04_encoder_pairs.csv")
           if r["definition"].startswith("validation-best")]
    for r in fam:
        a, b = r["arm_a"], r["arm_b"]
        pt = float(full[a].mean() - full[b].mean())
        if abs(pt - float(r["delta"])) > 1e-12:
            raise AssertionError(f"{r['pair']}: {pt} != table 04 delta {r['delta']}")
        lo_r, hi_r = C.pct_ci(F[a].mean(axis=1) - F[b].mean(axis=1))
        lo_2, hi_2 = C.pct_ci(two_level(a, S[a]) - two_level(b, S[b]))
        lo_p, hi_p = C.pct_ci(two_level(a, S_shared) - two_level(b, S_shared))
        rows.append({"row": "pair", "arm": r["pair"], "arm_a": a, "arm_b": b,
                     "point_seed_mean_macro_f1": pt,
                     "review_only_ci_lo": lo_r, "review_only_ci_hi": hi_r,
                     "two_level_ci_lo": lo_2, "two_level_ci_hi": hi_2,
                     "two_level_paired_seed_ci_lo": lo_p, "two_level_paired_seed_ci_hi": hi_p,
                     "two_level_excludes_0": int(lo_2 > 0 or hi_2 < 0),
                     "table04_c1p_ci_lo": float(r["c1p_ci_lo"]),
                     "table04_c1p_ci_hi": float(r["c1p_ci_hi"]),
                     "width_ratio_two_level_over_review_only": (hi_2 - lo_2) / (hi_r - lo_r)})
    caveat = ("SENSITIVITY ONLY, not the primary seed-level interval: the seed level "
              "is a percentile bootstrap over 5 values, which under-covers (resampled seed-mean "
              "variance is (n-1)/n of s^2/n and the quantiles are normal, not t_4: about 0.63 "
              "of the t-based half-width for the seed component). Primary = t06 paired seed-t.")
    for r in rows:
        r["interval_role"] = "sensitivity only"
        r["caveat"] = caveat
    pred_files = [C.test_pred_file(f"{a}_text_pair", s) for a in arms for s in C.SEEDS]
    prov = C.provenance(__file__, PARAMS, PARAMS["review_seed"],
                        [TABLES / "04_encoder_pairs.csv", *pred_files])
    p = C.write_table("t09_two_level_bootstrap", rows, prov)
    for r in rows:
        print(f"{r['row']:4s} {r['arm']:45s} {r['point_seed_mean_macro_f1']:.4f} "
              f"review=[{r['review_only_ci_lo']:.4f},{r['review_only_ci_hi']:.4f}] "
              f"2lvl=[{r['two_level_ci_lo']:.4f},{r['two_level_ci_hi']:.4f}] "
              f"x{r['width_ratio_two_level_over_review_only']:.2f}")
    print("wrote", p)


if __name__ == "__main__":
    C.run_main(main)
