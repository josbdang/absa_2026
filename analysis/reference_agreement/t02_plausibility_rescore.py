from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common as C

PARAMS = {"item": "2", "B": C.B_R3, "seed": C.SEED_R3, "alpha": 0.05,
          "cell": "evaluated_set=all_words, k_rule=gold_length, has_gold==1",
          "methods": ["lime", "shap", "ig", "random"], "ref_sets": list(C.REF_SETS)}
TABLES = C.ROOT / "analysis" / "tables"


def reproduce_rows(df: pd.DataFrame) -> dict:
    ref = C.load_plausibility_primary()
    n_cmp, max_diff, n_mismatch = 0, 0.0, 0
    ids = set(df.instance_id)
    for (iid, e), r in ref.items():
        if not r["has_gold"]:
            if iid in ids:
                raise AssertionError(f"{iid}: the explanation audit has_gold=0 but the artefact locates a span")
    by_id = df.set_index("instance_id")
    for (iid, e), r in ref.items():
        if not r["has_gold"]:
            continue
        if iid not in by_id.index:
            raise AssertionError(f"{iid}: the explanation audit has a locatable span the artefact does not")
        row = by_id.loc[iid]
        if int(r["n_gold"]) != int(row["n_gold"]):
            raise AssertionError(f"{iid}: n_gold {r['n_gold']} != {row['n_gold']}")
        d = abs(float(r["token_f1"]) - float(row[f"tf1_{e}_full"]))
        max_diff = max(max_diff, d)
        n_mismatch += int(d > 1e-12)
        n_cmp += 1
    n_ref_gold = sum(1 for r in ref.values() if r["has_gold"]) // 4
    if n_ref_gold != len(df):
        raise AssertionError(f"locatable instances: the explanation audit {n_ref_gold} vs artefact {len(df)}")
    return {"rows_compared": n_cmp, "rows_mismatched_gt_1e-12": n_mismatch,
            "max_abs_diff": max_diff}


def paper_values() -> dict:
    out = {}
    for r in C.read_csv_rows(TABLES / "28b_absolute_levels.csv"):
        out[("abs", r["stratum"], r["explainer"])] = float(r["token_f1_mean"])
    for f in ("28_plausibility_explicit.csv", "29_plausibility_implicit.csv"):
        for r in C.read_csv_rows(TABLES / f):
            out[("margin", r["stratum"], r["sub_label"])] = (
                float(r["point"]), float(r["ci_lo"]), float(r["ci_hi"]))
    return out


def main() -> None:
    df = C.plausibility_frame()
    repro = reproduce_rows(df)
    if repro["rows_mismatched_gt_1e-12"]:
        raise AssertionError(f"reproduction failed: {repro}")
    paper = paper_values()
    rows = []
    for ref_set in C.REF_SETS:
        for stratum in ("explicit", "implicit"):
            d, suf = C.subset(df, ref_set, stratum)
            rev = d.review_id.to_numpy()
            C.assert_matches_registered(rev, d[f"tf1_lime_{suf}"].to_numpy(), seed=C.SEED_R3)
            uniq, inv, W = C.cluster_count_matrix(rev, C.B_R3, C.SEED_R3)
            rnd = d[f"tf1_random_{suf}"].to_numpy()
            for m in PARAMS["methods"]:
                x = d[f"tf1_{m}_{suf}"].to_numpy()
                diff = x - rnd
                reps = C.mean_replicates(W, inv, diff)
                lo, hi = C.pct_ci(reps) if m != "random" else (0.0, 0.0)
                r = {"ref_set": ref_set, "stratum": stratum, "method": m,
                     "is_control": int(m == "random"),
                     "n_instances": len(d), "n_reviews": len(uniq),
                     "n_input_groups": d.group_key.nunique(),
                     "n_instances_reference_changed": int((d.n_union != d.n_gold).sum())
                     if ref_set == "union_of_spans" else 0,
                     "mean_reference_len": float(d[f"n_{'union' if suf == 'union' else 'gold'}"].mean()),
                     "mean_token_f1": float(x.mean()), "sd_token_f1": float(x.std(ddof=1)),
                     "random_mean_token_f1": float(rnd.mean()),
                     "analytic_chance_mean": float(d[f"chance_{suf}"].mean()),
                     "margin_vs_random": float(diff.mean()),
                     "margin_ci_lo": lo, "margin_ci_hi": hi,
                     "ci_method": "review-clustered percentile bootstrap, B=20000, seed 42, "
                                  "review id int (the explanation audit convention)",
                     "registered": "P1/P1i (reproduced)" if ref_set == "full" else
                                   "descriptive, undeclared"}
                if ref_set == "full":
                    pa = paper.get(("abs", stratum, m))
                    r["paper_mean_token_f1"] = pa
                    r["repro_abs_diff_mean"] = None if pa is None else abs(pa - r["mean_token_f1"])
                    pm = paper.get(("margin", stratum, m))
                    if pm is not None:
                        r["paper_margin"], r["paper_ci_lo"], r["paper_ci_hi"] = pm
                        r["repro_abs_diff_margin"] = abs(pm[0] - r["margin_vs_random"])
                        r["repro_abs_diff_ci"] = max(abs(pm[1] - lo), abs(pm[2] - hi))
                rows.append(r)
    for stratum in ("explicit", "implicit"):
        d = df[df.stratum == stratum]
        agg = d.groupby("group_key").agg(
            review_id=("review_id", "min"), n_union=("n_union", "first"),
            **{f"tf1_{m}": (f"tf1_{m}_union", "mean") for m in PARAMS["methods"]},
            chance=("chance_union", "mean")).reset_index()
        rev = agg.review_id.to_numpy()
        uniq, inv, W = C.cluster_count_matrix(rev, C.B_R3, C.SEED_R3)
        rnd = agg["tf1_random"].to_numpy()
        for m in PARAMS["methods"]:
            x = agg[f"tf1_{m}"].to_numpy()
            lo, hi = C.pct_ci(C.mean_replicates(W, inv, x - rnd)) if m != "random" else (0.0, 0.0)
            rows.append({"ref_set": "union_of_spans_group_level", "stratum": stratum,
                         "method": m, "is_control": int(m == "random"),
                         "n_instances": int(len(d)), "n_reviews": len(uniq),
                         "n_input_groups": len(agg),
                         "mean_reference_len": float(agg.n_union.mean()),
                         "mean_token_f1": float(x.mean()), "sd_token_f1": float(x.std(ddof=1)),
                         "random_mean_token_f1": float(rnd.mean()),
                         "analytic_chance_mean": float(agg.chance.mean()),
                         "margin_vs_random": float((x - rnd).mean()),
                         "margin_ci_lo": lo, "margin_ci_hi": hi,
                         "ci_method": "one point per identical-input group (sibling mean); "
                                      "review-clustered percentile, B=20000, seed 42 (the one "
                                      "cross-review group takes its smallest review id)",
                         "registered": "descriptive sensitivity (independent code review)"})
    for r in rows:
        if r["ref_set"].startswith("union_of_spans"):
            r["note"] = ("raw union token-F1 is NOT comparable with raw full-set token-F1 (k and "
                         "the chance level rise with the union); read the margin or kappa")
    worst = max((r.get("repro_abs_diff_margin") or 0) for r in rows)
    worst_ci = max((r.get("repro_abs_diff_ci") or 0) for r in rows)
    worst_abs = max((r.get("repro_abs_diff_mean") or 0) for r in rows)
    if max(worst, worst_ci, worst_abs) > 1e-9:
        raise AssertionError(f"paper reproduction off: margin {worst}, ci {worst_ci}, "
                             f"abs {worst_abs}")
    prov = C.provenance(__file__, PARAMS, C.SEED_R3,
                        [C.SPANS_JSONL, C.R3_ATTR, C.R3_ROWS / "plausibility.csv"])
    p = C.write_table("t02_plausibility_rescore", rows, prov,
                      {"row_reproduction_vs_R3_plausibility_csv": repro,
                       "paper_reproduction_max_abs_diff": {"margin": worst, "ci": worst_ci,
                                                           "abs_mean": worst_abs}})
    for r in rows:
        print(f"{r['ref_set']:15s} {r['stratum']:9s} {r['method']:7s} n={r['n_instances']:5d} "
              f"F={r['mean_token_f1']:.4f} rand={r['random_mean_token_f1']:.4f} "
              f"chance={r['analytic_chance_mean']:.4f} margin={r['margin_vs_random']:.4f} "
              f"[{r['margin_ci_lo']:.4f},{r['margin_ci_hi']:.4f}]")
    print("repro", repro, "paper max diff", worst, worst_ci, worst_abs)
    print("wrote", p)


if __name__ == "__main__":
    C.run_main(main)
