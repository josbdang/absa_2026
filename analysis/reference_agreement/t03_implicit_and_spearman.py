from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common as C
from absa_xai.metrics import cluster_bootstrap_statistic

PARAMS = {"item": "3", "B_main": C.B_R3, "B_extra": 2000, "seed": C.SEED_R3,
          "seed_second_stream": C.SEED_R3_SECOND_STREAM, "alpha": 0.05,
          "faithfulness_cell": "operator=mask, axis=comprehensiveness, kind=aopc",
          "plausibility_cell": "all_words, gold_length"}
TABLES = C.ROOT / "analysis" / "tables"


def banked(fname, contrast=None):
    out = {}
    for r in C.read_csv_rows(TABLES / fname):
        if contrast and r["contrast"] != contrast:
            continue
        out[(r["contrast"], r["stratum"], r["sub_label"])] = (
            float(r["point"]), float(r["ci_lo"]), float(r["ci_hi"]))
    return out


def two_stream_gap(rev_a, x_a, rev_b, x_b):
    ua, ia, Wa = C.cluster_count_matrix(rev_a, C.B_R3, C.SEED_R3)
    ub, ib, Wb = C.cluster_count_matrix(rev_b, C.B_R3, C.SEED_R3_SECOND_STREAM)
    ra = C.mean_replicates(Wa, ia, x_a)
    rb = C.mean_replicates(Wb, ib, x_b)
    lo, hi = C.pct_ci(ra - rb)
    return float(x_a.mean() - x_b.mean()), lo, hi


def partial_spearman(x, y, z):
    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([np.ones(len(x))] + [rankdata(c) for c in z.T])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    den = np.sqrt((ex ** 2).sum() * (ey ** 2).sum())
    return float((ex * ey).sum() / den) if den > 0 else float("nan")


def boot_stat(rev, fn, B):
    r = cluster_bootstrap_statistic(rev, fn, n_resamples=B, alpha=0.05, seed=C.SEED_R3)
    return r["point"], r["lo"], r["hi"]


def main() -> None:
    spans = C.load_spans()
    df = C.plausibility_frame(spans=spans)
    aopc = C.load_faith_aopc_comprehensiveness()
    rows = []
    t31 = banked("31_plausibility_gap.csv")
    t34 = banked("34_plausibility_faithfulness_correlation.csv")
    t21 = banked("21_random_control_separation.csv")
    t26 = banked("26_implicit_vs_explicit_gap.csv")

    for ref_set in C.REF_SETS:
        de, suf = C.subset(df, ref_set, "explicit")
        di, _ = C.subset(df, ref_set, "implicit")
        for e in C.EXPLAINERS:
            xe = (de[f"tf1_{e}_{suf}"] - de[f"tf1_random_{suf}"]).to_numpy()
            xi = (di[f"tf1_{e}_{suf}"] - di[f"tf1_random_{suf}"]).to_numpy()
            pt, lo, hi = two_stream_gap(de.review_id.to_numpy(), xe, di.review_id.to_numpy(), xi)
            r = {"family": "P3_plausibility_gap", "ref_set": ref_set,
                 "stratum": "explicit_minus_implicit", "explainer": e, "variant": "margin_gap",
                 "point": pt, "ci_lo": lo, "ci_hi": hi, "n_explicit": len(de),
                 "n_implicit": len(di), "B": C.B_R3,
                 "method": "two independent review-clustered streams (42 / 542), percentile"}
            if ref_set == "full":
                ref = t31[("P3", "explicit_minus_implicit", e)]
                r["banked_point"], r["banked_ci_lo"], r["banked_ci_hi"] = ref
                r["repro_abs_diff"] = max(abs(ref[0] - pt), abs(ref[1] - lo), abs(ref[2] - hi))
            rows.append(r)

    groups = C.groups_of([s["input_key_sha256"] for s in spans])
    gsize = {s["instance_id"]: len(groups[s["input_key_sha256"]]) for s in spans}
    fr = pd.DataFrame([{"instance_id": s["instance_id"], "review_id": int(s["review_id"]),
                        "stratum": "implicit" if s["is_implicit"] else "explicit",
                        "group_size": gsize[s["instance_id"]],
                        **{f"aopc_{e}": aopc[(s["instance_id"], e)]
                           for e in (*C.EXPLAINERS, "random")}} for s in spans])
    for ref_set in ("full", "unique_input"):
        f = fr if ref_set == "full" else fr[fr.group_size == 1]
        parts = {}
        for stratum in ("explicit", "implicit"):
            d = f[f.stratum == stratum]
            rev = d.review_id.to_numpy()
            u, inv, W = C.cluster_count_matrix(rev, C.B_R3, C.SEED_R3)
            for e in C.EXPLAINERS:
                x = (d[f"aopc_{e}"] - d["aopc_random"]).to_numpy()
                parts[(stratum, e)] = (rev, x)
                lo, hi = C.pct_ci(C.mean_replicates(W, inv, x))
                r = {"family": "F_faithfulness_margin", "ref_set": ref_set,
                     "stratum": stratum, "explainer": e, "variant": "comprehensiveness_aopc",
                     "point": float(x.mean()), "ci_lo": lo, "ci_hi": hi,
                     "n_explicit": len(d) if stratum == "explicit" else None,
                     "n_implicit": len(d) if stratum == "implicit" else None, "B": C.B_R3,
                     "method": "review-clustered percentile, seed 42 (95%)"}
                if ref_set == "full":
                    key = ("F1", "explicit", e) if stratum == "explicit" else ("F3e", "implicit", e)
                    r["banked_point"] = t21[key][0]
                    r["repro_abs_diff"] = abs(t21[key][0] - r["point"])
                rows.append(r)
        for e in C.EXPLAINERS:
            (ra_, xa), (rb_, xb) = parts[("explicit", e)], parts[("implicit", e)]
            pt, lo, hi = two_stream_gap(ra_, xa, rb_, xb)
            r = {"family": "F_faithfulness_margin", "ref_set": ref_set,
                 "stratum": "explicit_minus_implicit", "explainer": e,
                 "variant": "comprehensiveness_aopc_gap", "point": pt, "ci_lo": lo, "ci_hi": hi,
                 "n_explicit": len(xa), "n_implicit": len(xb), "B": C.B_R3,
                 "method": "two independent review-clustered streams (42 / 542), percentile"}
            if ref_set == "full":
                ref = t26[("F3", "explicit_minus_implicit", e)]
                r["banked_point"], r["banked_ci_lo"], r["banked_ci_hi"] = ref
                r["repro_abs_diff"] = max(abs(ref[0] - pt), abs(ref[1] - lo), abs(ref[2] - hi))
            rows.append(r)

    df = df.merge(fr[["instance_id"] + [f"aopc_{e}" for e in (*C.EXPLAINERS, "random")]],
                  on="instance_id", how="left")
    for ref_set in C.REF_SETS:
        for stratum in ("explicit", "implicit"):
            d, suf = C.subset(df, ref_set, stratum)
            ref_len = d["n_union"] if suf == "union" else d["n_gold"]
            share = (ref_len / d["n_words"]).to_numpy()
            nw = d["n_words"].to_numpy().astype(float)
            rev = d.review_id.to_numpy()
            main_B = C.B_R3 if stratum == "explicit" else PARAMS["B_extra"]
            for e in C.EXPLAINERS:
                x = d[f"tf1_{e}_{suf}"].to_numpy()
                y = d[f"aopc_{e}"].to_numpy()
                pt, lo, hi = boot_stat(rev, lambda idx, x=x, y=y: float(spearmanr(x[idx], y[idx])[0]),
                                       main_B)
                r = {"family": "C1_spearman", "ref_set": ref_set, "stratum": stratum,
                     "explainer": e, "variant": "instance_level", "point": pt, "ci_lo": lo,
                     "ci_hi": hi, "n_explicit": len(d) if stratum == "explicit" else None,
                     "n_implicit": len(d) if stratum == "implicit" else None, "B": main_B,
                     "method": "review-clustered percentile, exact per-replicate re-ranking",
                     "registered": "C1" if (stratum == "explicit" and ref_set == "full")
                     else "descriptive"}
                if ref_set == "full" and stratum == "explicit":
                    ref = t34[("C1", "explicit", e)]
                    r["banked_point"], r["banked_ci_lo"], r["banked_ci_hi"] = ref
                    r["repro_abs_diff"] = max(abs(ref[0] - pt), abs(ref[1] - lo), abs(ref[2] - hi))
                rows.append(r)
                Z = np.column_stack([nw, share])
                pt, lo, hi = boot_stat(rev, lambda idx, x=x, y=y, Z=Z: partial_spearman(
                    x[idx], y[idx], Z[idx]), PARAMS["B_extra"])
                rows.append({"family": "C1_partial", "ref_set": ref_set, "stratum": stratum,
                             "explainer": e, "variant": "partial_on_n_words_and_ref_share",
                             "point": pt, "ci_lo": lo, "ci_hi": hi,
                             "n_explicit": len(d) if stratum == "explicit" else None,
                             "n_implicit": len(d) if stratum == "implicit" else None,
                             "B": PARAMS["B_extra"],
                             "method": "rank residuals on [1, rank n_words, rank ref share]; "
                                       "review-clustered percentile", "registered": "descriptive"})
                xc = x - d[f"tf1_random_{suf}"].to_numpy()
                yc = y - d["aopc_random"].to_numpy()
                pt, lo, hi = boot_stat(rev, lambda idx, x=xc, y=yc: float(spearmanr(x[idx], y[idx])[0]),
                                       PARAMS["B_extra"])
                rows.append({"family": "C1_control_subtracted", "ref_set": ref_set,
                             "stratum": stratum, "explainer": e,
                             "variant": "spearman_of_minus_random_quantities", "point": pt,
                             "ci_lo": lo, "ci_hi": hi,
                             "n_explicit": len(d) if stratum == "explicit" else None,
                             "n_implicit": len(d) if stratum == "implicit" else None,
                             "B": PARAMS["B_extra"], "method": "review-clustered percentile",
                             "registered": "descriptive"})
            if ref_set == "union_of_spans":
                agg = d.groupby("group_key").agg(
                    review_id=("review_id", "min"),
                    **{f"tf1_{e}": (f"tf1_{e}_union", "mean") for e in C.EXPLAINERS},
                    **{f"aopc_{e}": (f"aopc_{e}", "mean") for e in C.EXPLAINERS}).reset_index()
                grev = agg.review_id.to_numpy()
                for e in C.EXPLAINERS:
                    x, y = agg[f"tf1_{e}"].to_numpy(), agg[f"aopc_{e}"].to_numpy()
                    pt, lo, hi = boot_stat(grev, lambda idx, x=x, y=y: float(
                        spearmanr(x[idx], y[idx])[0]), main_B)
                    rows.append({"family": "C1_spearman", "ref_set": ref_set,
                                 "stratum": stratum, "explainer": e, "variant": "group_level",
                                 "point": pt, "ci_lo": lo, "ci_hi": hi,
                                 "n_explicit": len(agg) if stratum == "explicit" else None,
                                 "n_implicit": len(agg) if stratum == "implicit" else None,
                                 "B": main_B, "method": "one point per identical-input group "
                                 "(sibling means); clustered on the group's review (the 1 "
                                 "cross-review group takes its smallest review id)",
                                 "registered": "descriptive"})
            print("C1 done", ref_set, stratum, flush=True)
    worst = max((r.get("repro_abs_diff") or 0.0) for r in rows)
    if worst > 1e-9:
        bad = [(r["family"], r["stratum"], r["explainer"], r["repro_abs_diff"]) for r in rows
               if (r.get("repro_abs_diff") or 0) > 1e-9]
        raise AssertionError(f"reproduction of banked the explanation audit numbers failed: {bad}")
    prov = C.provenance(__file__, PARAMS, C.SEED_R3,
                        [C.SPANS_JSONL, C.R3_ATTR, C.R3_ROWS / "faithfulness.csv"])
    p = C.write_table("t03_implicit_and_spearman", rows, prov,
                      {"banked_reproduction_max_abs_diff": worst})
    for r in rows:
        print(f"{r['family']:22s} {r['ref_set']:15s} {r['stratum']:24s} {r['explainer']:5s} "
              f"{r['variant']:36s} {r['point']:.4f} [{r['ci_lo']:.4f},{r['ci_hi']:.4f}]")
    print("banked reproduction max abs diff", worst)
    print("wrote", p)


if __name__ == "__main__":
    C.run_main(main)
