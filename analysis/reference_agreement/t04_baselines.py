"""BASELINES
  proximity              score = -(word distance to the nearest word of the located aspect
                         occurrence, encoding.locate_span); aspect-excluded footing.
  proximity_incl_aspect  the same with the aspect words at distance 0; all-words footing.
  lexicon_vader          |mean valence| in the VADER lexicon (Hutto & Gilbert 2014,
                         `hutto2014vader`), VADER's own strip-punctuation + lower-case lookup,
                         no modifier rules; both footings.
  IMPLICIT / unlocatable aspect: proximity is all-tied, i.e. exactly the uniform chance level.
  TIES: exact expectation under uniform random tie-breaking.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common as C

PARAMS = {"item": "4", "revision": " like-for-like footings", "B": C.B_R3,
          "seed": C.SEED_R3, "alpha": 0.05, "baselines": list(C.METHODS_BASE),
          "footings": {"aspect_excluded": "primary", "all_words": "sensitivity"},
          "lexicon": "VADER vader_lexicon.txt (vaderSentiment)",
          "tie_rule": "exact expectation under uniform random tie-breaking",
          "baseline_comparator": "analytic chance |ref|/|candidates| (primary); random (MC)"}
PAIRS = (("aspect_excluded", "proximity"), ("aspect_excluded", "lexicon_vader"),
         ("all_words", "proximity_incl_aspect"), ("all_words", "lexicon_vader"))
REVIEW_FIGURES = {"ig": 0.2331, "lime": 0.3218, "proximity": 0.2135}


def reproduce_maskable(df) -> dict:
    ref = C.load_plausibility_cell("maskable")
    by = df.set_index("instance_id")
    n_cmp = n_bad = 0
    for (iid, e), r in ref.items():
        if not r["has_gold"]:
            continue
        row = by.loc[iid]
        if int(r["n_evaluated"]) != int(row["n_cand_noasp"]):
            raise AssertionError(f"{iid}: the explanation audit maskable n_evaluated {r['n_evaluated']} != "
                                 f"extracted non-aspect candidates {row['n_cand_noasp']}")
        mine = row[f"tf1_{e}_full_noasp"]
        theirs = r["token_f1"]
        if (theirs != theirs) or theirs is None:
            if mine is not None and mine == mine:
                raise AssertionError(f"{iid}/{e}: the explanation audit undefined, mine {mine}")
            continue
        n_cmp += 1
        n_bad += int(abs(float(theirs) - float(mine)) > 1e-12)
    if n_bad:
        raise AssertionError(f"maskable reproduction: {n_bad} of {n_cmp} rows differ")
    return {"rows_compared": n_cmp, "rows_mismatched": n_bad}


def main() -> None:
    from importlib.metadata import version
    df = C.plausibility_frame()
    repro = reproduce_maskable(df)
    rows = []
    for ref_set in C.REF_SETS:
        for stratum in ("explicit", "implicit"):
            d0, suf = C.subset(df, ref_set, stratum)
            for footing in ("aspect_excluded", "all_words"):
                rcol, _ = C.score_col("random", suf, footing)
                d = d0[d0[rcol].notna()]
                rev = d.review_id.to_numpy()
                u, inv, W = C.cluster_count_matrix(rev, C.B_R3, C.SEED_R3)
                rnd = d[rcol].to_numpy(dtype=float)
                chance = d[C.chance_col(suf, footing)].to_numpy(dtype=float)
                common = {"ref_set": ref_set, "stratum": stratum, "footing": footing,
                          "footing_role": PARAMS["footings"][footing],
                          "n_instances": len(d), "n_reviews": len(u),
                          "n_dropped_ref_inside_aspect": int(len(d0) - len(d)),
                          "n_aspect_not_located": int((d.aspect_located == 0).sum()),
                          "share_gold_overlaps_aspect": float(d.gold_overlaps_aspect.mean()),
                          "share_with_ge1_lexicon_hit": float((d.n_lexicon_hits > 0).mean()),
                          "analytic_chance_mean": float(chance.mean()),
                          "random_mean_token_f1": float(rnd.mean())}

                def ci(x):
                    return C.pct_ci(C.mean_replicates(W, inv, x))

                for e in C.EXPLAINERS:
                    col, fe = C.score_col(e, suf, footing)
                    y = d[col].to_numpy(dtype=float)
                    lo, hi = ci(y - rnd)
                    rows.append({**common, "contrast": "explainer_vs_random", "method": e,
                                 "minus": "random", "method_footing": fe,
                                 "minus_footing": footing, "mean_token_f1": float(y.mean()),
                                 "point": float((y - rnd).mean()), "ci_lo": lo, "ci_hi": hi})
                for fb, b in PAIRS:
                    if fb != footing:
                        continue
                    bcol, bf = C.score_col(b, suf, footing)
                    x = d[bcol].to_numpy(dtype=float)
                    for comp, ref_arr, lab in (("baseline_vs_chance", chance, "analytic_chance"),
                                               ("baseline_vs_random", rnd, "random")):
                        lo, hi = ci(x - ref_arr)
                        rows.append({**common, "contrast": comp, "method": b, "minus": lab,
                                     "method_footing": bf, "minus_footing": footing,
                                     "mean_token_f1": float(x.mean()),
                                     "point": float((x - ref_arr).mean()), "ci_lo": lo,
                                     "ci_hi": hi,
                                     "note": "primary baseline comparator (exact vs exact)"
                                     if lab == "analytic_chance" else
                                     "random is a 5-draw Monte-Carlo control"})
                    for e in C.EXPLAINERS:
                        col, fe = C.score_col(e, suf, footing)
                        if fe != bf:
                            raise AssertionError(f"{e} footing {fe} != {b} footing {bf}")
                        y = d[col].to_numpy(dtype=float)
                        lo, hi = ci(y - x)
                        asp = (float(d[f"aspshare_{e}_{suf}"].mean())
                               if footing == "all_words" else 0.0)
                        rows.append({**common, "contrast": "explainer_minus_baseline",
                                     "method": e, "minus": b, "method_footing": fe,
                                     "minus_footing": bf,
                                     "primary": int(footing == "aspect_excluded"),
                                     "mean_token_f1": float(y.mean()),
                                     "baseline_mean_token_f1": float(x.mean()),
                                     "explainer_topk_share_on_aspect_words": asp,
                                     "point": float((y - x).mean()), "ci_lo": lo, "ci_hi": hi})
    for r in rows:
        if r["contrast"] == "explainer_minus_baseline" and r["method_footing"] != r["minus_footing"]:
            raise AssertionError("candidate-set mismatch in an explainer_minus_baseline row")
    chk = {}
    for r in rows:
        if (r["ref_set"], r["stratum"], r["footing"]) == ("full", "explicit", "aspect_excluded"):
            if r["contrast"] == "explainer_vs_random":
                chk[r["method"]] = r["mean_token_f1"]
            if r["contrast"] == "baseline_vs_chance" and r["method"] == "proximity":
                chk["proximity"] = r["mean_token_f1"]
    for k, v in REVIEW_FIGURES.items():
        if abs(chk[k] - v) > 5e-5:
            raise AssertionError(f"review figure {k}: {chk[k]} vs {v}")
    prov = C.provenance(__file__, PARAMS, C.SEED_R3,
                        [C.SPANS_JSONL, C.R3_ATTR, C.R3_ROWS / "plausibility.csv",
                         C.vader_lexicon_path()])
    p = C.write_table("t04_baselines", rows, prov,
                      {"vaderSentiment_version": version("vaderSentiment"),
                       "vader_lexicon_sha256": C.sha256_file(C.vader_lexicon_path()),
                       "maskable_reproduction": repro,
                       "review_B1_figures_reproduced": chk})
    for r in rows:
        if r["contrast"] in ("explainer_minus_baseline", "baseline_vs_chance"):
            print(f"{r['ref_set']:15s} {r['stratum']:9s} {r['footing']:16s} {r['contrast']:24s} "
                  f"{r['method']:22s} - {r['minus']:22s} F={r['mean_token_f1']:.4f} "
                  f"d={r['point']:.4f} [{r['ci_lo']:.4f},{r['ci_hi']:.4f}]")
    print("maskable repro", repro, "review figures", chk)
    print("wrote", p)


if __name__ == "__main__":
    C.run_main(main)
