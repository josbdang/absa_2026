"""        kappa = (F - F_rand) / (1 - F_rand)
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common as C

PARAMS = {"item": "5", "revision": "two footings", "B": C.B_R3, "seed": C.SEED_R3,
          "seed_second_stream": C.SEED_R3_SECOND_STREAM, "alpha": 0.05,
          "form": "(mean F - mean F_rand) / (1 - mean F_rand), per replicate",
          "resample_unit": "review", "footings": ["all_words", "aspect_excluded"]}


def kappa(F, R):
    return (F - R) / (1 - R)


def methods_on(footing):
    return [m for m in (*C.EXPLAINERS, *C.METHODS_BASE) if footing in C.METHOD_FOOTINGS[m]]


def main() -> None:
    df = C.plausibility_frame()
    rows = []
    for ref_set in C.REF_SETS:
        for footing in PARAMS["footings"]:
            reps = {}
            frames = {}
            for stratum in ("explicit", "implicit"):
                d0, suf = C.subset(df, ref_set, stratum)
                rcol, _ = C.score_col("random", suf, footing)
                d = d0[d0[rcol].notna()]
                frames[stratum] = (d, suf, rcol)
                rev = d.review_id.to_numpy()
                seeds = [(C.SEED_R3, "primary")]
                if stratum == "implicit":
                    seeds.append((C.SEED_R3_SECOND_STREAM, "diff"))
                for stream_seed, tag in seeds:
                    u, inv, W = C.cluster_count_matrix(rev, C.B_R3, stream_seed)
                    rR = C.mean_replicates(W, inv, d[rcol].to_numpy(dtype=float))
                    for m in methods_on(footing):
                        col, _ = C.score_col(m, suf, footing)
                        rF = C.mean_replicates(W, inv, d[col].to_numpy(dtype=float))
                        reps[(stratum, m, tag)] = kappa(rF, rR)
                        if tag == "diff":
                            continue
                        F = float(d[col].mean())
                        R = float(d[rcol].mean())
                        ch = float(d[C.chance_col(suf, footing)].mean())
                        lo, hi = C.pct_ci(reps[(stratum, m, tag)])
                        rows.append({"ref_set": ref_set, "footing": footing,
                                     "stratum": stratum, "method": m,
                                     "kind": "explainer" if m in C.EXPLAINERS else "baseline",
                                     "n_instances": len(d), "n_reviews": len(u),
                                     "mean_F": F, "mean_F_rand": R, "analytic_chance": ch,
                                     "margin": F - R, "attainable_range": 1 - R,
                                     "kappa": kappa(F, R), "kappa_ci_lo": lo, "kappa_ci_hi": hi,
                                     "kappa_vs_chance": kappa(F, ch),
                                     "ci_method": "review-clustered percentile, B=20000, seed 42"})
            for m in methods_on(footing):
                (de, suf, rcol), (di, _, _) = frames["explicit"], frames["implicit"]
                col, _ = C.score_col(m, suf, footing)
                ke = kappa(de[col].mean(), de[rcol].mean())
                ki = kappa(di[col].mean(), di[rcol].mean())
                lo, hi = C.pct_ci(reps[("explicit", m, "primary")] - reps[("implicit", m, "diff")])
                rows.append({"ref_set": ref_set, "footing": footing,
                             "stratum": "explicit_minus_implicit", "method": m,
                             "kind": "explainer" if m in C.EXPLAINERS else "baseline",
                             "n_instances": len(de) + len(di), "kappa": float(ke - ki),
                             "kappa_ci_lo": lo, "kappa_ci_hi": hi,
                             "ci_method": "two independent review-clustered streams (42 / 542)"})
    prov = C.provenance(__file__, PARAMS, C.SEED_R3, [C.SPANS_JSONL, C.R3_ATTR,
                                                      C.vader_lexicon_path()])
    p = C.write_table("t05_chance_corrected", rows, prov)
    for r in rows:
        print(f"{r['ref_set']:15s} {r['footing']:16s} {r['stratum']:24s} {r['method']:22s} "
              f"kappa={r['kappa']:.4f} [{r['kappa_ci_lo']:.4f},{r['kappa_ci_hi']:.4f}]"
              + (f" vs_chance={r['kappa_vs_chance']:.4f}" if "kappa_vs_chance" in r else ""))
    print("wrote", p)


if __name__ == "__main__":
    C.run_main(main)
