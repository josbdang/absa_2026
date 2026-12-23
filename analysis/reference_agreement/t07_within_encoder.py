from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common as C
from absa_xai.metrics import macro_f1, mcnemar_exact

ARM_A = "roberta-base_ce_text_pair"
ARM_B = "roberta-base_ce_text_pair_doclevel"
PARAMS = {"item": "7", "B": C.B_R3, "seed": C.SEED_R3, "alpha": 0.05, "arm_aspect": ARM_A,
          "arm_withheld": ARM_B, "mcnemar": "exact, two-sided"}


def hp_parity() -> dict:
    diffs = set()
    for s in C.SEEDS:
        a = json.loads((C.R1 / "headline" / "runs" / f"{ARM_A}_seed{s}.json").read_text())["config"]
        b = json.loads((C.R1 / "doclevel" / "runs" / f"{ARM_B}_seed{s}.json").read_text())["config"]
        diffs |= {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    if diffs != {"aspect_input"}:
        raise AssertionError(f"hp parity: differing config keys {sorted(diffs)}")
    return {"config_keys_differing": sorted(diffs)}


def contrast(split: str) -> list[dict]:
    if split == "test":
        fa = [C.R1_TEST_PREDS / f"{ARM_A}_seed{s}.csv" for s in C.SEEDS]
        fb = [C.R1_TEST_PREDS / f"{ARM_B}_seed{s}.csv" for s in C.SEEDS]
    else:
        fa = [C.R1_VAL_ASPECT_PREDS / f"{ARM_A}_seed{s}.csv" for s in C.SEEDS]
        fb = [C.R1_VAL_DOCLEVEL_PREDS / f"{ARM_B}_seed{s}.csv" for s in C.SEEDS]
    A = [C.load_preds(f) for f in fa]
    B = [C.load_preds(f) for f in fb]
    ids = A[0]["instance_id"]
    for p in A + B:
        if list(p["instance_id"]) != list(ids) or not np.array_equal(p["gold"], A[0]["gold"]):
            raise AssertionError(f"{split}: instance order or gold differs across files")
    y = A[0]["gold"]
    if split == "test":
        rid = np.array([int(r) for r in A[0]["review_id"]])
    else:
        vmap = {r["instance_id"]: int(r["review_id"]) for r in C.read_csv_rows(C.VAL_CSV)}
        rid = np.array([vmap[i] for i in ids])
    rows = []
    fa_s, fb_s = [], []
    for s, pa, pb in zip(C.SEEDS, A, B):
        a1, b1 = macro_f1(y, pa["pred"]), macro_f1(y, pb["pred"])
        mc = mcnemar_exact(pa["pred"] == y, pb["pred"] == y, alternative="two-sided")
        fa_s.append(a1)
        fb_s.append(b1)
        rows.append({"split": split, "row": "per_seed", "seed": s, "n_instances": len(y),
                     "n_reviews": len(set(rid.tolist())), "f1_aspect": a1, "f1_withheld": b1,
                     "delta": a1 - b1, "mcnemar_b": mc.b, "mcnemar_c": mc.c,
                     "mcnemar_p": mc.p_value})
    C.assert_fast_macro_f1(y, A[0]["pred"], rid, seed=C.SEED_R3)
    uniq, inv, W = C.cluster_count_matrix(rid, C.B_R3, C.SEED_R3)
    Wf = W.astype(np.float64)
    ra = np.mean([C.macro_f1_from_conf(Wf @ C.review_confusions(y, p["pred"], inv, len(uniq)))
                  for p in A], axis=0)
    rb = np.mean([C.macro_f1_from_conf(Wf @ C.review_confusions(y, p["pred"], inv, len(uniq)))
                  for p in B], axis=0)
    lo, hi = C.pct_ci(ra - rb)
    d = np.array(fa_s) - np.array(fb_s)
    m, sd, tlo, thi = C.t_interval(d)
    rows.append({"split": split, "row": "summary", "seed": "42-46", "n_instances": len(y),
                 "n_reviews": len(uniq),
                 "f1_aspect": float(np.mean(fa_s)), "f1_aspect_sd": float(np.std(fa_s, ddof=1)),
                 "f1_withheld": float(np.mean(fb_s)),
                 "f1_withheld_sd": float(np.std(fb_s, ddof=1)),
                 "delta": m, "delta_sd_over_seeds": sd,
                 "clustered_ci95_lo": lo, "clustered_ci95_hi": hi,
                 "clustered_ci_method": "review-clustered, seed-averaged inside replicate, "
                                        "B=20000, seed 42",
                 "seed_t95_lo": tlo, "seed_t95_hi": thi,
                 "mcnemar_p_max_over_seeds": max(r["mcnemar_p"] for r in rows),
                 "registered": "no -- descriptive; declared C7 is champion vs "
                               "withheld"})
    return rows


def main() -> None:
    parity = hp_parity()
    rows = contrast("test") + contrast("val")
    for r in rows:
        r["hp_config_keys_differing"] = parity["config_keys_differing"]
    inputs = [C.R1_TEST_PREDS / f"{a}_seed{s}.csv" for a in (ARM_A, ARM_B) for s in C.SEEDS]
    inputs += [C.R1_VAL_ASPECT_PREDS / f"{ARM_A}_seed{s}.csv" for s in C.SEEDS]
    inputs += [C.R1_VAL_DOCLEVEL_PREDS / f"{ARM_B}_seed{s}.csv" for s in C.SEEDS]
    inputs += [C.R1 / "headline" / "runs" / f"{ARM_A}_seed{s}.json" for s in C.SEEDS]
    inputs += [C.R1 / "doclevel" / "runs" / f"{ARM_B}_seed{s}.json" for s in C.SEEDS]
    prov = C.provenance(__file__, PARAMS, C.SEED_R3, inputs + [C.VAL_CSV])
    p = C.write_table("t07_within_encoder", rows, prov, {"hp_parity": parity})
    for r in rows:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()
               if k in ("split", "row", "seed", "f1_aspect", "f1_withheld", "delta",
                        "mcnemar_b", "mcnemar_c", "mcnemar_p", "clustered_ci95_lo",
                        "clustered_ci95_hi", "seed_t95_lo", "seed_t95_hi")})
    print("wrote", p)


if __name__ == "__main__":
    C.run_main(main)
