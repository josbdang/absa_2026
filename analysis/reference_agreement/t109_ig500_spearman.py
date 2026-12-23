from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common as C
from absa_xai.metrics import cluster_bootstrap_statistic

RL = C.ROOT / "runs" / "ig500_category_eval" / "arms" / "original_s42" / "rows"
T71 = C.ROOT / "analysis" / "tables" / "71_implicit_and_spearman.csv"
PARAMS = {"item": "IG-500 Spearman", "explainer": "ig (500 steps, ig500_category_eval original_s42)",
          "B_explicit": C.B_R3, "B_implicit": 2000, "seed": C.SEED_R3,
          "estimator": "t03 C1_spearman instance_level"}


def frame(rows_dir: Path, spans) -> pd.DataFrame:
    p = pd.read_csv(rows_dir / "plausibility.csv",
                    usecols=["instance_id", "explainer", "evaluated_set", "k_rule", "token_f1",
                             "has_gold"])
    p = p[(p.explainer == "ig") & (p.evaluated_set == "all_words") & (p.k_rule == "gold_length")
          & (p.has_gold == 1)][["instance_id", "token_f1"]]
    f = pd.read_csv(rows_dir / "faithfulness.csv",
                    usecols=["instance_id", "explainer", "operator", "axis", "kind", "value"])
    f = f[(f.explainer == "ig") & (f.operator == "mask") & (f.axis == "comprehensiveness")
          & (f.kind == "aopc")][["instance_id", "value"]].rename(columns={"value": "aopc"})
    if f.instance_id.duplicated().any() or p.instance_id.duplicated().any():
        raise RuntimeError("duplicate rows")
    groups = C.groups_of([s["input_key_sha256"] for s in spans])
    gsize = {s["instance_id"]: len(groups[s["input_key_sha256"]]) for s in spans}
    meta = pd.DataFrame([{"instance_id": s["instance_id"], "review_id": int(s["review_id"]),
                          "stratum": "implicit" if s["is_implicit"] else "explicit",
                          "group_size": gsize[s["instance_id"]]} for s in spans])
    d = p.merge(f, on="instance_id", how="inner", validate="1:1").merge(
        meta, on="instance_id", how="left", validate="1:1")
    if len(d) != len(p) or d.review_id.isna().any():
        raise RuntimeError("instance sets disagree")
    return d


def spearman_rows(d: pd.DataFrame, tag: str) -> list[dict]:
    out = []
    for ref_set in ("full", "unique_input"):
        for stratum in ("explicit", "implicit"):
            s = d[d.stratum == stratum]
            if ref_set == "unique_input":
                s = s[s.group_size == 1]
            x, y, rev = s.token_f1.to_numpy(), s.aopc.to_numpy(), s.review_id.to_numpy()
            B = C.B_R3 if stratum == "explicit" else PARAMS["B_implicit"]
            r = cluster_bootstrap_statistic(
                rev, lambda idx: float(spearmanr(x[idx], y[idx])[0]), n_resamples=B,
                alpha=0.05, seed=C.SEED_R3)
            out.append({"family": "C1_spearman", "source": tag, "ref_set": ref_set,
                        "stratum": stratum, "explainer": "ig", "variant": "instance_level",
                        "point": r["point"], "ci_lo": r["lo"], "ci_hi": r["hi"],
                        "n": len(s), "B": B,
                        "method": "review-clustered percentile, exact per-replicate re-ranking"})
            print(tag, ref_set, stratum, len(s), r["point"], r["lo"], r["hi"], flush=True)
    return out


def main() -> None:
    spans = C.load_spans()
    r50 = spearman_rows(frame(C.R3_ROWS, spans), "ig50_r3")
    t71 = {(r["ref_set"], r["stratum"]): r for r in C.read_csv_rows(T71)
           if r["family"] == "C1_spearman" and r["explainer"] == "ig"
           and r["variant"] == "instance_level"}
    worst = 0.0
    for r in r50:
        b = t71[(r["ref_set"], r["stratum"])]
        r["t71_point"], r["t71_ci_lo"], r["t71_ci_hi"] = (float(b["point"]), float(b["ci_lo"]),
                                                          float(b["ci_hi"]))
        r["repro_abs_diff"] = max(abs(r["point"] - r["t71_point"]),
                                  abs(r["ci_lo"] - r["t71_ci_lo"]),
                                  abs(r["ci_hi"] - r["t71_ci_hi"]))
        worst = max(worst, r["repro_abs_diff"])
    print("IG-50 reproduction max |diff|", worst)
    if worst > 1e-9:
        raise AssertionError(f"IG-50 reproduction failed: {worst}")
    d500 = frame(RL, spans)
    r500 = spearman_rows(d500, "ig500_ig500_category_eval_original_s42")
    for r in r500:
        b = t71[(r["ref_set"], r["stratum"])]
        r["t71_point"], r["t71_ci_lo"], r["t71_ci_hi"] = (float(b["point"]), float(b["ci_lo"]),
                                                          float(b["ci_hi"]))
        r["n_t71"] = int(b["n_explicit"] or b["n_implicit"])
    f = pd.read_csv(RL / "faithfulness.csv", nrows=1)
    rl_cfg, rl_code = f.prov_config_hash[0], f.prov_code_hash[0]
    prov = C.provenance(__file__, PARAMS, C.SEED_R3,
                        [C.SPANS_JSONL, RL / "faithfulness.csv", RL / "plausibility.csv",
                         C.R3_ROWS / "faithfulness.csv", C.R3_ROWS / "plausibility.csv"])
    for r in r500:
        r["src_round_ig500"] = "runs/ig500_category_eval arm original_s42"
        r["src_ig500_config_hash"], r["src_ig500_code_hash"] = rl_cfg, rl_code
        r["src_round_ig50"] = "runs/explanation_audit (table 71)"
    C.TABLE_DIR = C.ROOT / "analysis" / "tables"
    p = C.write_table("109_ig500_spearman", r500, prov,
                      {"ig50_reproduction_max_abs_diff": worst,
                       "ig50_reproduction_rows": r50})
    dest = C.ROOT / "analysis" / "tables"
    print("wrote", dest / "109_ig500_spearman.csv")


if __name__ == "__main__":
    C.run_main(main)
