from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common as C
from absa_xai.explain import top_k

RULE = ("pool: locatable gold, unique input (group size 1), 8<=n_words<=30, champion seed-42 "
        "prediction correct; q = mean(LIME,SHAP,IG token-F1 at gold length, all words). "
        "E: explicit, min |q - median_q(all explicit)| (rounded to 1e-9), ties |n_words - median n_words(all "
        "explicit)| then instance_id. I: same within implicit. F: explicit pool with all three "
        "token-F1 = 0, max mean AOPC comprehensiveness (mask, hard) over the three explainers, "
        "ties instance_id.")
PARAMS = {"item": "8", "rule": RULE, "min_words": 8, "max_words": 30}


def main() -> None:
    spans = C.load_spans()
    by_id = {s["instance_id"]: s for s in spans}
    attrs = C.load_attributions()
    df = C.plausibility_frame(spans=spans, attrs=attrs)
    aopc = C.load_faith_aopc_comprehensiveness()
    champ = C.load_preds(C.test_pred_file(C.CHAMPION_ARM, C.CHAMPION_SEED))
    gold = dict(zip(champ["instance_id"], champ["gold"].tolist()))
    r1pred = dict(zip(champ["instance_id"], champ["pred"].tolist()))
    df["gold"] = df.instance_id.map(gold)
    df["q"] = df[[f"tf1_{e}_full" for e in C.EXPLAINERS]].mean(axis=1)
    df["aopc_mean"] = [np.mean([aopc[(i, e)] for e in C.EXPLAINERS]) for i in df.instance_id]
    n_pred_disagree = int((df.pred != df.instance_id.map(r1pred)).sum())
    pool = df[(df.group_size == 1) & (df.n_words >= PARAMS["min_words"])
              & (df.n_words <= PARAMS["max_words"]) & (df.pred == df.gold)]
    chosen = {}
    for role, stratum in (("E_explicit", "explicit"), ("I_implicit", "implicit")):
        full = df[df.stratum == stratum]
        tq, tn = float(full.q.median()), float(full.n_words.median())
        p = pool[pool.stratum == stratum].copy()
        p["_a"] = (p.q - tq).abs().round(9)
        p["_b"] = (p.n_words - tn).abs()
        pick = p.sort_values(["_a", "_b", "instance_id"]).iloc[0]
        chosen[role] = (pick.instance_id, {"target_median_q": tq, "target_median_n_words": tn,
                                           "pool_size": len(p)})
    p = pool[(pool.stratum == "explicit")
             & (pool[[f"tf1_{e}_full" for e in C.EXPLAINERS]].max(axis=1) == 0)].copy()
    p["_neg"] = -p.aopc_mean
    pick = p.sort_values(["_neg", "instance_id"]).iloc[0]
    chosen["F_explanation_failure_correct_prediction"] = (pick.instance_id, {
        "pool_size": len(p),
        "note": ""})

    rows = []
    for role, (iid, meta) in chosen.items():
        s = by_id[iid]
        a = attrs[iid]
        d = df[df.instance_id == iid].iloc[0]
        g = s["gold_word_ids"]
        n = s["n_words"]
        tops = {e: set(top_k(a[e], len(g), list(range(n)))) for e in C.EXPLAINERS}
        rows.append({"row_type": "instance", "role": role, "instance_id": iid,
                     "stratum": d.stratum, "n_words": n, "n_gold": len(g),
                     "gold_label": C.ID2LABEL[int(d.gold)], "pred_label": C.ID2LABEL[int(d.pred)],
                     "pred_prob": a["pred_prob"],
                     **{f"token_f1_{e}": float(d[f"tf1_{e}_full"]) for e in C.EXPLAINERS},
                     "token_f1_random_mean5": float(d["tf1_random_full"]),
                     **{f"aopc_comp_{e}": aopc[(iid, e)] for e in (*C.EXPLAINERS, "random")},
                     "selection_rule": RULE, **meta})
        for w in range(n):
            rows.append({"row_type": "word", "role": role, "instance_id": iid,
                         "word_index": w, "word": s["words"][w],
                         "is_gold": int(w in g), "is_aspect": int(w in s["aspect_word_ids"]),
                         **{f"score_{e}": float(a[e][w]) for e in C.EXPLAINERS},
                         "score_random_draw0": float(a["random"][0][w]),
                         **{f"topk_{e}": int(w in tops[e]) for e in C.EXPLAINERS}})
    prov = C.provenance(__file__, PARAMS, None,
                        [C.SPANS_JSONL, C.R3_ATTR, C.test_pred_file(C.CHAMPION_ARM, 42)])
    p = C.write_table("t08_worked_examples", rows, prov,
                      {"rule": RULE,
                       "n_attribution_pred_disagreeing_with_R1_seed42_pred": n_pred_disagree})
    for r in rows:
        if r["row_type"] == "instance":
            print(r["role"], r["instance_id"], r["stratum"], r["gold_label"], r["pred_label"],
                  {e: round(r[f"token_f1_{e}"], 3) for e in C.EXPLAINERS}, r.get("pool_size"))
            words = [x for x in rows if x["row_type"] == "word" and x["role"] == r["role"]]
            print("   ", " ".join(("[" + x["word"] + "]") if x["is_gold"] else x["word"]
                                for x in words))
            print("    LIME top:", [x["word"] for x in words if x["topk_lime"]])
    print("pred disagreements attribution vs the classifier benchmark seed-42 file:", n_pred_disagree)
    print("wrote", p)


if __name__ == "__main__":
    C.run_main(main)
