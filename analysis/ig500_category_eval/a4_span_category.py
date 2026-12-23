import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from spanlib import *
W = __file__
d = load_all(); idx = INST.index; strat = INST.stratum.values
cl = Clusters(INST.review_id.values)
tel = pd.read_pickle(SCR / "tel.pkl")
tl = {m: tel[tel.model == m].set_index("instance_id").reindex(idx) for m in ("original_s42", "aspect_category_s46")}
def get(src, e, es, col): return wide(d, src, e, es, col).reindex(idx).values.astype(float)
SRC_A = {"lime": "r3", "shap": "r3", "ig": "orig500"}
M = {"token_f1": "chance_token_f1_exact", "iou_f1": "chance_iou_exact", "auprc": "chance_ap_exact"}
foot = {"aspect_excluded": "maskable", "all_words": "all_words"}

for es in foot.values():
    ra, rb = get("orig500", "random", es, "token_f1"), get("cat500", "random", es, "token_f1")
    ca, cb = get("orig500", "ig", es, "chance_token_f1_exact"), get("cat500", "ig", es, "chance_token_f1_exact")
    print(es, "random A-B max diff", np.nanmax(np.abs(ra - rb)), "chance A-B max diff", np.nanmax(np.abs(ca - cb)),
          "exact chance vs MC random mean abs gap", np.nanmean(np.abs(ra - ca)), np.nanmean(ra - ca))

def run(variant_name, vmask, metrics=("token_f1", "iou_f1", "auprc"), expls=("lime", "shap", "ig")):
    rows = []
    for fname, es in foot.items():
        for met in metrics:
            ch = get("orig500", "ig", es, M[met])
            for e in expls:
                FA = get(SRC_A[e], e, es, met); FB = get("cat500", e, es, met)
                elig = np.isfinite(FA) & np.isfinite(FB) & np.isfinite(ch) & vmask
                res = {}
                reps = {}
                for st in ("explicit", "implicit"):
                    m = elig & (strat == st)
                    cA, cB = cl.mean_reps(FA, m), cl.mean_reps(FB, m); cc = cl.mean_reps(ch, m)
                    fa_, fb_, c_ = cl.point(FA, m), cl.point(FB, m), cl.point(ch, m)
                    reps[st] = dict(mA=cA - cc, mB=cB - cc, kA=(cA - cc) / (1 - cc), kB=(cB - cc) / (1 - cc))
                    res[st] = dict(n=int(m.sum()), chance=c_, F_A=fa_, F_B=fb_, margin_A=fa_ - c_, margin_B=fb_ - c_,
                                   kappa_A=(fa_ - c_) / (1 - c_), kappa_B=(fb_ - c_) / (1 - c_))
                    r = reps[st]
                    base = dict(variant=variant_name, footing=fname, metric=met, explainer=e, stratum=st, **res[st])
                    dm = r["mB"] - r["mA"]; dk = r["kB"] - r["kA"]
                    base.update(delta_margin=res[st]["margin_B"] - res[st]["margin_A"], delta_margin_lo=ci(dm)[0], delta_margin_hi=ci(dm)[1],
                                delta_kappa=res[st]["kappa_B"] - res[st]["kappa_A"], delta_kappa_lo=ci(dk)[0], delta_kappa_hi=ci(dk)[1])
                    rows.append(base)
                dm = (reps["implicit"]["mB"] - reps["implicit"]["mA"]) - (reps["explicit"]["mB"] - reps["explicit"]["mA"])
                dk = (reps["implicit"]["kB"] - reps["implicit"]["kA"]) - (reps["explicit"]["kB"] - reps["explicit"]["kA"])
                pm = (res["implicit"]["margin_B"] - res["implicit"]["margin_A"]) - (res["explicit"]["margin_B"] - res["explicit"]["margin_A"])
                pk = (res["implicit"]["kappa_B"] - res["implicit"]["kappa_A"]) - (res["explicit"]["kappa_B"] - res["explicit"]["kappa_A"])
                rows.append(dict(variant=variant_name, footing=fname, metric=met, explainer=e, stratum="DiD_implicit_minus_explicit",
                                 n=res["explicit"]["n"] + res["implicit"]["n"], delta_margin=pm, delta_margin_lo=ci(dm)[0], delta_margin_hi=ci(dm)[1],
                                 delta_kappa=pk, delta_kappa_lo=ci(dk)[0], delta_kappa_hi=ci(dk)[1]))
    return pd.DataFrame(rows)

t = run("all_eligible", np.ones(len(idx), bool))
bad = (tl["original_s42"].ig_rel_completeness_error.values > .10) | (tl["aspect_category_s46"].ig_rel_completeness_error.values > .10) \
    | (tl["original_s42"].ig_abs_delta.values > .05) | (tl["aspect_category_s46"].ig_abs_delta.values > .05)
print("IG tail excluded (either model rel>0.10 or abs>0.05):", int(bad.sum()), "of", len(bad))
t2 = run("ig_excl_poor_completeness_either_model", ~bad, metrics=("token_f1",), expls=("ig",))
T = pd.concat([t, t2], ignore_index=True)
pd.set_option("display.width", 250)
show = T[(T.variant == "all_eligible") & (T.metric == "token_f1")][["footing", "explainer", "stratum", "n", "margin_A", "margin_B", "delta_margin", "delta_margin_lo", "delta_margin_hi", "delta_kappa", "delta_kappa_lo", "delta_kappa_hi"]]
print(show.round(4).to_string())
print(T[(T.metric != "token_f1") & (T.footing == "aspect_excluded")][["metric", "explainer", "stratum", "n", "margin_A", "margin_B", "delta_margin", "delta_margin_lo", "delta_margin_hi"]].round(4).to_string())
print(T[T.variant != "all_eligible"][["footing", "explainer", "stratum", "n", "delta_margin", "delta_margin_lo", "delta_margin_hi"]].round(4).to_string())
save("106_category_span_margin.csv", T, W)
