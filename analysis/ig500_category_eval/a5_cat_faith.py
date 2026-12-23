import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import *
W = __file__
FC = ["instance_id", "explainer", "operator", "axis", "kind", "value", "p_full", "stratum"]
inst = pd.read_csv(RL / "predict/original_s42.csv", usecols=["instance_id", "review_id", "stratum"]).set_index("instance_id")
cl = Clusters(inst.review_id.values); strat = inst.stratum.values
sign = {"comprehensiveness": 1, "sufficiency": -1}
rows = []
for model, path, expls in (("aspect_category_s46", "arms/aspect_category_s46/rows/faithfulness.csv", ("ig", "lime", "shap")),
                           ("original_s42", "arms/original_s42/rows/faithfulness.csv", ("ig",))):
    fa = pd.read_csv(RL / path, usecols=FC); fa = fa[fa.kind.isin(["aopc", "soft"])]
    for op, kd in (("mask", "aopc"), ("mask", "soft"), ("delete", "aopc")):
        for ax in sign:
            g = fa[(fa.operator == op) & (fa.axis == ax) & (fa.kind == kd)]
            r = g[g.explainer == "random"].set_index("instance_id").value.reindex(inst.index).values
            for e in expls:
                v = g[g.explainer == e].set_index("instance_id").value.reindex(inst.index).values
                adv = sign[ax] * (v - r)
                for st in ("explicit", "implicit"):
                    m = (strat == st) & np.isfinite(adv)
                    lo, hi = ci(cl.mean_reps(adv, m))
                    rows.append(dict(model=model, stratum=st, operator=op, axis=ax, kind=kd, explainer=e, n=int(m.sum()),
                                     mean_explainer=float(np.nanmean(v[m])), mean_own_random=float(np.nanmean(r[m])),
                                     advantage_over_own_random=cl.point(adv, m), ci_lo=lo, ci_hi=hi, separates_from_random=bool(lo > 0)))
t = pd.DataFrame(rows)
print(t[(t.operator == "mask") & (t.kind == "aopc")].round(4).to_string())
print("any explainer failing to separate from own random:", t[~t.separates_from_random][["model","stratum","operator","axis","kind","explainer","advantage_over_own_random","ci_lo"]].to_string())
save("107_category_faithfulness_own_random.csv", t, W)
pf = []
for model in ("aspect_category_s46", "original_s42"):
    p = pd.read_csv(RL / f"predict/{model}.csv", usecols=["instance_id", "stratum", "p_Pos", "p_Neg", "p_Neu", "pred"]).set_index("instance_id")
    p["pmax"] = p[["p_Pos", "p_Neg", "p_Neu"]].max(1)
    for st, g in p.groupby("stratum"): pf.append(dict(model=model, stratum=st, n=len(g), mean_max_prob=g.pmax.mean(), median_max_prob=g.pmax.median()))
print(pd.DataFrame(pf))
