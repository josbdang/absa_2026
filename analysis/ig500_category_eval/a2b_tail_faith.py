import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import *
W = __file__
FC = ["instance_id", "explainer", "operator", "axis", "kind", "value", "stratum"]
fa = pd.read_csv(RL / "arms/original_s42/rows/faithfulness.csv", usecols=FC + ["k_frac"])
fa = fa[fa.kind.isin(["aopc", "soft"])]
inst = pd.read_csv(RL / "predict/original_s42.csv", usecols=["instance_id", "review_id", "stratum"]).set_index("instance_id")
cl = Clusters(inst.review_id.values); strat = inst.stratum.values
tel = pd.read_pickle(SCR / "tel.pkl"); ta = tel[tel.model == "original_s42"].set_index("instance_id").reindex(inst.index)
rel, ab = ta.ig_rel_completeness_error.values, ta.ig_abs_delta.values
var = {"all": np.ones(len(inst), bool), "excl_rel_err_gt_0.10": rel <= .1, "excl_abs_delta_gt_0.05": ab <= .05,
       "excl_worst10pct_abs_delta": ab <= np.quantile(ab, .9), "tail_only_abs_delta_gt_0.05": ab > .05}
sign = {"comprehensiveness": 1, "sufficiency": -1}
rows = []
for op, kd in (("mask", "aopc"), ("mask", "soft"), ("delete", "aopc")):
    for ax in sign:
        g = fa[(fa.operator == op) & (fa.axis == ax) & (fa.kind == kd)]
        v = g[g.explainer == "ig"].set_index("instance_id").value.reindex(inst.index).values
        r = g[g.explainer == "random"].set_index("instance_id").value.reindex(inst.index).values
        adv = sign[ax] * (v - r)
        for vn, vm in var.items():
            for st in ("explicit", "implicit"):
                m = vm & (strat == st) & np.isfinite(adv)
                lo, hi = ci(cl.mean_reps(adv, m))
                rows.append(dict(operator=op, axis=ax, kind=kd, variant=vn, stratum=st, n=int(m.sum()), ig500_advantage_over_random=cl.point(adv, m), ci_lo=lo, ci_hi=hi))
t = pd.DataFrame(rows); print(t[t.operator.eq("mask") & t.kind.eq("aopc")].round(4).to_string())
save("102_ig500_tail_faithfulness.csv", t, W)
