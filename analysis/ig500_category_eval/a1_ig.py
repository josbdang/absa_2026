import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import *

W = __file__
FC = ["instance_id", "explainer", "operator", "axis", "kind", "k_frac", "value", "p_full", "stratum"]
fa = pd.read_csv(RL / "arms/original_s42/rows/faithfulness.csv", usecols=FC)
fr = pd.read_csv(R3 / "rows/faithfulness.csv", usecols=FC)
key = ["instance_id", "operator", "axis", "kind", "k_frac"]

rows = []
ra = fa[fa.explainer == "random"].fillna({"k_frac": -1}); rr = fr[fr.explainer == "random"].fillna({"k_frac": -1})
m = ra.merge(rr, on=key, suffixes=("_A", "_R3"), how="outer", indicator=True)
assert (m._merge == "both").all(), m._merge.value_counts()
m["dv"] = (m.value_A - m.value_R3).abs(); m["dp"] = (m.p_full_A - m.p_full_R3).abs()
for (op, ax, kd), g in m.groupby(["operator", "axis", "kind"]):
    rows.append(dict(operator=op, axis=ax, kind=kd, n_rows=len(g), max_abs_diff_value=g.dv.max(),
                     mean_abs_diff_value=g.dv.mean(), max_abs_diff_p_full=g.dp.max(),
                     mean_value_R3=g.value_R3.mean(), mean_value_A=g.value_A.mean()))
t = pd.DataFrame(rows)
print(t.to_string())
ia = fa[fa.explainer == "ig"].fillna({"k_frac": -1}); ir = fr[fr.explainer == "ig"].fillna({"k_frac": -1})
mi = ia.merge(ir, on=key, suffixes=("_A", "_R3"))
t.loc[len(t)] = dict(operator="ig_rows", axis="p_full_only", kind="all", n_rows=len(mi),
                     max_abs_diff_p_full=(mi.p_full_A - mi.p_full_R3).abs().max())
save("97_instrument_identity.csv", t, W)

def aopc_frame(df, kinds=("aopc", "soft")):
    d = df[df.kind.isin(kinds)]
    return d
adv_rows = []
inst = pd.read_csv(RL / "predict/original_s42.csv", usecols=["instance_id", "review_id", "stratum"]).set_index("instance_id")
cl = Clusters(inst.review_id.values)
pos = {i: k for k, i in enumerate(inst.index)}
def vec(df):
    s = df.set_index("instance_id").value.reindex(inst.index)
    return s.values
strat = inst.stratum.values
sign = {"comprehensiveness": 1.0, "sufficiency": -1.0}
src = {"ig50": fr, "ig500": fa, "lime": fr, "shap": fr}
expl_of = {"ig50": "ig", "ig500": "ig", "lime": "lime", "shap": "shap"}
rand = {"orig": fa[fa.explainer == "random"]}
res = {}
for op in ("mask", "delete"):
    for ax in ("comprehensiveness", "sufficiency"):
        for kd in ("aopc", "soft"):
            if op == "delete" and kd == "soft": continue
            def sel(df, e): return df[(df.explainer == e) & (df.operator == op) & (df.axis == ax) & (df.kind == kd)]
            rv = vec(sel(fa, "random"))
            rv3 = vec(sel(fr, "random"))
            assert np.nanmax(np.abs(rv - rv3)) < 1e-5
            adv = {}
            for name in ("ig50", "ig500", "lime", "shap"):
                v = vec(sel(src[name], expl_of[name]))
                adv[name] = sign[ax] * (v - rv)
            for st in ("explicit", "implicit"):
                m_ = strat == st
                for name in adv:
                    ok = m_ & np.isfinite(adv[name])
                    reps = cl.mean_reps(adv[name], ok)
                    lo, hi = ci(reps)
                    adv_rows.append(dict(stratum=st, operator=op, axis=ax, kind=kd, method=name, n=int(ok.sum()),
                                         advantage_over_random=cl.point(adv[name], ok), ci_lo=lo, ci_hi=hi))
                d = adv["ig500"] - adv["ig50"]
                ok = m_ & np.isfinite(d)
                reps = cl.mean_reps(d, ok); lo, hi = ci(reps)
                adv_rows.append(dict(stratum=st, operator=op, axis=ax, kind=kd, method="ig500_minus_ig50_paired", n=int(ok.sum()),
                                     advantage_over_random=cl.point(d, ok), ci_lo=lo, ci_hi=hi))
t1 = pd.DataFrame(adv_rows)
piv = t1.pivot_table(index=["stratum", "operator", "axis", "kind"], columns="method", values="advantage_over_random")
piv["rel_change_ig500_vs_ig50"] = piv.ig500_minus_ig50_paired / piv.ig50.abs()
print(piv.round(4).to_string())
t1 = t1.merge(piv["rel_change_ig500_vs_ig50"].reset_index(), on=["stratum", "operator", "axis", "kind"])
t1.loc[t1.method != "ig500_minus_ig50_paired", "rel_change_ig500_vs_ig50"] = np.nan
save("98_ig50_vs_ig500_faithfulness.csv", t1, W)
piv.reset_index().to_pickle(SCR / "piv_faith.pkl")

from scipy.stats import rankdata
def load_ig(path, tag=None):
    out = {}
    with open(path) as f:
        for line in f:
            if '"explainer": "ig"' not in line[:120]: continue
            d = json.loads(line)
            if d["explainer"] != "ig": continue
            out[d["instance_id"]] = np.asarray(d["scores"], float)
    return out
g50 = load_ig(R3 / "attributions/attributions.jsonl")
g500 = load_ig(RL / "arms/original_s42/attributions.jsonl")
assert set(g50) == set(g500) and len(g50) == 10537
rk = []
for i in inst.index:
    a, b = g50[i], g500[i]; n = len(a); assert len(b) == n
    row = dict(instance_id=i, n=n)
    if n >= 3 and a.std() > 0 and b.std() > 0:
        row["rho"] = np.corrcoef(rankdata(a), rankdata(b))[0, 1]
    else: row["rho"] = np.nan
    for nm, k in (("jac20", max(1, int(np.ceil(0.2 * n)))), ("jac05", max(1, int(np.ceil(0.05 * n))))):
        ta = set(np.argsort(-a, kind="stable")[:k]); tb = set(np.argsort(-b, kind="stable")[:k])
        row[nm] = len(ta & tb) / len(ta | tb)
    row["top1_same"] = float(np.argmax(a) == np.argmax(b))
    rk.append(row)
rk = pd.DataFrame(rk); rk["stratum"] = strat
out = []
for st in ("explicit", "implicit", "all"):
    g = rk if st == "all" else rk[rk.stratum == st]
    out.append(dict(stratum=st, n=len(g), n_rho_defined=int(g.rho.notna().sum()), rho_median=g.rho.median(), rho_mean=g.rho.mean(),
                    rho_p10=g.rho.quantile(.1), rho_p25=g.rho.quantile(.25), share_rho_ge_0p9=(g.rho >= .9).mean(),
                    jaccard_top20pct_median=g.jac20.median(), jaccard_top20pct_mean=g.jac20.mean(),
                    jaccard_top5pct_mean=g.jac05.mean(), top1_word_same_share=g.top1_same.mean()))
print(pd.DataFrame(out).round(3).to_string())
save("99_ig50_vs_ig500_rank_agreement.csv", pd.DataFrame(out), W)
rk.to_pickle(SCR / "rank_agreement.pkl")

def tel(path, tag):
    d = pd.read_csv(path, usecols=["instance_id", "ig_abs_delta", "ig_rel_completeness_error", "ig_abs_output_change", "stratum", "truncated"])
    d["model"] = tag; return d
ta = tel(RL / "arms/original_s42/rows/ig_telemetry.csv", "original_s42")
tb = tel(RL / "arms/aspect_category_s46/rows/ig_telemetry.csv", "aspect_category_s46")
tt = pd.concat([ta, tb])
rows = []
for (mdl, st), g in list(tt.groupby(["model", "stratum"])) + [((m_, "all"), g) for m_, g in tt.groupby("model")]:
    r = g.ig_rel_completeness_error; a_ = g.ig_abs_delta
    rows.append(dict(model=mdl, stratum=st, n=len(g), abs_delta_median=a_.median(), abs_delta_p90=a_.quantile(.9), abs_delta_p99=a_.quantile(.99),
                     abs_delta_max=a_.max(), rel_err_median=r.median(), rel_err_p90=r.quantile(.9), rel_err_p99=r.quantile(.99), rel_err_max=r.max(),
                     share_abs_gt_0p01=(a_ > .01).mean(), share_abs_gt_0p05=(a_ > .05).mean(), share_rel_gt_0p05=(r > .05).mean(),
                     share_rel_gt_0p10=(r > .10).mean(), share_rel_gt_0p50=(r > .50).mean(),
                     median_abs_output_change=g.ig_abs_output_change.median(), n_truncated=int(g.truncated.sum())))
tc = pd.DataFrame(rows)
t82 = pd.read_csv(TAB / "82_ig_completeness.csv")
print(tc.round(5).to_string())
print(t82[["scope", "n_instances", "median_abs_delta", "p90_abs_delta", "p99_abs_delta", "max_abs_delta", "share_abs_gt_0p05", "share_abs_gt_0p10"]].to_string())
save("100_ig500_completeness_test.csv", tc, W)
tt.to_pickle(SCR / "tel.pkl")
