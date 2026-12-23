import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from spanlib import *
W = __file__
d = load_all()
idx = INST.index; strat = INST.stratum.values
cl = Clusters(INST.review_id.values)
tel = pd.read_pickle(SCR / "tel.pkl")
ta = tel[tel.model == "original_s42"].set_index("instance_id").reindex(idx)
foot = {"all_words": "all_words", "aspect_excluded": "maskable"}
def get(src, e, es, col): return wide(d, src, e, es, col).reindex(idx).values.astype(float)

def kdiff(F, R, elig, rep=True):
    """kappa explicit, implicit, diff, and CI of diff (joint review resample)"""
    out = {}
    reps = {}
    for st in ("explicit", "implicit"):
        m = elig & (strat == st)
        Fr = cl.mean_reps(F, m); Rr = cl.mean_reps(R, m)
        reps[st] = (Fr - Rr) / (1 - Rr)
        pt = (cl.point(F, m) - cl.point(R, m)) / (1 - cl.point(R, m))
        out[st] = (pt, ci(reps[st]), int(m.sum()))
    dd = reps["explicit"] - reps["implicit"]
    out["diff"] = (out["explicit"][0] - out["implicit"][0], ci(dd))
    return out

rows = []
variants = {"all": np.ones(len(idx), bool)}
rel = ta.ig_rel_completeness_error.values; ab = ta.ig_abs_delta.values
variants["excl_rel_err_gt_0.10"] = rel <= 0.10
variants["excl_abs_delta_gt_0.05"] = ab <= 0.05
variants["excl_worst10pct_abs_delta"] = ab <= np.quantile(ab, 0.9)
variants["excl_worst10pct_rel_err"] = rel <= np.quantile(rel, 0.9)
variants["only_abs_delta_gt_0.05_tail"] = ab > 0.05
for fname, es in foot.items():
    R_ = get("orig500", "random", es, "token_f1")
    R3r = get("r3", "random", es, "token_f1")
    assert np.nanmax(np.abs(R_ - R3r)) < 1e-9, np.nanmax(np.abs(R_ - R3r))
    for method, src in (("lime", "r3"), ("shap", "r3"), ("ig50", "r3"), ("ig500", "orig500")):
        e = "ig" if method.startswith("ig") else method
        F = get(src, e, es, "token_f1")
        for vn, vm in variants.items():
            if method != "ig500" and vn != "all": continue
            elig = np.isfinite(F) & np.isfinite(R_) & vm
            o = kdiff(F, R_, elig)
            for st in ("explicit", "implicit"):
                pt, (lo, hi), n = o[st]
                rows.append(dict(footing=fname, method=method, variant=vn, stratum=st, n_instances=n, kappa=pt, ci_lo=lo, ci_hi=hi))
            pt, (lo, hi) = o["diff"]
            rows.append(dict(footing=fname, method=method, variant=vn, stratum="explicit_minus_implicit", n_instances=int(elig.sum()), kappa=pt, ci_lo=lo, ci_hi=hi))
t = pd.DataFrame(rows)
print(t.round(4).to_string())
save("101_simulated_chance_kappa_ig500.csv", t, W)
t73 = pd.read_csv(TAB / "73_chance_corrected.csv"); t73 = t73[(t73.ref_set == "full") & (t73.kind == "explainer")]
chk = t.merge(t73.rename(columns={"kappa": "kappa73", "method": "m73"}).assign(method=lambda x: x.m73.replace({"ig": "ig50"}))[["footing", "method", "stratum", "kappa73"]],
              on=["footing", "method", "stratum"])
chk = chk[chk.variant == "all"]; chk["absdiff"] = (chk.kappa - chk.kappa73).abs()
print("max |kappa - table73| over reproduced rows:", chk.absdiff.max(), len(chk))
assert len(chk) > 0 and chk.absdiff.max() < 1e-6, chk.absdiff.max()
