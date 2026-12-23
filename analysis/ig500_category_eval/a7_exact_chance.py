import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from spanlib import *
W = __file__
d = load_all(); idx = INST.index; strat = INST.stratum.values
cl = Clusters(INST.review_id.values)
foot = {"all_words": "all_words", "aspect_excluded": "maskable"}
def get(src, e, es, col): return wide(d, src, e, es, col).reindex(idx).values.astype(float)
rows = []
for fname, es in foot.items():
    Bx = get("orig500", "ig", es, "chance_token_f1_exact")
    Bc = get("cat500", "ig", es, "chance_token_f1_exact")
    assert np.nanmax(np.abs(Bx - Bc)) < 1e-12 and (np.isnan(Bx) == np.isnan(Bc)).all()
    for method, src in (("ig50", "r3"), ("ig500", "orig500"), ("lime", "r3"), ("shap", "r3")):
        e = "ig" if method.startswith("ig") else method
        F = get(src, e, es, "token_f1")
        elig = np.isfinite(F) & np.isfinite(Bx)
        reps = {}; pts = {}
        for st in ("explicit", "implicit"):
            m = elig & (strat == st)
            Fr = cl.mean_reps(F, m); Br = cl.mean_reps(Bx, m)
            reps[st] = (Fr - Br) / (1 - Br)
            fp, bp = cl.point(F, m), cl.point(Bx, m)
            pts[st] = (fp - bp) / (1 - bp)
            lo, hi = ci(reps[st])
            rows.append(dict(footing=fname, method=method, stratum=st, n_instances=int(m.sum()), mean_F=fp, mean_exact_chance=bp, margin=fp - bp,
                             kappa_exact=pts[st], ci_lo=lo, ci_hi=hi))
        dd = reps["explicit"] - reps["implicit"]; lo, hi = ci(dd)
        rows.append(dict(footing=fname, method=method, stratum="explicit_minus_implicit", n_instances=int(elig.sum()), kappa_exact=pts["explicit"] - pts["implicit"], ci_lo=lo, ci_hi=hi))
t = pd.DataFrame(rows)
print(t.round(4).to_string())
save("108_exact_chance_agreement.csv", t, W)
