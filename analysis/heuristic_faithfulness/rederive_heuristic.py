import sys, json, numpy as np, pandas as pd
R = "runs/heuristic_faithfulness/"
out = sys.argv[1]
K = [0.05, 0.10, 0.20, 0.50]
H = ["proximity", "lexicon_vader"]; X = ["shap", "lime", "ig"]
f = pd.read_csv(R+"rows/faithfulness.csv", usecols=["instance_id","explainer","axis","kind","k_frac","value","n_k_defined"])
meta = pd.read_csv(R+"rows/instance_meta.csv", usecols=["instance_id","stratum","review_id"])
print("meta rows", len(meta), meta.instance_id.is_unique, meta.stratum.value_counts().to_dict())
hard = f[f.kind == "hard"].copy()
print("hard NaN values:", hard.value.isna().sum(), " aopc NaN:", f[f.kind=="aopc"].value.isna().sum())
hard["cell"] = hard.k_frac.map(lambda x: f"{x:g}")
w = hard.pivot(index=["instance_id","axis"], columns=["explainer","cell"], values="value")
assert not w.index.duplicated().any()
methods = X + H + ["random"]
for m in methods:
    w[(m,"aopc")] = w[m][["0.05","0.1","0.2","0.5"]].mean(axis=1, skipna=False)
a = f[f.kind=="aopc"].set_index(["instance_id","axis","explainer"]).value
mine = w.xs("aopc", axis=1, level=1).stack().rename("mine"); mine.index.names=["instance_id","axis","explainer"]
cmp = pd.concat([mine, a.rename("stored")], axis=1)
print("AOPC own-vs-stored max abs diff (both defined):", (cmp.mine-cmp.stored).abs().max(), " nan mismatch:", (cmp.mine.isna()!=cmp.stored.isna()).sum())
w.columns = [f"{m}|{c}" for m, c in w.columns]
w = w.reset_index()
mm = meta.set_index("instance_id")
w["stratum"] = w.instance_id.map(mm.stratum); w["review_id"] = w.instance_id.map(mm.review_id)
assert w.stratum.notna().all()
cells = ["0.05","0.1","0.2","0.5","aopc"]
rng = np.random.default_rng(42)
B = 20000
res = []
def boot(vals, rid, nrev):
    """vals: n x s matrix (NaN->excluded per column). returns point, lo, hi per column. Ratio estimator over reviews."""
    ok = ~np.isnan(vals); v = np.where(ok, vals, 0.0)
    codes, uniq = pd.factorize(rid)
    S = np.zeros((len(uniq), v.shape[1])); N = np.zeros_like(S)
    np.add.at(S, codes, v); np.add.at(N, codes, ok.astype(float))
    pt = S.sum(0)/N.sum(0)
    lo = np.empty(v.shape[1]); hi = np.empty(v.shape[1])
    est = np.empty((B, v.shape[1]))
    for s in range(0, B, 1000):
        idx = rng.integers(0, len(uniq), size=(1000, len(uniq)))
        cnt = np.stack([np.bincount(r, minlength=len(uniq)) for r in idx]).astype(float)
        est[s:s+1000] = (cnt@S)/(cnt@N)
    lo, hi = np.percentile(est, [2.5, 97.5], axis=0)
    return pt, lo, hi, int(ok.sum(0).max()), len(uniq)
for stratum in ["explicit","implicit"]:
    for axis in ["comprehensiveness","sufficiency"]:
        d = w[(w.stratum==stratum)&(w.axis==axis)]
        cols=[]; labels=[]
        for c in cells:
            for m in methods:
                cols.append(d[f"{m}|{c}"].values); labels.append(("level",m,"",c))
            for h in H:
                cols.append((d[f"{h}|{c}"]-d[f"random|{c}"]).values); labels.append(("heuristic_minus_random",h,"random",c))
                for x in X:
                    cols.append((d[f"{x}|{c}"]-d[f"{h}|{c}"]).values); labels.append(("explainer_minus_heuristic",x,h,c))
        M = np.column_stack(cols)
        pt, lo, hi, n, nrev = boot(M, d.review_id.values, None)
        for l, p, a_, b_ in zip(labels, pt, lo, hi):
            res.append(dict(stratum=stratum, axis=axis, contrast=l[0], method=l[1], minus=l[2], cell=l[3], my_point=p, my_lo=a_, my_hi=b_, my_n=len(d), my_nrev=nrev))
        print(stratum, axis, "n", len(d), "reviews", nrev, flush=True)
pd.DataFrame(res).to_csv(out+"/rederived_cells.csv", index=False)
