"""
28c: review-clustered bootstrap intervals for the ABSOLUTE token-F1 levels of table 28b, and for
the raw implicit-minus-explicit difference per explainer (incl. the random control).

READ-ONLY over runs/. Writes analysis/tables/28c_absolute_levels_ci.csv.
"""
import os
import sys
import hashlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bootstrap as BS

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
ROWS = os.path.join(ROOT, "runs", "explanation_audit", "rows")
PLAUS = os.path.join(ROWS, "plausibility.csv")
R1_PRED = os.path.join(ROOT, "runs", "classifier_benchmark", "evaluation", "preds",
                       "deberta-v3-base_wce_text_pair_seed42.csv")
T28B = os.path.join(ROOT, "analysis", "tables", "28b_absolute_levels.csv")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "analysis", "tables")
os.makedirs(OUT, exist_ok=True)
NAME = "28c_absolute_levels_ci.csv"

B, SEED, ALPHA = BS.B, BS.BOOT_SEED, 0.05
EXPL = ["lime", "shap", "ig", "random"]
STRATA = ["explicit", "implicit"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


usecols = ["instance_id", "explainer", "evaluated_set", "k_rule", "token_f1", "has_gold", "stratum"]
parts = []
for ch in pd.read_csv(PLAUS, usecols=usecols, chunksize=300000):
    parts.append(ch[(ch.evaluated_set == "all_words") & (ch.k_rule == "gold_length")])
pl = pd.concat(parts, ignore_index=True)
loc = pl[pl.has_gold == 1].copy()
assert not loc.duplicated(["instance_id", "explainer"]).any(), "duplicate instance x explainer rows"

pr = pd.read_csv(R1_PRED, usecols=["instance_id", "review_id"])
assert pr.instance_id.is_unique
id2rev = dict(zip(pr.instance_id, pr.review_id.astype("int64")))
assert loc.instance_id.isin(id2rev).all(), "The classifier benchmark prediction file does not cover the footing"
loc["review_id"] = loc.instance_id.map(id2rev).astype("int64")

b28 = pd.read_csv(T28B).set_index(["stratum", "explainer"])
g = loc.groupby(["stratum", "explainer"]).token_f1.agg(["mean", "count"])
for (st, e), r in b28.iterrows():
    assert int(g.loc[(st, e), "count"]) == int(r.n_instances), (st, e, "n differs from 28b")
    assert abs(g.loc[(st, e), "mean"] - r.token_f1_mean) < 1e-13, (st, e, g.loc[(st, e), "mean"], r.token_f1_mean)
assert int(g.loc[("explicit", "lime"), "count"]) == 9621 and int(g.loc[("implicit", "lime"), "count"]) == 913
print("28b reproduced: n exact; max |mean diff| =", max(abs(g.loc[k,"mean"]-b28.loc[k,"token_f1_mean"]) for k in b28.index))

revs = np.sort(loc.review_id.unique())
R = len(revs)
ridx = {r: i for i, r in enumerate(revs)}
loc["ri"] = loc.review_id.map(ridx)
S = {}
for st in STRATA:
    for e in EXPL:
        d = loc[(loc.stratum == st) & (loc.explainer == e)]
        S[(st, e)] = (np.bincount(d.ri, weights=d.token_f1.to_numpy(), minlength=R),
                      np.bincount(d.ri, minlength=R).astype(float))
        assert d.stratum.nunique() == 1

rng = np.random.default_rng(SEED)
rep = {k: np.empty(B) for k in S}
for i in range(B):
    w = np.bincount(rng.integers(0, R, R), minlength=R).astype(float)
    for k, (s, n) in S.items():
        rep[k][i] = (w @ s) / (w @ n)


def point(k):
    s, n = S[k]
    return s.sum() / n.sum()


k0 = ("implicit", "lime")
d0 = loc[(loc.stratum == "implicit") & (loc.explainer == "lime")]
chk = BS.MM.cluster_bootstrap_statistic(d0.review_id.to_numpy(), lambda ix: d0.token_f1.to_numpy()[ix].mean(),
                                        n_resamples=2000, alpha=ALPHA, seed=SEED)
rep_chk = BS._replicates(d0.review_id.to_numpy(), lambda ix: d0.token_f1.to_numpy()[ix].mean(), 2000, SEED)
lo_c, hi_c = np.quantile(rep_chk, [ALPHA / 2, 1 - ALPHA / 2])
assert lo_c == chk["lo"] and hi_c == chk["hi"]
print("declared-function cross-check (own-cell stream) passed")

KIND = "review-clustered percentile bootstrap 95%"
SRC = ("runs/explanation_audit/rows/plausibility.csv [sha16 %s]; "
       "runs/classifier_benchmark/evaluation/preds/deberta-v3-base_wce_text_pair_seed42.csv "
       "[review_id map; sha16 %s]; analysis/tables/28b_absolute_levels.csv [reproduced exactly]"
       % (sha(PLAUS), sha(R1_PRED)))
NOTE = ("Descriptive, NOT declared; adjudicates no prediction. Footing = 28b (all_words, gold_length, "
        "locatable gold). Reviews resampled jointly across both strata (one draw per replicate).")
rows = []


def add(rt, st, e, pt, dist, n_inst, n_rev):
    lo, hi = np.quantile(dist, [ALPHA / 2, 1 - ALPHA / 2])
    rows.append(dict(row_type=rt, stratum=st, explainer=e, point=pt, ci_lo=float(lo), ci_hi=float(hi),
                     ci_excludes_zero=(int(lo > 0 or hi < 0) if rt == "diff_implicit_minus_explicit" else ""),
                     boot_se=float(np.std(dist, ddof=1)), n_instances=n_inst, n_reviews=n_rev,
                     B=B, seed=SEED, interval_kind=KIND,
                     cluster_unit="review (int64 id; resampled jointly across strata)",
                     source_files=SRC, note=NOTE))


def nrev(k):
    return int((S[k][1] > 0).sum())


for st in STRATA:
    for e in EXPL:
        add("mean_by_stratum", st, e, point((st, e)), rep[(st, e)], int(S[(st, e)][1].sum()), nrev((st, e)))
for e in EXPL:
    kd = [("implicit", e), ("explicit", e)]
    add("diff_implicit_minus_explicit", "implicit_minus_explicit", e,
        point(kd[0]) - point(kd[1]), rep[kd[0]] - rep[kd[1]],
        int(S[kd[0]][1].sum() + S[kd[1]][1].sum()), int(((S[kd[0]][1] + S[kd[1]][1]) > 0).sum()))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, NAME), index=False)
pd.set_option("display.width", 200)
print(out.drop(columns=["source_files", "note", "interval_kind", "cluster_unit"]).to_string())
print("reviews in footing:", R)
