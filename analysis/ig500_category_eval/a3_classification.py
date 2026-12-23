import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).parent))
from common import *
W = __file__
SEEDS = (42, 43, 44, 45, 46)
base = pd.read_csv(RL / "predict/original_s42.csv", usecols=["instance_id", "review_id", "stratum", "category", "gold"])
idx = base.instance_id.values; strat = base.stratum.values
gold = base.gold.map(LABEL).values
def pr(path):
    d = pd.read_csv(path).set_index("instance_id").reindex(idx); assert d.pred.notna().all(); return d.pred.map(LABEL).values
P = {"original": {}, "aspect_category": {}, "category_only": {}}
for s in SEEDS:
    r1 = pd.read_csv(R1P / f"deberta-v3-base_wce_text_pair_seed{s}.csv").set_index("instance_id").reindex(idx)
    assert (r1.gold.map(LABEL).values == gold).all()
    P["original"][s] = r1.pred.map(LABEL).values
    P["aspect_category"][s] = pr(RL / f"predict/aspect_category_s{s}.csv")
    P["category_only"][s] = pr(RL / f"predict/category_only_s{s}.csv")
chk = (pr(RL / "predict/original_s42.csv") == P["original"][42]).mean()
print("ig500_category_eval original_s42 vs the classifier benchmark seed42 prediction agreement:", chk)
assert chk == 1.0

def mf1(g, p):
    f = []
    for c in range(3):
        tp = ((g == c) & (p == c)).sum(); den = (g == c).sum() + (p == c).sum()
        f.append(2 * tp / den if den else 0.0)
    return float(np.mean(f))
strata = {"all": np.ones(len(idx), bool), "explicit": strat == "explicit", "implicit": strat == "implicit"}
per = []
for arm in P:
    for s in SEEDS:
        for st, m in strata.items():
            per.append(dict(arm=arm, seed=s, stratum=st, macro_f1=mf1(gold[m], P[arm][s][m]), accuracy=float((gold[m] == P[arm][s][m]).mean()), n=int(m.sum())))
per = pd.DataFrame(per)

def tint(x):
    x = np.asarray(x, float); m = x.mean(); sd = x.std(ddof=1); h = stats.t.ppf(.975, len(x) - 1) * sd / np.sqrt(len(x)); return m, sd, m - h, m + h
cl = Clusters(base.review_id.values)
def conf(arm, s, m):
    cell = 3 * gold[m] + P[arm][s][m]
    C = np.zeros((cl.R, 9)); np.add.at(C, (cl.inv[m], cell), 1.0); return C
def mf1_conf(Cb):
    c = Cb.reshape(-1, 3, 3); tp = np.diagonal(c, axis1=1, axis2=2); den = c.sum(2) + c.sum(1)
    return np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0).mean(1)
def seedmean_reps(arm, st):
    m = strata[st]; return np.mean([mf1_conf(cl.W @ conf(arm, s, m)) for s in SEEDS], axis=0)
def seedmean_pt(arm, st):
    return np.mean([mf1(gold[strata[st]], P[arm][s][strata[st]]) for s in SEEDS])
R_ = {(a, st): seedmean_reps(a, st) for a in P for st in strata}
rows = []
for arm in P:
    for st in strata:
        g = per[(per.arm == arm) & (per.stratum == st)].sort_values("seed")
        mm, sd, lo, hi = tint(g.macro_f1); am, asd, _, _ = tint(g.accuracy)
        rlo, rhi = ci(R_[(arm, st)])
        rows.append(dict(arm=arm, stratum=st, n_instances=int(g.n.iloc[0]), n_seeds=5, macro_f1_mean=mm, macro_f1_sd=sd, macro_f1_per_seed=json.dumps([round(v, 5) for v in g.macro_f1]),
                         accuracy_mean=am, accuracy_sd=asd, review_clustered_ci_of_seed_mean_lo=rlo, review_clustered_ci_of_seed_mean_hi=rhi))
t = pd.DataFrame(rows); print(t.round(4).drop(columns="macro_f1_per_seed").to_string())
save("103_classification_test.csv", t, W)

def diffs(a, b, st):
    ga = per[(per.arm == a) & (per.stratum == st)].sort_values("seed"); gb = per[(per.arm == b) & (per.stratum == st)].sort_values("seed")
    return ga.macro_f1.values - gb.macro_f1.values, ga.accuracy.values - gb.accuracy.values
rows = []
for a, b in (("aspect_category", "original"), ("category_only", "original"), ("aspect_category", "category_only")):
    dpers = {}
    for st in ("all", "explicit", "implicit"):
        df_, da_ = diffs(a, b, st); dpers[st] = df_
        m, sd, lo, hi = tint(df_)
        rl, rh = ci(R_[(a, st)] - R_[(b, st)])
        am, asd, alo, ahi = tint(da_)
        rows.append(dict(contrast=f"{a} - {b}", stratum=st, macro_f1_diff_mean=m, macro_f1_diff_sd_over_seeds=sd, seed_t95_lo=lo, seed_t95_hi=hi,
                         seed_min=df_.min(), seed_max=df_.max(), n_seeds_positive=int((df_ > 0).sum()), review_clustered_ci_seedmean_lo=rl, review_clustered_ci_seedmean_hi=rh,
                         accuracy_diff_mean=am, accuracy_diff_sd=asd, accuracy_seed_t95_lo=alo, accuracy_seed_t95_hi=ahi))
    dd = dpers["implicit"] - dpers["explicit"]; m, sd, lo, hi = tint(dd)
    rl, rh = ci((R_[(a, "implicit")] - R_[(b, "implicit")]) - (R_[(a, "explicit")] - R_[(b, "explicit")]))
    rows.append(dict(contrast=f"{a} - {b}", stratum="DiD_implicit_minus_explicit", macro_f1_diff_mean=m, macro_f1_diff_sd_over_seeds=sd, seed_t95_lo=lo, seed_t95_hi=hi,
                     seed_min=dd.min(), seed_max=dd.max(), n_seeds_positive=int((dd > 0).sum()), review_clustered_ci_seedmean_lo=rl, review_clustered_ci_seedmean_hi=rh))
td = pd.DataFrame(rows); print(td.round(4).to_string())
save("104_classification_matched_seed_diffs.csv", td, W)

pri = json.load(open(ROOT / "runs/category_model_training/category_prior_val.json"))
rows = []
imp = strat == "implicit"
prior_pred = {}
for name, key in (("prior_all_train", "all"), ("prior_implicit_train", "implicit")):
    rule, gm = pri[key]["rule"], pri[key]["global_majority"]
    pp = np.array([LABEL[rule.get(c, gm)] for c in base.category]); prior_pred[name] = pp
    unseen = np.array([c not in rule for c in base.category])
    for st, m in strata.items():
        rows.append(dict(analysis="prior_rule_test", arm=name, stratum=st, n=int(m.sum()), macro_f1=mf1(gold[m], pp[m]), accuracy=float((gold[m] == pp[m]).mean()), n_unseen_category=int((unseen & m).sum())))
pp = prior_pred["prior_implicit_train"]
for tag, mk in (("implicit_prior_correct", imp & (pp == gold)), ("implicit_prior_wrong", imp & (pp != gold)), ("explicit_prior_correct", ~imp & (pp == gold)), ("explicit_prior_wrong", ~imp & (pp != gold))):
    for arm in P:
        acc = np.array([(P[arm][s][mk] == gold[mk]).mean() for s in SEEDS])
        rows.append(dict(analysis="accuracy_by_prior_agreement(implicit_train rule)", arm=arm, stratum=tag, n=int(mk.sum()), accuracy=acc.mean(), accuracy_sd_over_seeds=acc.std(ddof=1)))
dec = []
for s in SEEDS:
    o, a, c = P["original"][s], P["aspect_category"][s], P["category_only"][s]
    res = imp & (o != gold) & (a == gold); harm = imp & (o == gold) & (a != gold)
    dec.append(dict(n_rescued=res.sum(), n_harmed=harm.sum(), res_co_right=(c[res] == gold[res]).mean(), res_prior_right=(pp[res] == gold[res]).mean(),
                    res_ac_equals_prior=(a[res] == pp[res]).mean(), harm_prior_right=(pp[harm] == gold[harm]).mean(), harm_ac_equals_prior=(a[harm] == pp[harm]).mean(),
                    imp_ac_eq_co=(a[imp] == c[imp]).mean()))
dec = pd.DataFrame(dec)
rows.append(dict(analysis="implicit_rescue_harm_decomposition(mean over 5 seeds)", arm="aspect_category vs original", stratum="implicit", **dec.mean().to_dict()))
tq = pd.DataFrame(rows)
print(tq.round(4).to_string())
save("105_category_prior_decomposition.csv", tq, W)
