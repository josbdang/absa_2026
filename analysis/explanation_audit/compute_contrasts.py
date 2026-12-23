import os, sys, json, hashlib, time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kruskal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bootstrap as bs
import extract as ex
import manifest
import raw_contrasts_io

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "analysis", "tables")
os.makedirs(OUT, exist_ok=True)
WORK = raw_contrasts_io.intermediate_dir(OUT)
os.makedirs(WORK, exist_ok=True)
ROWS = os.path.join(ROOT, "runs", "explanation_audit", "rows")

EXPLAINERS = ["shap", "lime", "ig"]
PAIRS = [("shap", "lime"), ("shap", "ig"), ("lime", "ig")]
T_c = 0.025118
T_f = 0.02

rows_out = []


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def add(contrast, group, sub_label, stratum, ci, bound, note="", **extra):
    side = bs.deciding_side(ci["point"], bound)
    dist, n_mc_sd, undecided = bs.mc_sd_gate(ci, bound, side)
    row = dict(contrast=contrast, group=group, sub_label=sub_label, stratum=stratum,
               point=ci["point"], ci_lo=ci["lo"], ci_hi=ci["hi"],
               ci_level=int(round((1 - ci["alpha"]) * 100)),
               n_instances=ci.get("naive_n"), n_reviews=ci.get("effective_n"),
               boot_se=ci.get("boot_se"), mc_sd_lo=ci.get("mc_sd_lo"), mc_sd_hi=ci.get("mc_sd_hi"),
               deciding_bound=bound, deciding_side=side,
               n_mc_sd_from_bound=n_mc_sd, undecided_at_b=undecided,
               B=ci.get("n_resamples"), seed=ci.get("seed"), note=note)
    row.update(extra)
    rows_out.append(row)
    return row


t_start = time.time()
print("loading lookups + row files ...", flush=True)
test = ex.load_lookup("test")
val = ex.load_lookup("val")
train = ex.load_lookup("train")
id2rev = dict(zip(test.instance_id, test.review_id))
id2impl = dict(zip(test.instance_id, test.is_implicit_aspect))

join_rows = []
for fam in ["faithfulness", "plausibility", "agreement", "binding"]:
    join_rows.append(ex.join_verify(fam, os.path.join(ROWS, fam + ".csv"), test))
for fam in ["stability", "stability_cross_explainer", "seed_independence_check"]:
    join_rows.append(ex.join_verify(fam, os.path.join(ROWS, fam + ".csv"), val))
join_rows.append(ex.join_verify("truncation_stratum", os.path.join(ROWS, "truncation_stratum.csv"), train))
pd.DataFrame(join_rows).to_csv(os.path.join(OUT, "20_join_verification.csv"), index=False)
manifest.record("20_join_verification.csv")

cs_test = ex.cluster_sizes(test).assign(split="test")
cs_val = ex.cluster_sizes(val).assign(split="val")
pd.concat([cs_test, cs_val]).to_csv(os.path.join(OUT, "20b_cluster_sizes.csv"), index=False)
manifest.record("20b_cluster_sizes.csv")
print("join verification written", flush=True)

faith = ex.load_faith_aopc(id2rev, id2impl)
print("faith loaded", faith.shape, "t=%.1fs" % (time.time() - t_start), flush=True)


def pivot_value(df, operator, axis, kind, stratum):
    sub = df[(df.operator == operator) & (df.axis == axis) & (df.kind == kind) & (df.stratum == stratum)]
    return sub.pivot_table(index=["instance_id", "review_id"], columns="explainer", values="value").reset_index()


piv = pivot_value(faith, "mask", "comprehensiveness", "aopc", "explicit")
piv_impl = pivot_value(faith, "mask", "comprehensiveness", "aopc", "implicit")
piv_s = pivot_value(faith, "mask", "sufficiency", "aopc", "explicit")
piv_soft = pivot_value(faith, "mask", "comprehensiveness", "soft", "explicit")
piv_del = pivot_value(faith, "delete", "comprehensiveness", "aopc", "explicit")

review_expl = piv["review_id"].to_numpy()
review_impl = piv_impl["review_id"].to_numpy()

f1_rows = {}
for exp in EXPLAINERS:
    diff = piv[exp].to_numpy() - piv["random"].to_numpy()
    bs.assert_aligned(review_expl, diff, context="F1 " + exp)
    ci = bs.boot_with_mc_sd(review_expl, lambda idx, d=diff: float(np.nanmean(d[idx])), seed=42)
    f1_rows[exp] = add("F1", "comprehensiveness_vs_random", exp, "explicit", ci, 0.0)
    print("F1", exp, ci["point"], ci["lo"], ci["hi"], flush=True)

f3e_rows = {}
for exp in EXPLAINERS:
    diff = piv_impl[exp].to_numpy() - piv_impl["random"].to_numpy()
    bs.assert_aligned(review_impl, diff, context="F3e " + exp)
    ci = bs.boot_with_mc_sd(review_impl, lambda idx, d=diff: float(np.nanmean(d[idx])), alpha=0.10, seed=42)
    f3e_rows[exp] = add("F3e", "implicit_vs_random_TOST", exp, "implicit", ci, T_f,
                         note="clause (b) verdict is FIXED to INCONCLUSIVE-UNDERPOWERED by from the "
                              "VALIDATION preflight, before the test split opened -- not re-derived here. These numbers "
                              "ARE used by P8 separate FIXED refutation clause (reads Delta>=T_f), which is a "
                              "different rule from the TOST equivalence clause.")
    print("F3e", exp, ci["point"], ci["lo"], ci["hi"], flush=True)

for exp in EXPLAINERS:
    diff = piv_s[exp].to_numpy() - piv_s["random"].to_numpy()
    bs.assert_aligned(review_expl, diff, context="F1s " + exp)
    ci = bs.boot_with_mc_sd(review_expl, lambda idx, d=diff: float(np.nanmean(d[idx])), seed=42)
    add("F1s", "sufficiency_vs_random", exp, "explicit", ci, 0.0,
        note="descriptive per declared plan -- no verdict word may be assigned")

f1soft_rows = {}
for exp in EXPLAINERS:
    diff = piv_soft[exp].to_numpy() - piv_soft["random"].to_numpy()
    bs.assert_aligned(review_expl, diff, context="F1soft " + exp)
    ci = bs.boot_with_mc_sd(review_expl, lambda idx, d=diff: float(np.nanmean(d[idx])), seed=42)
    f1soft_rows[exp] = add("F1soft", "soft_comprehensiveness_vs_random", exp, "explicit", ci, 0.0)

f2_rows, o1_rows = {}, {}
for a, b in PAIRS:
    diff = piv[a].to_numpy() - piv[b].to_numpy()
    bs.assert_aligned(review_expl, diff, context="F2 " + a + b)
    ci = bs.boot_with_mc_sd(review_expl, lambda idx, d=diff: float(np.nanmean(d[idx])), seed=42)
    f2_rows[(a, b)] = add("F2", "pairwise_comprehensiveness_mask", a + "-" + b, "explicit", ci, 0.0)

    diff_d = piv_del[a].to_numpy() - piv_del[b].to_numpy()
    bs.assert_aligned(review_expl, diff_d, context="O1 " + a + b)
    ci_d = bs.boot_with_mc_sd(review_expl, lambda idx, d=diff_d: float(np.nanmean(d[idx])), seed=42)
    o1_rows[(a, b)] = add("O1", "pairwise_comprehensiveness_delete", a + "-" + b, "explicit", ci_d, 0.0)
print("F1s/F1soft/F2/O1 done t=%.1fs" % (time.time() - t_start), flush=True)

n_reviews_union = int(pd.concat([test.loc[test.is_implicit_aspect == 0, "review_id"],
                                  test.loc[test.is_implicit_aspect == 1, "review_id"]]).nunique())
for exp in EXPLAINERS:
    diff_expl = piv[exp].to_numpy() - piv["random"].to_numpy()
    diff_impl = piv_impl[exp].to_numpy() - piv_impl["random"].to_numpy()
    bs.assert_aligned(review_expl, diff_expl, context="F3(explicit half) " + exp)
    bs.assert_aligned(review_impl, diff_impl, context="F3(implicit half) " + exp)
    dd = bs.diff_of_diff_with_mc_sd(review_expl, lambda idx, d=diff_expl: float(np.nanmean(d[idx])),
                                    review_impl, lambda idx, d=diff_impl: float(np.nanmean(d[idx])),
                                    seed_a=42, seed_b=542)
    side = bs.deciding_side(dd["point"], 0.0)
    dist, n_mc_sd, undecided = bs.mc_sd_gate(dd, 0.0, side)
    rows_out.append(dict(contrast="F3", group="diff_of_diff_explicit_minus_implicit", sub_label=exp,
                          stratum="explicit_minus_implicit", point=dd["point"], ci_lo=dd["lo"], ci_hi=dd["hi"],
                          ci_level=95, n_instances_explicit=dd["a"]["naive_n"], n_instances_implicit=dd["b"]["naive_n"],
                          n_reviews_explicit=dd["a"]["effective_n"], n_reviews_implicit=dd["b"]["effective_n"],
                          n_reviews_union=n_reviews_union,
                          boot_se=dd["boot_se"], mc_sd_lo=dd["mc_sd_lo"], mc_sd_hi=dd["mc_sd_hi"],
                          deciding_bound=0.0, deciding_side=side, n_mc_sd_from_bound=n_mc_sd,
                          undecided_at_b=undecided, B=20000, seed="42(explicit)/542(implicit), independent streams",
                          note="n_reviews_explicit + n_reviews_implicit is NOT a union (416 reviews contain both an "
                               "explicit and an implicit instance); n_reviews_union is the true count of distinct "
                               "reviews spanned by either stratum and equals the declared 2,460 test reviews."))
    print("F3", exp, dd["point"], dd["lo"], dd["hi"], flush=True)
print("F3 done t=%.1fs" % (time.time() - t_start), flush=True)

pd.DataFrame(rows_out).to_csv(os.path.join(WORK, "_checkpoint_faith.csv"), index=False)
print("checkpoint saved, n rows so far:", len(rows_out), flush=True)

plaus = ex.load_plaus_gold(id2rev)
print("plaus loaded", plaus.shape, "t=%.1fs" % (time.time() - t_start), flush=True)

plaus_locatable = plaus[plaus.has_gold == 1].copy()
p1_rows, p1i_rows = {}, {}
for strat, contrast_name in [("explicit", "P1"), ("implicit", "P1i")]:
    sub = plaus_locatable[plaus_locatable.stratum == strat]
    pivp = sub.pivot_table(index=["instance_id", "review_id"], columns="explainer", values="token_f1").reset_index()
    rev = pivp["review_id"].to_numpy()
    for exp in EXPLAINERS:
        diff = pivp[exp].to_numpy() - pivp["random"].to_numpy()
        bs.assert_aligned(rev, diff, context=contrast_name + " " + exp)
        ci = bs.boot_with_mc_sd(rev, lambda idx, d=diff: float(np.nanmean(d[idx])), seed=42)
        r = add(contrast_name, "token_f1_vs_random_locatable_gold", exp, strat, ci, 0.0,
                evaluated_set=ex.EVALUATED_SET_PRIMARY, k_rule=ex.K_RULE_PRIMARY)
        if contrast_name == "P1":
            p1_rows[exp] = r
        else:
            p1i_rows[exp] = r
        print(contrast_name, exp, strat, ci["point"], ci["lo"], ci["hi"], flush=True)

sub = plaus[plaus.stratum == "explicit"]
piv_auprc = sub.pivot_table(index=["instance_id", "review_id"], columns="explainer", values="auprc").reset_index()
rev_auprc = piv_auprc["review_id"].to_numpy()
for exp in EXPLAINERS:
    diff = piv_auprc[exp].to_numpy() - piv_auprc["random"].to_numpy()
    bs.assert_aligned(rev_auprc, diff, context="P2 " + exp)
    ci = bs.boot_with_mc_sd(rev_auprc, lambda idx, d=diff: float(np.nanmean(d[idx])), seed=42)
    add("P2", "auprc_vs_random", exp, "explicit", ci, 0.0, note="descriptive, no verdict word",
        evaluated_set=ex.EVALUATED_SET_PRIMARY, k_rule=ex.K_RULE_PRIMARY)

piv_el = plaus_locatable[plaus_locatable.stratum == "explicit"].pivot_table(
    index=["instance_id", "review_id"], columns="explainer", values="token_f1").reset_index()
piv_il = plaus_locatable[plaus_locatable.stratum == "implicit"].pivot_table(
    index=["instance_id", "review_id"], columns="explainer", values="token_f1").reset_index()
rev_el = piv_el["review_id"].to_numpy()
rev_il = piv_il["review_id"].to_numpy()
for exp in EXPLAINERS:
    diff_el = piv_el[exp].to_numpy() - piv_el["random"].to_numpy()
    diff_il = piv_il[exp].to_numpy() - piv_il["random"].to_numpy()
    bs.assert_aligned(rev_el, diff_el, context="P3(explicit half) " + exp)
    bs.assert_aligned(rev_il, diff_il, context="P3(implicit half) " + exp)
    dd = bs.diff_of_diff_with_mc_sd(rev_el, lambda idx, d=diff_el: float(np.nanmean(d[idx])),
                                    rev_il, lambda idx, d=diff_il: float(np.nanmean(d[idx])),
                                    seed_a=42, seed_b=542)
    side = bs.deciding_side(dd["point"], 0.0)
    dist, n_mc_sd, undecided = bs.mc_sd_gate(dd, 0.0, side)
    n_reviews_union_p3 = int(pd.concat([
        plaus_locatable.loc[plaus_locatable.stratum == "explicit", "review_id"],
        plaus_locatable.loc[plaus_locatable.stratum == "implicit", "review_id"]]).nunique())
    rows_out.append(dict(contrast="P3", group="diff_of_diff_plausibility", sub_label=exp,
                          stratum="explicit_minus_implicit", point=dd["point"], ci_lo=dd["lo"], ci_hi=dd["hi"],
                          ci_level=95, n_instances_explicit=dd["a"]["naive_n"], n_instances_implicit=dd["b"]["naive_n"],
                          n_reviews_explicit=dd["a"]["effective_n"], n_reviews_implicit=dd["b"]["effective_n"],
                          n_reviews_union=n_reviews_union_p3,
                          boot_se=dd["boot_se"], mc_sd_lo=dd["mc_sd_lo"], mc_sd_hi=dd["mc_sd_hi"],
                          deciding_bound=0.0, deciding_side=side, n_mc_sd_from_bound=n_mc_sd,
                          undecided_at_b=undecided, B=20000, seed="42(explicit)/542(implicit), independent streams",
                          evaluated_set=ex.EVALUATED_SET_PRIMARY, k_rule=ex.K_RULE_PRIMARY,
                          note="descriptive, no verdict word may be assigned. n_reviews_explicit + "
                               "n_reviews_implicit is NOT a union (reviews spanning both strata are counted "
                               "twice); n_reviews_union is the true distinct-review count across both."))
    print("P3", exp, dd["point"], dd["lo"], dd["hi"], flush=True)
print("P1/P1i/P2/P3 done t=%.1fs" % (time.time() - t_start), flush=True)

pd.DataFrame(rows_out).to_csv(os.path.join(WORK, "_checkpoint_plaus.csv"), index=False)

agree = ex.load_agree_k02(id2rev)
agree_expl = agree[agree.stratum == "explicit"].copy()
print("agree loaded", agree.shape, "t=%.1fs" % (time.time() - t_start), flush=True)

pair_key = {("shap", "lime"): "lime|shap", ("shap", "ig"): "ig|shap", ("lime", "ig"): "ig|lime"}
random_pair_key = {"shap": "random|shap", "lime": "lime|random", "ig": "ig|random"}

piv_fa = agree_expl.pivot_table(index=["instance_id", "review_id"], columns="pair", values="feature_agreement").reset_index()
piv_tau = agree_expl.pivot_table(index=["instance_id", "review_id"], columns="pair", values="kendall_tau_b").reset_index()
piv_rank = agree_expl.pivot_table(index=["instance_id", "review_id"], columns="pair", values="rank_agreement").reset_index()
piv_sign = agree_expl.pivot_table(index=["instance_id", "review_id"], columns="pair", values="sign_agreement").reset_index()
rev_ag = piv_fa["review_id"].to_numpy()
rev_tau = piv_tau["review_id"].to_numpy()
rev_rank = piv_rank["review_id"].to_numpy()
print("agreement pivot row counts: feature_agreement=%d kendall_tau_b=%d rank_agreement=%d sign_agreement=%d "
      "(kendall_tau_b is NaN, and its row DROPPED by pivot_table, for instances where every pair is undefined -- "
      "MINOR-8)" % (len(piv_fa), len(piv_tau), len(piv_rank), len(piv_sign)), flush=True)

a1t_rows, a1g_rows = {}, {}
for a, b in PAIRS:
    pk = pair_key[(a, b)]
    ra_key, rb_key = random_pair_key[a], random_pair_key[b]

    pair_val = piv_fa[pk].to_numpy()
    mean_with_random = (piv_fa[ra_key].to_numpy() + piv_fa[rb_key].to_numpy()) / 2.0
    diff = pair_val - mean_with_random
    bs.assert_aligned(rev_ag, diff, context="A1-fa " + a + b)
    ci = bs.boot_with_mc_sd(rev_ag, lambda idx, d=diff: float(np.nanmean(d[idx])), seed=42)
    add("A1", "feature_agreement_minus_mean_with_random", a + "-" + b, "explicit", ci, 0.0,
        note="descriptive, no verdict word")

    pair_val_t = piv_tau[pk].to_numpy()
    mean_with_random_t = (piv_tau[ra_key].to_numpy() + piv_tau[rb_key].to_numpy()) / 2.0
    diff_t = pair_val_t - mean_with_random_t
    bs.assert_aligned(rev_tau, diff_t, pair_val_t, context="A1-tau " + a + b)
    ci_t = bs.boot_with_mc_sd(rev_tau, lambda idx, d=diff_t: float(np.nanmean(d[idx])), seed=42)
    add("A1", "kendall_tau_b_minus_mean_with_random", a + "-" + b, "explicit", ci_t, 0.0,
        note="descriptive, no verdict word")

    bs.assert_aligned(rev_tau, pair_val_t, context="A1t " + a + b)
    ci_raw = bs.boot_with_mc_sd(rev_tau, lambda idx, d=pair_val_t: float(np.nanmean(d[idx])), seed=42)
    n_excluded_by_pivot_drop = len(rev_ag) - len(rev_tau)
    a1t_rows[(a, b)] = add("A1t", "raw_mean_kendall_tau_b", a + "-" + b, "explicit", ci_raw, 0.5,
                           note=("n_instances=%d vs A1g's %d for the SAME pair: %d instances have "
                                 "kendall_tau_b undefined for ALL pairs simultaneously (degenerate candidate "
                                 "set, n_candidates too small for tau-b) and pivot_table drops that ROW from "
                                 "piv_tau; feature_agreement/rank_agreement/sign_agreement never have this "
                                 "problem, so A1/A1g keep all 9624. Not a data-loss bug." % (
                                     len(rev_tau), len(rev_ag), n_excluded_by_pivot_drop)))

    gap = piv_rank[pk].to_numpy() - piv_sign[pk].to_numpy()
    bs.assert_aligned(rev_rank, gap, context="A1g " + a + b)
    ci_gap = bs.boot_with_mc_sd(rev_rank, lambda idx, d=gap: float(np.nanmean(d[idx])), seed=42)
    a1g_rows[(a, b)] = add("A1g", "rank_minus_sign_agreement_gap", a + "-" + b, "explicit", ci_gap, 0.0)
    print("A1/A1t/A1g", a, b, "t=%.1fs" % (time.time() - t_start), flush=True)

rr = agree_expl[agree_expl.pair == "random|random"]
inert_rows = []
for pk_name, real_pair in [("lime|shap", "shap-lime"), ("ig|shap", "shap-ig"), ("ig|lime", "lime-ig")]:
    real = agree_expl[agree_expl.pair == pk_name]
    inert_rows.append(dict(pair=real_pair,
                            feature_agreement_mean=real.feature_agreement.mean(),
                            sign_agreement_mean=real.sign_agreement.mean(),
                            rank_agreement_mean=real.rank_agreement.mean()))
inert_rows.append(dict(pair="random|random(floor)", feature_agreement_mean=rr.feature_agreement.mean(),
                        sign_agreement_mean=rr.sign_agreement.mean(), rank_agreement_mean=rr.rank_agreement.mean()))
pd.DataFrame(inert_rows).to_csv(os.path.join(OUT, "33b_clauseg_inertness_diagnostic.csv"), index=False)
manifest.record("33b_clauseg_inertness_diagnostic.csv")

rows_out.append(dict(contrast="A1_floor", group="random_random_cross_draw", sub_label="floor",
                      stratum="explicit", point=rr.feature_agreement.mean(), ci_lo=np.nan, ci_hi=np.nan,
                      ci_level=None, n_instances=len(rr), n_reviews=rr.review_id.nunique(), B=None,
                      note="kendall_tau_b_mean=%r; empirical floor, not a declared interval" % rr.kendall_tau_b.mean()))

faith_piv_all = pivot_value(faith, "mask", "comprehensiveness", "aopc", "explicit")
for exp in EXPLAINERS:
    sub = plaus[(plaus.stratum == "explicit") & (plaus.explainer == exp)][["instance_id", "token_f1"]]
    merged = faith_piv_all[["instance_id", "review_id", exp]].merge(sub, on="instance_id", how="inner")
    merged = merged.dropna(subset=[exp, "token_f1"])
    x = merged["token_f1"].to_numpy()
    y = merged[exp].to_numpy()
    rev_c1 = merged["review_id"].to_numpy()

    def stat_spearman(idx, x=x, y=y):
        return float(spearmanr(x[idx], y[idx])[0])

    bs.assert_aligned(rev_c1, x, y, context="C1 " + exp)
    ci = bs.boot_with_mc_sd(rev_c1, stat_spearman, seed=42)
    add("C1", "spearman_plausibility_vs_faithfulness", exp, "explicit", ci, 0.5,
        note="exact per-replicate re-ranking via scipy.stats.spearmanr inside absa_xai.metrics.cluster_bootstrap_statistic "
             "(no fixed-rank approximation)", evaluated_set=ex.EVALUATED_SET_PRIMARY, k_rule=ex.K_RULE_PRIMARY)
    print("C1", exp, ci["point"], ci["lo"], ci["hi"], flush=True)

pd.DataFrame(rows_out).to_csv(os.path.join(WORK, "_checkpoint_agree.csv"), index=False)
print("checkpoint 3 saved, n rows so far:", len(rows_out), "t=%.1fs" % (time.time() - t_start), flush=True)

usecols_pa = ["instance_id", "explainer", "operator", "axis", "kind", "value"]
chunks = []
for chunk in pd.read_csv(os.path.join(ROWS, "preadapted.csv"), usecols=usecols_pa, chunksize=200000):
    chunks.append(chunk[chunk.kind == "aopc"].copy())
pre = pd.concat(chunks, ignore_index=True)
pre = pre[(pre.operator == "mask") & (pre.axis == "comprehensiveness")]
pre["review_id"] = pre.instance_id.map(id2rev)
pre_piv = pre.pivot_table(index=["instance_id", "review_id"], columns="explainer", values="value").reset_index()

merged_x2 = pre_piv.merge(faith_piv_all, on=["instance_id", "review_id"], suffixes=("_pre", "_champ"))
rev_x2 = merged_x2["review_id"].to_numpy()
for exp in EXPLAINERS:
    diff = merged_x2[exp + "_pre"].to_numpy() - merged_x2[exp + "_champ"].to_numpy()
    bs.assert_aligned(rev_x2, diff, context="X2 " + exp)
    ci = bs.boot_with_mc_sd(rev_x2, lambda idx, d=diff: float(np.nanmean(d[idx])), seed=42)
    add("X2", "preadapted_minus_champion", exp, "explicit_1000subset", ci, 0.0,
        note="EXPLORE, explore:true, no verdict word")
    print("X2", exp, ci["point"], ci["lo"], ci["hi"], flush=True)

stab = pd.read_csv(os.path.join(ROWS, "stability.csv"))
lime_stab = stab[stab.explainer == "lime"]
cross_seed_mean = lime_stab["jaccard_k0.2"].mean()
cross_seed_sd = lime_stab["jaccard_k0.2"].std()

stab_cross = pd.read_csv(os.path.join(ROWS, "stability_cross_explainer.csv"))
stab_cross_k02 = stab_cross[stab_cross.k_frac == 0.2]
for pair_name, subset in [("lime-shap", stab_cross_k02[stab_cross_k02.pair == "lime|shap"]),
                          ("lime-ig", stab_cross_k02[stab_cross_k02.pair == "ig|lime"])]:
    m = subset.top_k_jaccard.mean()
    s = subset.top_k_jaccard.std()
    rows_out.append(dict(contrast="S1", group="lime_cross_seed_vs_cross_explainer", sub_label=pair_name,
                          stratum="validation_1000", point=cross_seed_mean - m, ci_lo=np.nan, ci_hi=np.nan,
                          ci_level=None, n_instances=len(subset), B=None,
                          cross_seed_mean=cross_seed_mean, cross_seed_sd=cross_seed_sd,
                          cross_explainer_mean=m, cross_explainer_sd=s,
                          note="cross_seed_mean=%.4f; cross_seed_sd=%.4f; cross_explainer_mean=%.4f; "
                               "cross_explainer_sd=%.4f; descriptive, no verdict word" % (
                                   cross_seed_mean, cross_seed_sd, m, s)))

faith_expl_cat = faith[(faith.operator == "mask") & (faith.axis == "comprehensiveness") & (faith.kind == "aopc")
                       & (faith.stratum == "explicit")].merge(test[["instance_id", "category"]], on="instance_id", how="left")
cat_rows = []
for exp in EXPLAINERS + ["random"]:
    sub = faith_expl_cat[faith_expl_cat.explainer == exp]
    samples, admitted_cats = [], []
    for cat, g in sub.groupby("category"):
        admitted = len(g) >= 30
        cat_rows.append(dict(explainer=exp, category=cat, n_instances=len(g),
                              mean=g.value.mean(), sd=g.value.std(), admitted=admitted))
        if admitted:
            samples.append(g.value.to_numpy())
            admitted_cats.append(cat)
    stat, p = (kruskal(*samples) if len(samples) >= 2 else (np.nan, np.nan))
    rows_out.append(dict(contrast="X1", group="per_category_omnibus", sub_label=exp, stratum="explicit",
                          point=stat, ci_lo=np.nan, ci_hi=np.nan, ci_level=None,
                          n_instances=sum(len(s) for s in samples), B=None,
                          note="Kruskal-Wallis substituted for the declared Friedman: no repeated-measures "
                               "blocking structure across categories was identifiable from absa_xai within budget "
                               "(documented limitation). p=%r; n_admitted_categories=%d; EXPLORATORY, no verdict "
                               "word (P5)" % (p, len(admitted_cats))))
pd.DataFrame(cat_rows).to_csv(os.path.join(OUT, "37b_per_category_detail.csv"), index=False)
manifest.record("37b_per_category_detail.csv")

faith_pl2 = faith[(faith.operator == "mask") & (faith.axis == "comprehensiveness") & (faith.kind == "aopc")]
piv_pl2 = faith_pl2.pivot_table(index=["instance_id", "review_id", "is_implicit"],
                                columns="explainer", values="value").reset_index()

gold_pl2_cols = ["instance_id", "explainer", "evaluated_set", "k_rule", "n_gold", "n_words", "has_gold_annotation"]
gold_pl2 = pd.read_csv(os.path.join(ROWS, "plausibility.csv"), usecols=gold_pl2_cols)
gold_pl2 = gold_pl2[(gold_pl2.evaluated_set == ex.EVALUATED_SET_PRIMARY) & (gold_pl2.k_rule == ex.K_RULE_PRIMARY)
                    & (gold_pl2.explainer == "ig")].copy()
gold_pl2_has = gold_pl2[gold_pl2.has_gold_annotation == 1].copy()
gold_pl2_has["ratio"] = gold_pl2_has.n_gold / gold_pl2_has.n_words
gold_pl2_has["decile"] = pd.qcut(gold_pl2_has["ratio"], 10, labels=False)
no_gold_ids_pl2 = gold_pl2[gold_pl2.has_gold_annotation == 0]["instance_id"]

merged_pl2 = piv_pl2.merge(gold_pl2_has[["instance_id", "decile", "ratio"]], on="instance_id", how="left")


def _drand_stat_pl2(impl_flags, values):
    def stat(idx):
        sub_impl = impl_flags[idx]
        sub_val = values[idx]
        i = sub_val[sub_impl == 1]
        e = sub_val[sub_impl == 0]
        if len(i) == 0 or len(e) == 0:
            return np.nan
        return float(i.mean() - e.mean())
    return stat


pl2_rows = []
for d in range(10):
    sub = merged_pl2[merged_pl2.decile == d]
    impl = sub["is_implicit"].to_numpy()
    val = sub["random"].to_numpy()
    clusters = sub["review_id"].to_numpy()
    ci = bs.boot_with_mc_sd(clusters, _drand_stat_pl2(impl, val), seed=42)
    pl2_rows.append(dict(decile=d, n=len(sub), n_instances_implicit=int((impl == 1).sum()),
                         n_instances_explicit=int((impl == 0).sum()), n_reviews=int(sub.review_id.nunique()),
                         ratio_lo=float(sub.ratio.min()) if len(sub) else np.nan,
                         ratio_hi=float(sub.ratio.max()) if len(sub) else np.nan,
                         point=ci["point"], ci95_lo=ci["lo"], ci95_hi=ci["hi"], B=ci.get("n_resamples"),
                         positive_point=bool(ci["point"] > 0), note=None))
sub = piv_pl2[piv_pl2.instance_id.isin(no_gold_ids_pl2)]
if len(sub) > 0:
    impl = sub["is_implicit"].to_numpy()
    val = sub["random"].to_numpy()
    clusters = sub["review_id"].to_numpy()
    ci = bs.boot_with_mc_sd(clusters, _drand_stat_pl2(impl, val), seed=42)
    pl2_rows.append(dict(decile=-1, n=len(sub), n_instances_implicit=int((impl == 1).sum()),
                         n_instances_explicit=int((impl == 0).sum()), n_reviews=int(sub.review_id.nunique()),
                         ratio_lo=None, ratio_hi=None, point=ci["point"], ci95_lo=ci["lo"], ci95_hi=ci["hi"],
                         B=ci.get("n_resamples"), positive_point=bool(ci["point"] > 0),
                         note="NO-GOLD-ANNOTATION cell (ratio undefined), decile=-1 by convention, NEVER merged "
                              "into the decile denominator (mirrors table_54b's own -1 convention)"))
else:
    pl2_rows.append(dict(decile=-1, n=0, n_instances_implicit=0, n_instances_explicit=0, n_reviews=0,
                         ratio_lo=None, ratio_hi=None, point=np.nan, ci95_lo=np.nan, ci95_hi=np.nan,
                         B=None, positive_point=None,
                         note="NO-GOLD-ANNOTATION cell is EMPTY on EduRABSA (has_gold_annotation==1 for all "
                              "10,537 test instances, explicit AND implicit, unlike OATS's 78.55% coverage -- "
                              " own declared denominator note); decile=-1 by convention, NEVER merged "
                              "into the decile denominator, kept as a checked-empty row rather than omitted"))
pl2_df = pd.DataFrame(pl2_rows)
n_pos_pl2 = int(pl2_df.loc[pl2_df.decile >= 0, "positive_point"].sum())
pl2_df["n_deciles_positive_of_10"] = n_pos_pl2
pl2_df["registered_as"] = "mandatory companion analysis, EduRABSA half"
pl2_df["binning_convention"] = ("pd.qcut(ratio, 10, labels=False) on n_gold/n_words, has_gold_annotation==1 "
                                "only -- same convention as 54b_oats_companion_deciles.csv")
pl2_df["source_files"] = "runs/explanation_audit/rows/{faithfulness,plausibility}.csv"
pl2_df["joint_readout_note"] = ("Compared to OATS's 54b as a DIRECTION only (never a magnitude, never "
                                "differenced) per the declaration; see 54c's own file for the plain-language "
                                "joint statement.")
pl2_df.to_csv(os.path.join(OUT, "54c_companion_deciles_edurabsa.csv"), index=False)
manifest.record("54c_companion_deciles_edurabsa.csv")
print(" (EduRABSA companion) done, n_deciles_positive_of_10=%d/10 t=%.1fs" % (
    n_pos_pl2, time.time() - t_start), flush=True)

merged_54d = merged_pl2[merged_pl2.decile.notna()].copy()
merged_54d["decile"] = merged_54d["decile"].astype(int)
assert len(merged_54d) == len(piv_pl2), (
    "54d: merged_pl2 dropped rows outside the qcut deciles -- EduRABSA is declared as "
    "100%% gold-annotated (own denominator note); if this fires, the assumption above is "
    "false and the estimand definitions must be revisited before trusting this table.")

_decile_labels_54d = merged_54d["decile"].to_numpy()
_impl_54d = merged_54d["is_implicit"].to_numpy()
_val_54d = merged_54d["random"].to_numpy()
_clusters_54d = merged_54d["review_id"].to_numpy()

_n_implicit_by_decile = {d: int(pl2_df.loc[pl2_df.decile == d, "n_instances_implicit"].iloc[0])
                         for d in range(10)}
_weights_composition = {d: _n_implicit_by_decile[d] / sum(_n_implicit_by_decile.values())
                        for d in range(10)}
_weights_equal = {d: 1.0 / 10 for d in range(10)}


def _weighted_composite_stat_factory(decile_labels, impl_flags, values, weights):
    def stat(idx):
        d_sub = decile_labels[idx]
        i_sub = impl_flags[idx]
        v_sub = values[idx]
        num, wsum = 0.0, 0.0
        for d, w in weights.items():
            m = d_sub == d
            ii = v_sub[m & (i_sub == 1)]
            ee = v_sub[m & (i_sub == 0)]
            if len(ii) == 0 or len(ee) == 0:
                continue
            num += w * (float(ii.mean()) - float(ee.mean()))
            wsum += w
        return num / wsum if wsum > 0 else np.nan
    return stat


def _raw_drand_stat(idx, impl_flags=_impl_54d, values=_val_54d):
    ii = values[idx][impl_flags[idx] == 1]
    ee = values[idx][impl_flags[idx] == 0]
    return float(ii.mean() - ee.mean())


_ci_raw_54d = bs.boot_with_mc_sd(_clusters_54d, _raw_drand_stat, seed=42)
_rows_54d = [dict(estimand="UNBINNED_RAW_REFERENCE",
                  description="D_rand = AOPC-comprehensiveness(random|implicit) - "
                              "AOPC-comprehensiveness(random|explicit), no decile binning, "
                              "recomputed here on the same population as the two composites "
                              "below (self-contained cross-check of the externally-quoted "
                              "0.0537 reference)",
                  point=_ci_raw_54d["point"], ci95_lo=_ci_raw_54d["lo"], ci95_hi=_ci_raw_54d["hi"],
                  share_of_raw_gap_removed=0.0, weight_definition="n/a", n=len(merged_54d),
                  n_reviews=int(merged_54d.review_id.nunique()))]
for _name, _weights in [("IMPLICIT_COMPOSITION_WEIGHTED", _weights_composition),
                        ("EQUAL_DECILE_WEIGHTED", _weights_equal)]:
    _stat = _weighted_composite_stat_factory(_decile_labels_54d, _impl_54d, _val_54d, _weights)
    _ci = bs.boot_with_mc_sd(_clusters_54d, _stat, seed=42)
    _share_removed = 1.0 - (_ci["point"] / _ci_raw_54d["point"])

    def _share_stat(idx, _stat=_stat):
        raw_r = _raw_drand_stat(idx)
        comp_r = _stat(idx)
        if raw_r == 0 or not np.isfinite(raw_r) or not np.isfinite(comp_r):
            return np.nan
        return 1.0 - (comp_r / raw_r)
    _ci_share = bs.boot_with_mc_sd(_clusters_54d, _share_stat, seed=42)
    _share_replicates = bs.replicates(_clusters_54d, _share_stat, bs.B, 42)
    _n_nan_share = int(np.sum(~np.isfinite(_share_replicates)))
    assert _n_nan_share == 0, (
        "54d/%s: %d of %d SHARE bootstrap replicates are non-finite (a resample's raw D_rand "
        "point estimate hit exactly 0, or a decile's weighted composite excluded every decile) "
        "-- the percentile CI on the share would be computed over fewer than B finite draws; "
        "investigate before banking, do not silently drop them."
        % (_name, _n_nan_share, bs.B))
    assert abs(_ci_share["point"] - _share_removed) < 1e-9, (
        "54d/%s: the joint-bootstrap share statistic's point estimate (%r) disagrees with the "
        "already-computed 1 - composite/raw point (%r) -- they must be the identical ratio "
        "evaluated on the unresampled sample." % (_name, _ci_share["point"], _share_removed))

    _rows_54d.append(dict(
        estimand=_name,
        description=("Decile-composite D_rand, weighted by the IMPLICIT stratum's own decile "
                     "composition (w_d proportional to how many implicit instances fall in "
                     "decile d)" if _name == "IMPLICIT_COMPOSITION_WEIGHTED" else
                     "Decile-composite D_rand, EQUAL weight per decile (w_d = 1/10 for all d)"),
        point=_ci["point"], ci95_lo=_ci["lo"], ci95_hi=_ci["hi"],
        share_of_raw_gap_removed=_share_removed,
        share_of_raw_gap_removed_ci95_lo=_ci_share["lo"],
        share_of_raw_gap_removed_ci95_hi=_ci_share["hi"],
        share_ci_kind="joint review-clustered bootstrap (B=%d, seed=42): 1 - composite(idx)/raw(idx) "
                      "evaluated on the SAME resampled index array per replicate, not a "
                      "combination of the composite's and the raw reference's separately-computed "
                      "CIs (independent code review)." % bs.B,
        weight_definition=json.dumps({str(d): round(w, 6) for d, w in _weights.items()}),
        n=len(merged_54d), n_reviews=int(merged_54d.review_id.nunique())))
pl2d_df = pd.DataFrame(_rows_54d)
pl2d_df["registered_as"] = ("NOT DECLARED. Descriptive re-analysis of banked 54c rows, used "
                            "for the paper's density-explains-part-of-the-gap sentence.")
pl2d_df["binning_convention"] = ("SAME pd.qcut(ratio,10) decile assignment and review-clustered "
                                 "bootstrap (B=%d, seed=42) as 54c; weights are FIXED from the "
                                 "unresampled sample (see module comment above 54d's block)."
                                 % bs.B)
pl2d_df["source_files"] = "runs/explanation_audit/rows/{faithfulness,plausibility}.csv; " \
                          "54c_companion_deciles_edurabsa.csv (decile assignment only, " \
                          "not the CIs -- those are recomputed jointly here, not combined)"
pl2d_df.to_csv(os.path.join(OUT, "54d_density_weighted_summary.csv"), index=False)
manifest.record("54d_density_weighted_summary.csv")
print("54d (density-weighted composite) done: raw=%.6f, "
      "implicit-composition-weighted=%.6f (removes %.1f%%), equal-weighted=%.6f "
      "(removes %.1f%%) t=%.1fs" % (
          _ci_raw_54d["point"], _rows_54d[1]["point"], 100 * _rows_54d[1]["share_of_raw_gap_removed"],
          _rows_54d[2]["point"], 100 * _rows_54d[2]["share_of_raw_gap_removed"],
          time.time() - t_start), flush=True)

usecols_pa_seed = usecols_pa + ["model_seed"]
chunks = []
for chunk in pd.read_csv(os.path.join(ROWS, "seed_sensitivity.csv"), usecols=usecols_pa_seed, chunksize=200000):
    chunks.append(chunk[chunk.kind == "aopc"].copy())
seedsens = pd.concat(chunks, ignore_index=True)
seedsens = seedsens[(seedsens.operator == "mask") & (seedsens.axis == "comprehensiveness")]
for exp in EXPLAINERS + ["random"]:
    sub = seedsens[seedsens.explainer == exp]
    rows_out.append(dict(contrast="A11", group="seed_sensitivity_aopc_comprehensiveness", sub_label=exp,
                          stratum="explicit_500subset_4seeds", point=sub.value.mean(), ci_lo=np.nan, ci_hi=np.nan,
                          ci_level=None, n_instances=len(sub), B=None,
                          note="EXPLORE, descriptive only, no confirmatory contrast (seeds 43,44,45,46)"))
    for seed_val, seed_sub in sub.groupby("model_seed"):
        rows_out.append(dict(contrast="A11_perseed", group="seed_sensitivity_aopc_comprehensiveness", sub_label=exp,
                              stratum="explicit_500subset_4seeds", point=seed_sub.value.mean(), ci_lo=np.nan,
                              ci_hi=np.nan, ci_level=None, n_instances=len(seed_sub), B=None, seed=int(seed_val),
                              note="EXPLORE, descriptive only, no confirmatory contrast; axis=aopc_comprehensiveness"))

usecols_plaus_seed = ["instance_id", "explainer", "evaluated_set", "k_rule", "token_f1", "has_gold",
                       "is_implicit", "stratum", "model_seed"]
plaus_seedsens = pd.read_csv(os.path.join(ROWS, "seed_sensitivity_plausibility.csv"), usecols=usecols_plaus_seed)
plaus_seedsens = plaus_seedsens[(plaus_seedsens.evaluated_set == ex.EVALUATED_SET_PRIMARY)
                                & (plaus_seedsens.k_rule == ex.K_RULE_PRIMARY)
                                & (plaus_seedsens.has_gold == 1)]
n_dropped_not_locatable = int(((plaus_seedsens.evaluated_set == ex.EVALUATED_SET_PRIMARY)
                               & (plaus_seedsens.k_rule == ex.K_RULE_PRIMARY)).sum()) - len(plaus_seedsens)
for exp in EXPLAINERS + ["random"]:
    sub = plaus_seedsens[plaus_seedsens.explainer == exp]
    rows_out.append(dict(contrast="A11p", group="seed_sensitivity_token_f1_plausibility", sub_label=exp,
                          stratum="explicit_500subset_4seeds", point=sub.token_f1.mean(), ci_lo=np.nan,
                          ci_hi=np.nan, ci_level=None, n_instances=len(sub), B=None,
                          evaluated_set=ex.EVALUATED_SET_PRIMARY, k_rule=ex.K_RULE_PRIMARY,
                          note="EXPLORE, descriptive only, no confirmatory contrast (seeds 43,44,45,46); "
                               "token-F1 at locatable gold length, same evaluated_set/k_rule as P1; "
                               "n_dropped_not_locatable_gold=%d" % n_dropped_not_locatable))
    for seed_val, seed_sub in sub.groupby("model_seed"):
        rows_out.append(dict(contrast="A11_perseed", group="seed_sensitivity_token_f1_plausibility", sub_label=exp,
                              stratum="explicit_500subset_4seeds", point=seed_sub.token_f1.mean(), ci_lo=np.nan,
                              ci_hi=np.nan, ci_level=None, n_instances=len(seed_sub), B=None, seed=int(seed_val),
                              evaluated_set=ex.EVALUATED_SET_PRIMARY, k_rule=ex.K_RULE_PRIMARY,
                              note="EXPLORE, descriptive only, no confirmatory contrast; axis=token_f1_plausibility"))

print("ALL CONTRASTS COMPUTED t=%.1fs, n_rows=%d" % (time.time() - t_start, len(rows_out)), flush=True)
final_df = pd.DataFrame(rows_out)
raw_path = raw_contrasts_io.write_raw_contrasts(final_df, OUT)
print("saved", raw_path, final_df.shape, flush=True)
