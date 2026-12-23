import json, os, itertools
import numpy as np, pandas as pd
import common as C
from absa_xai import metrics as MM
from scipy import stats

OUT = C.OUT
NB = C.BOOT_N
BS = C.BOOT_SEED
T1 = C.T_BIND
T2 = C.T_SENS

runs = C.load_runs()
by_tag = {os.path.basename(r["_file"])[:-5]: r for r in runs}

def val_mean(model, loss):
    return float(np.mean([by_tag[C.arm_tag(model, loss, s)]["val"]["macro_f1"] for s in C.SEEDS]))

def test_mean(model, loss, key="macro_f1"):
    return float(np.mean([C.ARMS[C.arm_tag(model, loss, s)][key] for s in C.SEEDS]))

VAL_BEST = {m: max(C.LOSSES, key=lambda l: val_mean(m, l)) for m in C.ENCODERS}
TEST_BEST = {m: max(C.LOSSES, key=lambda l: test_mean(m, l)) for m in C.ENCODERS}
print("validation-best loss per encoder:", VAL_BEST)
print("test-best loss per encoder      :", TEST_BEST)
for m in C.ENCODERS:
    print("  %-24s val: %s  test-mean-of-val-best %.6f | test-best: %s %.6f | loss-avg %.6f" %
          (m, {l: round(val_mean(m, l), 6) for l in C.LOSSES}, test_mean(m, VAL_BEST[m]),
           TEST_BEST[m], test_mean(m, TEST_BEST[m]),
           float(np.mean([test_mean(m, l) for l in C.LOSSES]))))

def tags_of(model, loss):
    return [C.arm_tag(model, loss, s) for s in C.SEEDS]

def paired_ci(tagsA, tagsB, stat, alpha=0.05, n_resamples=None, with_mc_sd=False):
    """Seed-averaged, review-clustered paired bootstrap of a metric difference."""
    if stat == "macro_f1":
        PA = [C.preds(t) for t in tagsA]; PB = [C.preds(t) for t in tagsB]
        def f(idx):
            g = C.GOLD[idx]
            return (np.mean([C.mf1_fast(g, p[idx]) for p in PA])
                    - np.mean([C.mf1_fast(g, p[idx]) for p in PB]))
    elif stat == "f1_neutral":
        PA = [C.preds(t) for t in tagsA]; PB = [C.preds(t) for t in tagsB]
        def f(idx):
            g = C.GOLD[idx]
            return (np.mean([C.f1_class_fast(g, p[idx], 2) for p in PA])
                    - np.mean([C.f1_class_fast(g, p[idx], 2) for p in PB]))
    elif stat == "ece":
        QA = [(C.probs(t).max(1), C.probs(t).argmax(1) == C.GOLD) for t in tagsA]
        QB = [(C.probs(t).max(1), C.probs(t).argmax(1) == C.GOLD) for t in tagsB]
        def f(idx):
            return (np.mean([C.ece_fast(c[idx], k[idx]) for c, k in QA])
                    - np.mean([C.ece_fast(c[idx], k[idx]) for c, k in QB]))
    elif stat == "accuracy":
        PA = [C.preds(t) for t in tagsA]; PB = [C.preds(t) for t in tagsB]
        def f(idx):
            g = C.GOLD[idx]
            return (np.mean([(p[idx] == g).mean() for p in PA])
                    - np.mean([(p[idx] == g).mean() for p in PB]))
    else:
        raise ValueError(stat)
    if with_mc_sd:
        return C.boot_with_mc_sd(C.REVIEW_ID, f, n_resamples or NB, alpha, BS)
    return MM.cluster_bootstrap_statistic(C.REVIEW_ID, f, n_resamples=(n_resamples or NB),
                                          alpha=alpha, seed=BS)

def arm_statistic(tags, stat):
    """The seed-averaged statistic callable for one arm, as a function of an index array.
    """
    if stat == "macro_f1":
        P = [C.preds(t) for t in tags]
        return lambda idx: float(np.mean([C.mf1_fast(C.GOLD[idx], p[idx]) for p in P]))
    if stat == "f1_neutral":
        P = [C.preds(t) for t in tags]
        return lambda idx: float(np.mean([C.f1_class_fast(C.GOLD[idx], p[idx], 2) for p in P]))
    if stat == "accuracy":
        P = [C.preds(t) for t in tags]
        return lambda idx: float(np.mean([(p[idx] == C.GOLD[idx]).mean() for p in P]))
    if stat == "ece":
        Q = [(C.probs(t).max(1), C.probs(t).argmax(1) == C.GOLD) for t in tags]
        return lambda idx: float(np.mean([C.ece_fast(c[idx], k[idx]) for c, k in Q]))
    raise ValueError("arm_statistic: unknown stat %r" % (stat,))


def arm_ci(tags, stat="macro_f1", alpha=0.05):
    """Seed-averaged, review-clustered CI on one arm's metric."""
    return MM.cluster_bootstrap_statistic(C.REVIEW_ID, arm_statistic(tags, stat),
                                          n_resamples=NB, alpha=alpha, seed=BS)

def mcnemar_by_seed(tagsA, tagsB, alternative="two-sided"):
    out = []
    for ta, tb in zip(tagsA, tagsB):
        r = MM.mcnemar_exact(C.correct(ta), C.correct(tb), alternative=alternative)
        out.append(r)
    return out

RES = {}

pairs = list(itertools.combinations(C.ENCODERS, 2))
rows = []
for defn, sel in (("validation-best loss (primary)", VAL_BEST),
                  ("test-best loss (sensitivity; selection on test)", TEST_BEST)):
    p_c1, p_c2_by_seed = {}, {s: {} for s in C.SEEDS}
    tmp = {}
    for a, b in pairs:
        ta, tb = tags_of(a, sel[a]), tags_of(b, sel[b])
        va = np.array([C.ARMS[t]["macro_f1"] for t in ta])
        vb = np.array([C.ARMS[t]["macro_f1"] for t in tb])
        w = MM.wilcoxon(va, vb, alternative="two-sided")
        ci2000 = paired_ci(ta, tb, "macro_f1", alpha=0.05, n_resamples=C.BOOT_N)
        ci = paired_ci(ta, tb, "macro_f1", alpha=0.05, n_resamples=C.BOOT_N_HIGH)
        mc = mcnemar_by_seed(ta, tb, "two-sided")
        key = a + " vs " + b
        p_c1[key] = w["p_value"]
        for i, s in enumerate(C.SEEDS):
            p_c2_by_seed[s][key] = mc[i].p_value
        tmp[key] = dict(pair=key, arm_a=a + "_" + sel[a], arm_b=b + "_" + sel[b],
                        definition=defn,
                        mean_a=float(va.mean()), std_a=float(va.std(ddof=1)),
                        mean_b=float(vb.mean()), std_b=float(vb.std(ddof=1)),
                        delta=float(va.mean() - vb.mean()),
                        c1p_ci_lo=ci["lo"], c1p_ci_hi=ci["hi"], c1p_point=ci["point"],
                        c1p_excludes_0=bool(ci["lo"] > 0 or ci["hi"] < 0),
                        c1p_n_resamples=C.BOOT_N_HIGH,
                        c1p_ci_lo_B2000=ci2000["lo"], c1p_ci_hi_B2000=ci2000["hi"],
                        c1p_point_B2000=ci2000["point"],
                        c1p_excludes_0_B2000=bool(ci2000["lo"] > 0 or ci2000["hi"] < 0),
                        c1_wilcoxon_p=w["p_value"], c1_rank_biserial=w["rank_biserial"],
                        c2_b_mean=float(np.mean([m.b for m in mc])),
                        c2_c_mean=float(np.mean([m.c for m in mc])),
                        c2_b_by_seed=json.dumps([m.b for m in mc]),
                        c2_c_by_seed=json.dumps([m.c for m in mc]),
                        c2_p_by_seed=json.dumps([m.p_value for m in mc]))
    holm_c1 = MM.holm(p_c1)
    holm_c2 = {s: MM.holm(p_c2_by_seed[s]) for s in C.SEEDS}
    for key, d in tmp.items():
        d["c1_wilcoxon_p_holm"] = holm_c1[key]
        ph = [holm_c2[s][key] for s in C.SEEDS]
        d["c2_p_holm_by_seed"] = json.dumps(ph)
        d["c2_p_holm_max"] = float(max(ph))
        d["c2_p_holm_median"] = float(np.median(ph))
        d["c2_survives_holm_all5"] = bool(max(ph) < 0.05)
        d["tie_at_T_0.010330"] = bool(MM.is_tie(d["delta"], T1, floor=T1))
        d["tie_at_T_0.013889"] = bool(MM.is_tie(d["delta"], T2, floor=T2))
        assert d["c1p_excludes_0"] == d["c1p_excludes_0_B2000"], (
            "C1' excludes-0 decision for %r (definition=%r) MOVED between "
            "B=2,000 (%r) and B=20,000 (%r). That changes a P1-adjudicating "
            "decision and is a deliberate decision, not an analysis one. STOP." %
            (d["pair"], d["definition"], d["c1p_excludes_0_B2000"], d["c1p_excludes_0"]))
        rows.append(d)
C1 = pd.DataFrame(rows)
C1.to_csv(os.path.join(OUT, "04_encoder_pairs.csv"), index=False)
print("\n=== C1/C1'/C2 (primary definition) ===")
print(C1[C1.definition.str.startswith("validation")][
    ["pair", "delta", "c1p_ci_lo", "c1p_ci_hi", "c1_wilcoxon_p_holm",
     "c2_b_mean", "c2_c_mean", "c2_p_holm_max", "tie_at_T_0.010330",
     "tie_at_T_0.013889"]].to_string(index=False))

rows = []
p_tost = {}
for m in C.ENCODERS:
    tf, tw = tags_of(m, "focal_g2"), tags_of(m, "wce")
    vf = np.array([C.ARMS[t]["macro_f1"] for t in tf])
    vw = np.array([C.ARMS[t]["macro_f1"] for t in tw])
    to = MM.tost(vf, vw, bound=0.01)
    ci90_lowB = paired_ci(tf, tw, "macro_f1", alpha=0.10, with_mc_sd=True)
    ci90 = paired_ci(tf, tw, "macro_f1", alpha=0.10,
                     n_resamples=C.BOOT_N_HIGH, with_mc_sd=True)
    ci95 = paired_ci(tf, tw, "macro_f1", alpha=0.05)
    p_tost[m] = to["p_value"]
    _, k_lo_low, need_low = C.mc_sd_gate(ci90_lowB, -0.01, "lo")
    d_lo, k_lo, _ = C.mc_sd_gate(ci90, -0.01, "lo")
    rows.append(dict(encoder=m, mean_focal=float(vf.mean()), std_focal=float(vf.std(ddof=1)),
                     mean_wce=float(vw.mean()), std_wce=float(vw.std(ddof=1)),
                     delta_focal_minus_wce=float(vf.mean() - vw.mean()),
                     c3_tost_bound=0.01, c3_tost_p=to["p_value"], c3_tost_equivalent=to["equivalent"],
                     c3p_ci90_lo=ci90["lo"], c3p_ci90_hi=ci90["hi"], c3p_point=ci90["point"],
                     c3p_ci90_half_width=float((ci90["hi"] - ci90["lo"]) / 2),
                     c3p_ci90_within_pm001=bool(ci90["lo"] > -0.01 and ci90["hi"] < 0.01),
                     c3p_ci90_n_resamples=int(ci90["n_resamples"]),
                     c3p_ci90_mc_sd_lo=ci90["mc_sd_lo"], c3p_ci90_mc_sd_hi=ci90["mc_sd_hi"],
                     c3p_ci90_lo_margin_to_bound=d_lo,
                     c3p_ci90_lo_margin_in_mc_sd=k_lo,
                     c3p_ci90_lo_B2000=ci90_lowB["lo"], c3p_ci90_hi_B2000=ci90_lowB["hi"],
                     c3p_ci90_mc_sd_lo_B2000=ci90_lowB["mc_sd_lo"],
                     c3p_ci90_lo_margin_in_mc_sd_B2000=k_lo_low,
                     c3p_ci90_B2000_was_undecidable=need_low,
                     c3p_ci90_within_pm001_at_B2000=bool(ci90_lowB["lo"] > -0.01
                                                         and ci90_lowB["hi"] < 0.01),
                     c3p_ci90_verdict_stable_across_B=bool(
                         (ci90["lo"] > -0.01 and ci90["hi"] < 0.01)
                         == (ci90_lowB["lo"] > -0.01 and ci90_lowB["hi"] < 0.01)),
                     c3p_ci95_lo=ci95["lo"], c3p_ci95_hi=ci95["hi"],
                     c3p_ci95_n_resamples=int(ci95["n_resamples"]),
                     tie_at_T1=bool(MM.is_tie(vf.mean() - vw.mean(), T1, floor=T1)),
                     tie_at_T2=bool(MM.is_tie(vf.mean() - vw.mean(), T2, floor=T2))))
h = MM.holm(p_tost)
for r in rows:
    r["c3_tost_p_holm"] = h[r["encoder"]]
C3 = pd.DataFrame(rows)
_bad = []
for r in rows:
    for end, bound, sd in (("lo", -0.01, r["c3p_ci90_mc_sd_lo"]),
                           ("hi", +0.01, r["c3p_ci90_mc_sd_hi"])):
        e = r["c3p_ci90_" + end]
        if abs(e - bound) < 2 * sd:
            _bad.append("%s %s endpoint %.6f is only %.2f MC SD from %+0.2f at B=%d"
                        % (r["encoder"], end, e, abs(e - bound) / sd, bound,
                           r["c3p_ci90_n_resamples"]))
assert not _bad, "resample gate: under-resampled deciding interval(s): " + "; ".join(_bad)
C3.to_csv(os.path.join(OUT, "05_focal_vs_wce.csv"), index=False)
print("\n=== C3/C3' focal vs WCE   90%% CI at B = %d, B = 2,000 retained beside it ===" % C.BOOT_N_HIGH)
print(C3[["encoder", "delta_focal_minus_wce", "c3p_ci90_lo", "c3p_ci90_hi",
          "c3p_ci90_within_pm001", "c3p_ci90_lo_B2000", "c3p_ci90_hi_B2000",
          "c3p_ci90_lo_margin_in_mc_sd", "c3p_ci90_lo_margin_in_mc_sd_B2000",
          "c3p_ci90_verdict_stable_across_B", "c3_tost_p"]].to_string(index=False))

rows = []
for m in C.ENCODERS:
    tf, tc = tags_of(m, "focal_g2"), tags_of(m, "ce")
    ef = np.array([C.ARMS[t]["ece"] for t in tf])
    ec = np.array([C.ARMS[t]["ece"] for t in tc])
    w = MM.wilcoxon(ef, ec, alternative="less")
    k = int((ef < ec).sum())
    sign_p = float(stats.binomtest(k, 5, 0.5, alternative="greater").pvalue)
    ci = paired_ci(tf, tc, "ece", alpha=0.05)
    rows.append(dict(encoder=m, mean_ece_focal=float(ef.mean()), std_ece_focal=float(ef.std(ddof=1)),
                     mean_ece_ce=float(ec.mean()), std_ece_ce=float(ec.std(ddof=1)),
                     delta_ece_focal_minus_ce=float(ef.mean() - ec.mean()),
                     relative_ece_reduction=float((ec.mean() - ef.mean()) / ec.mean()),
                     c4p_ci95_lo=ci["lo"], c4p_ci95_hi=ci["hi"], c4p_point=ci["point"],
                     c4p_ci_below_0=bool(ci["hi"] < 0), c4p_ci_above_0=bool(ci["lo"] > 0),
                     c4_wilcoxon_p_less_uncorrected=w["p_value"],
                     c4_seeds_focal_better=k,
                     c4_sign_test_p_uncorrected=sign_p,
                     ece_by_seed_focal=json.dumps(ef.tolist()),
                     ece_by_seed_ce=json.dumps(ec.tolist())))
C4 = pd.DataFrame(rows)
C4.to_csv(os.path.join(OUT, "06_calibration.csv"), index=False)
print("\n=== C4/C4' focal vs CE, ECE ===")
print(C4[["encoder", "mean_ece_focal", "mean_ece_ce", "delta_ece_focal_minus_ce",
          "relative_ece_reduction", "c4p_ci95_lo", "c4p_ci95_hi",
          "c4_seeds_focal_better"]].to_string(index=False))

rows = []
p_c5 = {}
for m in C.ENCODERS:
    tw, tc = tags_of(m, "wce"), tags_of(m, "ce")
    nw = np.array([C.ARMS[t]["per_class"]["f1"][2] for t in tw])
    nc = np.array([C.ARMS[t]["per_class"]["f1"][2] for t in tc])
    mw = np.array([C.ARMS[t]["macro_f1"] for t in tw])
    mc_ = np.array([C.ARMS[t]["macro_f1"] for t in tc])
    w = MM.wilcoxon(nw, nc, alternative="greater")
    p_c5[m] = w["p_value"]
    ci = paired_ci(tw, tc, "f1_neutral", alpha=0.05)
    cim = paired_ci(tw, tc, "macro_f1", alpha=0.05)
    rows.append(dict(encoder=m,
                     mean_neutral_f1_wce=float(nw.mean()), std_neutral_f1_wce=float(nw.std(ddof=1)),
                     mean_neutral_f1_ce=float(nc.mean()), std_neutral_f1_ce=float(nc.std(ddof=1)),
                     delta_neutral_f1=float(nw.mean() - nc.mean()),
                     c5p_ci95_lo=ci["lo"], c5p_ci95_hi=ci["hi"], c5p_point=ci["point"],
                     c5p_excludes_0=bool(ci["lo"] > 0 or ci["hi"] < 0),
                     c5_wilcoxon_p_greater=w["p_value"],
                     delta_macro_f1_wce_minus_ce=float(mw.mean() - mc_.mean()),
                     macro_f1_ci95_lo=cim["lo"], macro_f1_ci95_hi=cim["hi"],
                     macro_f1_loss_exceeds_T1=bool((mc_.mean() - mw.mean()) > T1),
                     macro_f1_loss_exceeds_T2=bool((mc_.mean() - mw.mean()) > T2)))
h = MM.holm(p_c5)
for r in rows:
    r["c5_wilcoxon_p_holm"] = h[r["encoder"]]
C5 = pd.DataFrame(rows)
C5.to_csv(os.path.join(OUT, "07_neutral_class.csv"), index=False)
print("\n=== C5/C5' WCE vs CE, Neutral-F1 ===")
print(C5[["encoder", "delta_neutral_f1", "c5p_ci95_lo", "c5p_ci95_hi",
          "delta_macro_f1_wce_minus_ce", "c5_wilcoxon_p_holm"]].to_string(index=False))

rows = []
p_c6 = {s: {} for s in C.SEEDS}
tmp = {}
for m in C.ENCODERS:
    tr = [C.arm_tag(m, "ce", s) + "__threshold" for s in C.SEEDS]
    tc = tags_of(m, "ce")
    vr = np.array([C.ARMS[t]["macro_f1"] for t in tr])
    vc = np.array([C.ARMS[t]["macro_f1"] for t in tc])
    best_trained_test = max(C.LOSSES, key=lambda l: test_mean(m, l))
    bt_test = test_mean(m, best_trained_test)
    bt_val = test_mean(m, VAL_BEST[m])
    ci = paired_ci(tr, tc, "macro_f1", alpha=0.05)
    cia = paired_ci(tr, tc, "accuracy", alpha=0.05)
    mc = mcnemar_by_seed(tr, tc, "two-sided")
    for i, s in enumerate(C.SEEDS):
        p_c6[s][m] = mc[i].p_value
    tmp[m] = dict(encoder=m,
                  mean_macro_f1_rule=float(vr.mean()), std_macro_f1_rule=float(vr.std(ddof=1)),
                  mean_macro_f1_ce=float(vc.mean()), std_macro_f1_ce=float(vc.std(ddof=1)),
                  best_trained_loss_on_test=best_trained_test,
                  mean_macro_f1_best_trained_test=bt_test,
                  best_trained_loss_on_val=VAL_BEST[m],
                  mean_macro_f1_best_trained_val=bt_val,
                  delta_rule_minus_best_trained_test=float(vr.mean() - bt_test),
                  delta_rule_minus_best_trained_val=float(vr.mean() - bt_val),
                  within_pm001_of_best_trained_test=bool(abs(vr.mean() - bt_test) <= 0.01),
                  delta_rule_minus_ce=float(vr.mean() - vc.mean()),
                  c6p_ci95_lo=ci["lo"], c6p_ci95_hi=ci["hi"], c6p_point=ci["point"],
                  c6p_ci_excludes_0_low_side=bool(ci["hi"] < 0),
                  mean_accuracy_rule=float(np.mean([C.ARMS[t]["accuracy"] for t in tr])),
                  mean_accuracy_ce=float(np.mean([C.ARMS[t]["accuracy"] for t in tc])),
                  delta_accuracy_rule_minus_ce=float(np.mean([C.ARMS[t]["accuracy"] for t in tr])
                                                     - np.mean([C.ARMS[t]["accuracy"] for t in tc])),
                  acc_ci95_lo=cia["lo"], acc_ci95_hi=cia["hi"],
                  c6_b_by_seed=json.dumps([m_.b for m_ in mc]),
                  c6_c_by_seed=json.dumps([m_.c for m_ in mc]),
                  c6_p_by_seed=json.dumps([m_.p_value for m_ in mc]))
holm_c6 = {s: MM.holm(p_c6[s]) for s in C.SEEDS}
for m, d in tmp.items():
    ph = [holm_c6[s][m] for s in C.SEEDS]
    d["c6_p_holm_by_seed"] = json.dumps(ph)
    d["c6_p_holm_max"] = float(max(ph))
    d["c6_survives_holm_all5"] = bool(max(ph) < 0.05)
    d["beaten_by_trained_loss_by_more_than_T1"] = bool((d["mean_macro_f1_best_trained_test"]
                                                        - d["mean_macro_f1_rule"]) > T1)
    d["beaten_by_trained_loss_by_more_than_T2"] = bool((d["mean_macro_f1_best_trained_test"]
                                                        - d["mean_macro_f1_rule"]) > T2)
    rows.append(d)
C6 = pd.DataFrame(rows)
C6.to_csv(os.path.join(OUT, "08_posthoc_rule.csv"), index=False)
print("\n=== C6/C6' post-hoc rule ===")
print(C6[["encoder", "mean_macro_f1_rule", "mean_macro_f1_best_trained_test",
          "delta_rule_minus_best_trained_test", "delta_rule_minus_ce",
          "c6p_ci95_lo", "c6p_ci95_hi", "delta_accuracy_rule_minus_ce",
          "c6_p_holm_max"]].to_string(index=False))

best_tags = [C.BEST_ASC_ARM + "_seed%d" % s for s in C.SEEDS]
doc_tags = ["roberta-base_ce_text_pair_doclevel_seed%d" % s for s in C.SEEDS]
svm_tags = ["svm_tfidf_seed%d" % s for s in C.SEEDS]
rows = []
for name, other, alt in (("C7 best-ASC vs document-level arm 1 (aspect-blind)", doc_tags, "two-sided"),
                         ("C8 best-ASC vs SVM+TF-IDF floor", svm_tags, "two-sided")):
    vb = np.array([C.ARMS[t]["macro_f1"] for t in best_tags])
    vo = np.array([C.ARMS[t]["macro_f1"] for t in other])
    ci = paired_ci(best_tags, other, "macro_f1", alpha=0.05)
    mc = mcnemar_by_seed(best_tags, other, alt)
    rows.append(dict(contrast=name, arm_a=C.BEST_ASC_ARM, arm_b=other[0].rsplit("_seed", 1)[0],
                     mean_a=float(vb.mean()), std_a=float(vb.std(ddof=1)),
                     mean_b=float(vo.mean()), std_b=float(vo.std(ddof=1)),
                     delta_macro_f1=float(vb.mean() - vo.mean()),
                     ci95_lo=ci["lo"], ci95_hi=ci["hi"], ci_point=ci["point"],
                     alternative=alt,
                     b_by_seed=json.dumps([m_.b for m_ in mc]),
                     c_by_seed=json.dumps([m_.c for m_ in mc]),
                     p_by_seed=json.dumps([m_.p_value for m_ in mc]),
                     p_max=float(max(m_.p_value for m_ in mc)),
                     significant_all5_at_005=bool(max(m_.p_value for m_ in mc) < 0.05),
                     exceeds_T1=bool(abs(vb.mean() - vo.mean()) > T1),
                     exceeds_T2=bool(abs(vb.mean() - vo.mean()) > T2)))
C78 = pd.DataFrame(rows)
C78.to_csv(os.path.join(OUT, "09_reference_arms.csv"), index=False)
print("\n=== C7 / C8 ===")
print(C78[["contrast", "mean_a", "mean_b", "delta_macro_f1", "ci95_lo", "ci95_hi",
           "p_max"]].to_string(index=False))

rows = []
svm_mean = float(np.mean([C.ARMS[t]["macro_f1"] for t in svm_tags]))
maj = C.ARMS["majority"]["macro_f1"]
vad = C.ARMS["vader"]["macro_f1"]
for m in C.ENCODERS:
    for l in C.LOSSES:
        v = test_mean(m, l)
        rows.append(dict(arm=m + "_" + l, test_macro_f1_mean=v,
                         beats_svm=bool(v > svm_mean), margin_over_svm=v - svm_mean,
                         beats_majority=bool(v > maj), margin_over_majority=v - maj,
                         beats_vader=bool(v > vad), margin_over_vader=v - vad))
for nm, tg in (("roberta-base_ce_doclevel(aspect-blind)", doc_tags),):
    v = float(np.mean([C.ARMS[t]["macro_f1"] for t in tg]))
    rows.append(dict(arm=nm, test_macro_f1_mean=v, beats_svm=bool(v > svm_mean),
                     margin_over_svm=v - svm_mean, beats_majority=bool(v > maj),
                     margin_over_majority=v - maj, beats_vader=bool(v > vad),
                     margin_over_vader=v - vad))
FL = pd.DataFrame(rows)
FL.to_csv(os.path.join(OUT, "09b_floors.csv"), index=False)
print("\n=== floors ===  svm %.6f  majority %.6f  vader %.6f" % (svm_mean, maj, vad))
print(FL.to_string(index=False))

arms12 = {}
for m in C.ENCODERS:
    for l in C.LOSSES:
        arms12[m + "_" + l] = [C.ARMS[C.arm_tag(m, l, s)]["macro_f1"] for s in C.SEEDS]
fr = MM.friedman_nemenyi(arms12)
mr = fr["mean_ranks"]
rows = [dict(arm=k, mean_rank=v, n_blocks=fr["n_blocks"], k=fr["k"],
             friedman_statistic=fr["statistic"], friedman_p=fr["p_value"],
             nemenyi_q_alpha05=fr["q_alpha05"], nemenyi_critical_difference=fr["critical_difference"],
             rank_gap_to_best=v - min(mr.values()),
             separated_from_best_by_CD=bool((v - min(mr.values())) > fr["critical_difference"]))
        for k, v in sorted(mr.items(), key=lambda kv: kv[1])]
C10 = pd.DataFrame(rows)
C10.to_csv(os.path.join(OUT, "10_omnibus.csv"), index=False)
print("\n=== C10 Friedman/Nemenyi ===")
print("stat %.4f p %.6g CD %.4f" % (fr["statistic"], fr["p_value"], fr["critical_difference"]))
print(C10[["arm", "mean_rank", "rank_gap_to_best", "separated_from_best_by_CD"]].to_string(index=False))

doc2 = ["roberta-base_ce_text_pair_doclevel_overall_seed%d" % s for s in C.SEEDS]
v2 = np.array([C.ARMS[t]["macro_f1"] for t in doc2])
vb = np.array([C.ARMS[t]["macro_f1"] for t in best_tags])

lo2_old = float(np.mean([C.ARMS[t]["bootstrap_macro_f1_review_clustered"]["lo"] for t in doc2]))
hi2_old = float(np.mean([C.ARMS[t]["bootstrap_macro_f1_review_clustered"]["hi"] for t in doc2]))
_d2 = [pd.read_csv(os.path.join(C.EV, "preds", t + ".csv")) for t in doc2]
_ids = _d2[0].instance_id.values
assert all((d.instance_id.values == _ids).all() for d in _d2), "doclevel_overall preds misaligned"
_g2 = _d2[0].gold.map(C.L2I).values
_P2 = [d.pred.map(C.L2I).values for d in _d2]
_f2 = lambda idx: float(np.mean([C.mf1_fast(_g2[idx], p[idx]) for p in _P2]))
ci2 = MM.cluster_bootstrap_statistic(_d2[0].review_id.values, _f2,
                                     n_resamples=NB, alpha=0.05, seed=BS)
lo2, hi2 = ci2["lo"], ci2["hi"]
cib = arm_ci(best_tags, stat="macro_f1")
rows = [dict(arm=C.BEST_ASC_ARM, task="ASC (aspect sentiment classification)",
             unit="quadruplet", n=10537, n_reviews=2460, target="polarity toward one aspect",
             macro_f1_mean=float(vb.mean()), macro_f1_std=float(vb.std(ddof=1)),
             review_clustered_ci95_lo=cib["lo"], review_clustered_ci95_hi=cib["hi"],
             ci_n_resamples=cib["n_resamples"], ci_mean_cluster_size=cib["design_effect"],
             superseded_mean_of_per_seed_ci_lo=np.nan,
             superseded_mean_of_per_seed_ci_hi=np.nan,
             ci_kind="seed-averaged review-clustered percentile bootstrap, 2000 resamples, "
                     "seed 42; mean cluster size = 4.283"),
        dict(arm="roberta-base_ce_text_pair_doclevel_overall",
             task="literal thesis task (review-level overall_sentiment)",
             unit="review", n=2460, n_reviews=2460, target="the review's own overall_sentiment",
             macro_f1_mean=float(v2.mean()), macro_f1_std=float(v2.std(ddof=1)),
             review_clustered_ci95_lo=lo2, review_clustered_ci95_hi=hi2,
             ci_n_resamples=ci2["n_resamples"], ci_mean_cluster_size=ci2["design_effect"],
             superseded_mean_of_per_seed_ci_lo=lo2_old,
             superseded_mean_of_per_seed_ci_hi=hi2_old,
             ci_kind="seed-averaged review-clustered percentile bootstrap, 2000 resamples, "
                     "seed 42; on this arm the review IS the row, so mean cluster size = 1.000. "
                     "SUPERSEDES the mean-of-per-seed-CIs shown in the superseded_* columns "
                     "that quantity is not an interval and was not the estimator used "
                     "for the ASC row of this table.")]
TH = pd.DataFrame(rows)
TH["difference_thesis_minus_asc"] = float(v2.mean() - vb.mean())
TH["registered_threshold"] = 0.05
TH["NOTE"] = ("NO SIGNIFICANCE TEST IS DECLARED AND NONE WAS RUN. Different unit "
              "(2,460 reviews vs 10,537 quadruplets) and different target; the arms are not "
              "paired and the difference is not a paired statistic. Two non-overlapping "
              "independent CIs are NOT a hypothesis test.")
TH["cis_overlap"] = bool(not (TH.review_clustered_ci95_lo.max()
                              > TH.review_clustered_ci95_hi.min()))
TH.to_csv(os.path.join(OUT, "11_thesis_task_reference.csv"), index=False)
print("\n=== document-level comparison ===")
print(TH[["arm", "unit", "macro_f1_mean", "macro_f1_std", "review_clustered_ci95_lo",
          "review_clustered_ci95_hi"]].to_string(index=False))
print("difference:", float(v2.mean() - vb.mean()))

import json as _j
groups = _j.load(open(os.path.join(os.path.dirname(__file__), "arm_groups.json")))
rows = []
for arm, tags in groups.items():
    if C.ARMS[tags[0]].get("data_variant", "asc") != "asc":
        continue
    ci = arm_ci(tags)
    rows.append(dict(arm=arm, n_seeds=len(tags), point=ci["point"], ci95_lo=ci["lo"],
                     ci95_hi=ci["hi"], half_width=(ci["hi"] - ci["lo"]) / 2,
                     mean_cluster_size=ci["design_effect"], effective_n=ci["effective_n"]))
AC = pd.DataFrame(rows).sort_values("point", ascending=False)
AC.to_csv(os.path.join(OUT, "02b_arm_clustered_ci.csv"), index=False)
print("\n=== seed-averaged clustered CIs ===")
print(AC.to_string(index=False))
