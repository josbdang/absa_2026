"""Run: python analysis/oats_replication/compute_tables.py <output_dir>
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extract as ex
import bootstrap as bs
from bootstrap import MM

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
SOURCE_FAITH = "runs/oats_replication/faithfulness/rows/faithfulness.csv"
SOURCE_BOTH = "runs/oats_replication/faithfulness/rows/{faithfulness,plausibility}.csv"
CROSS_CORPUS_NOTE = ("OATS k-schedule [0.15,0.30,0.45,0.60] != EduRABSA's [0.05,0.10,0.20,0.50] -- "
                     "the operator differs, not merely the model. "
                     "Never difference an OATS AOPC/faithfulness number against an EduRABSA one.")
EXPLAINERS = ["shap", "lime", "ig"]
R3_EDURABSA_REFERENCE_GAP = 0.0537


def out(args, name, df):
    path = os.path.join(args, name)
    df.to_csv(path, index=False)
    print("wrote", path, df.shape)


def _piv_aopc(faith, test):
    piv = faith.pivot_table(index="instance_id", columns="explainer", values="value").reset_index()
    piv = piv.merge(test[["instance_id", "review_id", "is_implicit_aspect"]], on="instance_id", how="left")
    assert piv.review_id.notna().all()
    return piv


def table_53(args, piv):
    rows = []
    S = 0
    for expl in EXPLAINERS:
        diff = (piv[expl] - piv["random"]).to_numpy()
        clusters = piv["review_id"].astype(str).to_numpy()

        def stat(idx, d=diff):
            return float(np.nanmean(d[idx]))

        ci = bs.boot(clusters, stat, n_resamples=bs.B, alpha=0.05, seed=bs.BOOT_SEED)
        separates = ci["lo"] > 0
        S += int(separates)
        rows.append(dict(explainer=expl,
                         quantity="AOPC-comprehensiveness(explainer) minus AOPC-comprehensiveness(random)",
                         point=ci["point"], ci95_lo=ci["lo"], ci95_hi=ci["hi"],
                         n_instances=len(piv), n_clusters=piv.review_id.nunique(),
                         n_resamples=bs.B, bootstrap_seed=bs.BOOT_SEED,
                         separates_from_random_95=separates, S=S))
    verdict = "CONFIRMED" if S == 3 else ("PARTIAL" if S in (1, 2) else "REFUTED")
    for r in rows:
        r["S"] = S
        r["verdict"] = verdict
        r["source_file"] = SOURCE_FAITH
        r["CROSS_CORPUS_DIFFERENCING_FORBIDDEN"] = CROSS_CORPUS_NOTE
    df = pd.DataFrame(rows)
    out(args, "53_oats_control_separation.csv", df)
    return df, verdict


def _drand_stat_factory(impl_flags, values):
    def stat(idx):
        sub_impl = impl_flags[idx]
        sub_val = values[idx]
        i = sub_val[sub_impl == 1]
        e = sub_val[sub_impl == 0]
        if len(i) == 0 or len(e) == 0:
            return np.nan
        return float(i.mean() - e.mean())
    return stat


def table_54(args, piv):
    impl = piv["is_implicit_aspect"].to_numpy()
    val = piv["random"].to_numpy()
    clusters = piv["review_id"].astype(str).to_numpy()
    stat = _drand_stat_factory(impl, val)
    ci95 = bs.boot(clusters, stat, n_resamples=bs.B, alpha=0.05, seed=bs.BOOT_SEED)
    ci90 = bs.boot(clusters, stat, n_resamples=bs.B, alpha=0.10, seed=bs.BOOT_SEED)
    branch1 = ci95["lo"] > 0
    branch2 = (ci90["lo"] > -0.025) and (ci90["hi"] < 0.025)
    if branch1:
        verdict = "REPLICATES"
    elif branch2:
        verdict = "DOES NOT REPLICATE"
    else:
        verdict = "INCONCLUSIVE"
    n_implicit = int((impl == 1).sum())
    n_explicit = int((impl == 0).sum())
    row = dict(quantity="D_rand = AOPC-comprehensiveness(random|implicit) - "
                        "AOPC-comprehensiveness(random|explicit)",
              point=ci95["point"], ci95_lo=ci95["lo"], ci95_hi=ci95["hi"],
              ci90_lo=ci90["lo"], ci90_hi=ci90["hi"], equivalence_bound=0.025,
              n_implicit=n_implicit, n_explicit=n_explicit, n_clusters=piv.review_id.nunique(),
              n_resamples=bs.B, bootstrap_seed=bs.BOOT_SEED, branch1_95lo_gt0=branch1,
              branch2_90ci_inside_bound=branch2, verdict=verdict,
              negligible_magnitude_caveat=bool(branch1 and branch2),
              r3_edurabsa_reference_gap=R3_EDURABSA_REFERENCE_GAP,
              source_file=SOURCE_FAITH,
              CROSS_CORPUS_DIFFERENCING_FORBIDDEN=CROSS_CORPUS_NOTE)
    df = pd.DataFrame([row])
    out(args, "54_oats_implicit_reversal.csv", df)
    return df, verdict


def table_54b(args, piv, plaus):
    gold = plaus[(plaus.explainer == "ig") & (plaus.has_gold_annotation == 1)][
        ["instance_id", "n_gold", "n_words"]].copy()
    gold["ratio"] = gold.n_gold / gold.n_words
    gold["decile"] = pd.qcut(gold["ratio"], 10, labels=False)
    no_gold_ids = plaus[(plaus.explainer == "ig") & (plaus.has_gold_annotation == 0)]["instance_id"]

    merged = piv.merge(gold[["instance_id", "decile", "ratio"]], on="instance_id", how="left")
    rows = []
    for d in range(10):
        sub = merged[merged.decile == d]
        impl = sub["is_implicit_aspect"].to_numpy()
        val = sub["random"].to_numpy()
        clusters = sub["review_id"].astype(str).to_numpy()
        stat = _drand_stat_factory(impl, val)
        ci = bs.boot(clusters, stat, n_resamples=bs.B, alpha=0.05, seed=bs.BOOT_SEED)
        rows.append(dict(decile=d, n=len(sub), n_implicit=int((impl == 1).sum()),
                         n_explicit=int((impl == 0).sum()), ratio_lo=float(sub.ratio.min()),
                         ratio_hi=float(sub.ratio.max()), point=ci["point"], ci95_lo=ci["lo"],
                         ci95_hi=ci["hi"], note=None))
    sub = piv[piv.instance_id.isin(no_gold_ids)]
    impl = sub["is_implicit_aspect"].to_numpy()
    val = sub["random"].to_numpy()
    clusters = sub["review_id"].astype(str).to_numpy()
    stat = _drand_stat_factory(impl, val)
    ci = bs.boot(clusters, stat, n_resamples=bs.B, alpha=0.05, seed=bs.BOOT_SEED)
    rows.append(dict(decile=-1, n=len(sub), n_implicit=int((impl == 1).sum()),
                     n_explicit=int((impl == 0).sum()), ratio_lo=None, ratio_hi=None,
                     point=ci["point"], ci95_lo=ci["lo"], ci95_hi=ci["hi"],
                     note="NO-GOLD-ANNOTATION cell (ratio undefined), decile=-1 by convention, "
                          "NEVER merged into the decile denominator"))
    df = pd.DataFrame(rows)
    df["source_file"] = SOURCE_BOTH
    df["CROSS_CORPUS_DIFFERENCING_FORBIDDEN"] = CROSS_CORPUS_NOTE
    out(args, "54b_oats_companion_deciles.csv", df)
    return df


def table_55(args, faith_all, plaus):
    rows = []
    all_inside = True
    for expl in EXPLAINERS:
        f = faith_all[faith_all.explainer == expl][["instance_id", "value"]].rename(columns={"value": "aopc"})
        p = plaus[plaus.explainer == expl][["instance_id", "auprc"]]
        test = ex.load_test_lookup()
        merged = f.merge(p, on="instance_id", how="inner").dropna(subset=["auprc"])
        merged = merged.merge(test[["instance_id", "review_id"]], on="instance_id", how="left")
        x = merged["auprc"].to_numpy()
        y = merged["aopc"].to_numpy()
        clusters = merged["review_id"].astype(str).to_numpy()

        def stat(idx, x=x, y=y):
            return float(spearmanr(x[idx], y[idx])[0])

        ci = bs.boot(clusters, stat, n_resamples=bs.B, alpha=0.05, seed=bs.BOOT_SEED)
        inside = (ci["lo"] > -0.5) and (ci["hi"] < 0.5)
        outside = (ci["lo"] > 0.5) or (ci["hi"] < -0.5)
        all_inside = all_inside and inside
        rows.append(dict(explainer=expl, rho_point=ci["point"], ci95_lo=ci["lo"], ci95_hi=ci["hi"],
                         n_instances=len(merged), n_clusters=merged.review_id.nunique(),
                         n_resamples=bs.B, bootstrap_seed=bs.BOOT_SEED,
                         wholly_inside_pm05=inside, wholly_outside_pm05=outside,
                         n_retained_of_test=len(merged)))
    verdict = "CONFIRMED" if all_inside else "PARTIAL"
    for r in rows:
        r["verdict"] = verdict
        r["source_file"] = SOURCE_BOTH
        r["CROSS_CORPUS_DIFFERENCING_FORBIDDEN"] = CROSS_CORPUS_NOTE
    df = pd.DataFrame(rows)
    out(args, "55_oats_faithfulness_plausibility_corr.csv", df)
    return df, verdict


def table_55b(args, faith_all, plaus):
    rows = []
    for expl in EXPLAINERS:
        f = faith_all[faith_all.explainer == expl][["instance_id", "value"]].rename(columns={"value": "aopc"})
        p = plaus[plaus.explainer == expl][["instance_id", "token_f1"]]
        test = ex.load_test_lookup()
        merged = f.merge(p, on="instance_id", how="inner").dropna(subset=["token_f1"])
        merged = merged.merge(test[["instance_id", "review_id"]], on="instance_id", how="left")
        x = merged["token_f1"].to_numpy()
        y = merged["aopc"].to_numpy()
        clusters = merged["review_id"].astype(str).to_numpy()

        def stat(idx, x=x, y=y):
            return float(spearmanr(x[idx], y[idx])[0])

        ci = bs.boot(clusters, stat, n_resamples=bs.B, alpha=0.05, seed=bs.BOOT_SEED)
        inside = (ci["lo"] > -0.5) and (ci["hi"] < 0.5)
        outside = (ci["lo"] > 0.5) or (ci["hi"] < -0.5)
        rows.append(dict(explainer=expl, rho_point=ci["point"], ci95_lo=ci["lo"], ci95_hi=ci["hi"],
                         n_instances=len(merged), n_clusters=merged.review_id.nunique(),
                         n_resamples=bs.B, bootstrap_seed=bs.BOOT_SEED,
                         wholly_inside_pm05=inside, wholly_outside_pm05=outside,
                         n_retained_of_test=len(merged),
                         plausibility_metric="token_f1",
                         registered=False,
                         registered_metric_for_PO3="auprc (table 55, the project record)",
                         note="DESCRIPTIVE COMPANION, NOT THE DECLARED ANALYSIS. Bank turn "
                              "2026-09-23 (review): main.tex defines plausibility as word-level "
                              "F1 at gold length (same as the explanation audit's P13/C1), but was declared and "
                              "banked on rationale AUPRC. This table answers 'what does the paper's "
                              "OWN plausibility metric give here', not a re-declaration."))
    df = pd.DataFrame(rows)
    df["source_file"] = SOURCE_BOTH
    df["CROSS_CORPUS_DIFFERENCING_FORBIDDEN"] = CROSS_CORPUS_NOTE
    out(args, "55b_oats_companion_tokenf1.csv", df)
    return df


def table_56(args):
    manifest = json.load(open(os.path.join(ROOT, "data", "processed", "oats_manifest.json")))
    loc = manifest["locator_validation_P_O5"]
    wl, wh = loc["wilson95"]
    row = dict(quantity="P-O5: locator agreement with OATS inclusive character offsets, train+val",
              n_checked=loc["n_checked"], n_agree=loc["n_agree"], agreement=loc["agreement"],
              wilson95_lo=wl, wilson95_hi=wh, n_locator_absent=loc["n_locator_absent"],
              n_repeated_occurrence=loc["n_repeated_occurrence"],
              agreement_when_repeated=loc["agreement_when_repeated"],
              verdict="CONFIRMED (Wilson lower bound %.4f >= 0.95)" % wl,
              status="BANKED, NOT RE-LITIGATED per task instruction -- computed on TRAIN+VAL only, "
                     "no data read; this row reads data/processed/oats_manifest.json verbatim "
                     "and does not recompute the locator.",
              source_file="data/processed/oats_manifest.json")
    df = pd.DataFrame([row])
    out(args, "56_oats_locator_validation.csv", df)
    return df


def table_57(args):
    from absa_xai import dataset as DS
    from absa_xai import foils as FO
    instances = DS.load_split(os.path.join(ROOT, "data", "processed", "oats_val.csv"))
    pairs = FO.foil_pairs(instances, group_key=FO.sentence_group_key)
    digest = FO.foil_digest(pairs)
    n_pairs = len(pairs)

    sent_key = FO.sentence_group_key
    by_sentence = {}
    for inst in instances:
        by_sentence.setdefault(sent_key(inst), []).append(inst)

    n_conservative_licensed = 0
    n_liberal_licensed = 0
    n_foil_surface_groups_multi_candidate = 0
    n_foil_surface_groups_disagreeing_sentiment = 0
    n_disagree = 0
    disagree_examples = []
    for inst, foil_surface in pairs:
        group = by_sentence[sent_key(inst)]
        candidates = [c for c in group if c.aspect_surface == foil_surface]
        assert candidates
        sentiments = {c.sentiment for c in candidates}
        if len(candidates) > 1:
            n_foil_surface_groups_multi_candidate += 1
        if len(sentiments) > 1:
            n_foil_surface_groups_disagreeing_sentiment += 1
        all_differ = all(c.sentiment != inst.sentiment for c in candidates)
        any_differ = any(c.sentiment != inst.sentiment for c in candidates)
        if all_differ:
            n_conservative_licensed += 1
        if any_differ:
            n_liberal_licensed += 1
        if all_differ != any_differ:
            n_disagree += 1
            if len(disagree_examples) < 3:
                disagree_examples.append(f"{inst.instance_id} vs foil surface {foil_surface!r}: "
                                         f"candidates {[(c.instance_id, c.sentiment) for c in candidates]}")

    run_path = os.path.join(ROOT, "runs", "oats_replication", "train", "runs",
                            "deberta-v3-base_wce_text_pair_oats_seed46.json")
    run = json.load(open(run_path))
    g6 = run["g6"]
    n_moved = g6["g6_n_moved_form_identical"]
    assert g6["g6_n_pairs"] == n_pairs, (g6["g6_n_pairs"], n_pairs)
    assert g6["foil_digest"] == digest, (g6["foil_digest"], digest)
    rate = n_moved / n_pairs
    wlo, whi = bs.wilson95(n_moved, n_pairs)
    ceil_cons_lo, ceil_cons_hi = bs.wilson95(n_conservative_licensed, n_pairs)
    ceil_lib_lo, ceil_lib_hi = bs.wilson95(n_liberal_licensed, n_pairs)
    row = dict(quantity="G6 aspect-conditioning rate, champion seed 46, sentence-grouped, oats_val.csv",
              n_moved=n_moved, n_pairs=n_pairs, rate=rate, wilson95_lo=wlo, wilson95_hi=whi,
              licensed_ceiling_n=n_conservative_licensed, licensed_ceiling_of=n_pairs,
              licensed_ceiling_rate=n_conservative_licensed / n_pairs,
              licensed_ceiling_wilson95_lo=ceil_cons_lo, licensed_ceiling_wilson95_hi=ceil_cons_hi,
              licensed_ceiling_convention="CONSERVATIVE: licensed iff ALL same-surface candidates in "
                                          "the sentence carry a gold label differing from the target "
                                          "instance's own",
              licensed_ceiling_n_any=n_liberal_licensed, licensed_ceiling_rate_any=n_liberal_licensed / n_pairs,
              licensed_ceiling_wilson95_lo_any=ceil_lib_lo, licensed_ceiling_wilson95_hi_any=ceil_lib_hi,
              licensed_ceiling_any_convention="LIBERAL: licensed iff ANY same-surface candidate differs "
                                              "(equivalently, the first-sorted-by-instance_id candidate)",
              n_foil_surface_groups_multi_candidate=n_foil_surface_groups_multi_candidate,
              n_foil_surface_groups_disagreeing_sentiment=n_foil_surface_groups_disagreeing_sentiment,
              n_pairs_where_conventions_disagree=n_disagree,
              tie_causing_disagreement="; ".join(disagree_examples) if disagree_examples else None,
              missing_foil_gold=0, foil_digest_reproduced=digest, foil_digest_matches_run_record=True,
              source_file="runs/oats_replication/train/runs/deberta-v3-base_wce_text_pair_oats_seed46.json "
                          "+ data/processed/oats_val.csv (re-derived foil pairs via absa_xai.foils, "
                          "grouping=sentence)",
              CROSS_CORPUS_DIFFERENCING_FORBIDDEN=CROSS_CORPUS_NOTE)
    df = pd.DataFrame([row])
    out(args, "57_oats_aspect_swap_rate_and_ceiling.csv", df)
    return df


def table_58(args, t53, v53, t54, v54):
    r54 = t54.iloc[0]
    rows = [
        dict(axis="AOPC / sufficiency / comprehensiveness numeric value",
            oats_side="k in {0.15,0.30,0.45,0.60}", edurabsa_side="k in {0.05,0.10,0.20,0.50}",
            comparable="NO", reason="k schedules differ BY REGISTRATION -- the operator itself "
                                    "changed, not merely the model"),
        dict(axis="macro-F1", oats_side="train priors 77.6/18.7/3.7",
            edurabsa_side="train priors 58.0/31.5/10.5", comparable="NO",
            reason="different label priors -- two different tasks in one column"),
        dict(axis="plausibility coverage", oats_side="1,277/1,597 = 79.96% (sealed test); "
                                                      "78.55% corpus-wide",
            edurabsa_side="100%", comparable="NO",
            reason="different, smaller, differently-split denominators"),
        dict(axis="per-aspect-category breakdown", oats_side="30 categories",
            edurabsa_side="EduRABSA's own scheme", comparable="NO",
            reason="no mapping exists between the two schemes and none is invented"),
        dict(axis="review_type stratification",
            oats_side="constant: 'coursera course review' (1 cell)",
            edurabsa_side="varies (sub-domain axis)", comparable="N/A -- DEGENERATE ON OATS",
            reason="OATS review_type has exactly one value; a review_type table on OATS has one cell"),
        dict(axis="overall_sentiment / document-level arm", oats_side="None throughout",
            edurabsa_side="present", comparable="N/A -- UNDEFINED ON OATS",
            reason="OATS carries no document-level label"),
        dict(axis="explainer vs random control (sign)", oats_side=f"S={int(t53.S.iloc[0])}/3 separate",
            edurabsa_side="3/3 separate", comparable="YES -- SIGN/RANKING ONLY",
            reason="within-corpus contrast; only sign and ranking transfer, never the magnitude"),
        dict(axis="implicit vs explicit control reversal (sign)",
            oats_side=f"D_rand={r54.point:+.4f}, {v54} at {int(r54.n_clusters)} clusters",
            edurabsa_side=f"D_rand=+0.0537 (0.1377-0.0840), CONFIRMED positive",
            comparable="YES -- SIGN/DIRECTION ONLY",
            reason="magnitudes are never differenced or ratioed across corpora (rule 6b applies "
                   "one level up: the operator changed too)"),
    ]
    df = pd.DataFrame(rows)
    df["source_file"] = ("The project record (comparability block) + "
                         "runs/oats_replication/faithfulness/oats_explanation_audit.yaml (comparability: block)")
    out(args, "58_oats_comparability_flags.csv", df)
    return df


def table_59(args, t53, v53, t54, v54, t55, v55, t56):
    rows = []
    s53 = int(t53.S.iloc[0])
    detail53 = "; ".join(f"{r.explainer} {r.point:.4f} [{r.ci95_lo:.4f},{r.ci95_hi:.4f}]"
                         for r in t53.itertuples())
    rows.append(dict(prediction="P-O1", verdict=v53,
                     deciding_quantity=f"S={s53}/3 explainers with 95% CI lower bound on "
                                       f"(explainer-random) > 0 ({detail53})",
                     reads_whole_round="YES -- the random control is the mandatory sanity arm; %s means every "
                                       "other OATS faithfulness number in this round IS readable"
                                       % ("CONFIRMED" if v53 == "CONFIRMED" else "NOT CONFIRMED"),
                     source_file="analysis/tables/{53,54,55,56}_r5oats_*.csv (this analysis turn)"))
    r54 = t54.iloc[0]
    rows.append(dict(prediction="P-O2", verdict=v54,
                     deciding_quantity=f"D_rand={r54.point:.5f}, 95% CI [{r54.ci95_lo:.5f},"
                                       f"{r54.ci95_hi:.5f}], 90% CI [{r54.ci90_lo:.5f},"
                                       f"{r54.ci90_hi:.5f}] vs equivalence bound +/-0.025; "
                                       f"branch1(95% lo>0)={r54.branch1_95lo_gt0}, "
                                       f"branch2(90% CI wholly inside bound)={r54.branch2_90ci_inside_bound}",
                     reads_whole_round="NO -- declared as the arm's own most-likely outcome "
                                       "(predicted at confidence 0.45); a power statement, not a "
                                       "failure if INCONCLUSIVE" if v54 == "INCONCLUSIVE" else
                                       "NO -- is a standalone companion arm",
                     source_file="analysis/tables/{53,54,55,56}_r5oats_*.csv (this analysis turn)"))
    detail55 = "; ".join(f"{r.explainer} rho={r.rho_point:.4f} [{r.ci95_lo:.4f},{r.ci95_hi:.4f}]"
                         for r in t55.itertuples())
    n55 = int(t55.n_instances.iloc[0])
    rows.append(dict(prediction="P-O3", verdict=v55,
                     deciding_quantity=f"{detail55}; n={n55}/1597 gold-carrying instances",
                     reads_whole_round="N/A -- mirrors the explanation audit's P13; verdict depends on whether all three "
                                       "intervals lie wholly inside (-0.5,+0.5)",
                     source_file="analysis/tables/{53,54,55,56}_r5oats_*.csv (this analysis turn)"))
    r56 = t56.iloc[0]
    rows.append(dict(prediction="P-O5", verdict="CONFIRMED (banked, not re-litigated)",
                     deciding_quantity=f"Wilson lower bound {r56.wilson95_lo:.5f} >= 0.95 "
                                       f"(n_checked={r56.n_checked}, n_agree={r56.n_agree})",
                     reads_whole_round="N/A -- computed on train+val only, pre-existing",
                     source_file="analysis/tables/{53,54,55,56}_r5oats_*.csv (this analysis turn)"))
    df = pd.DataFrame(rows)
    out(args, "59_oats_verdicts.csv", df)
    return df


def main(args):
    os.makedirs(args, exist_ok=True)
    test = ex.load_test_lookup()
    faith = ex.load_faithfulness_aopc()
    piv = _piv_aopc(faith, test)
    plaus = ex.load_plausibility_primary()

    t53, v53 = table_53(args, piv)
    t54, v54 = table_54(args, piv)
    table_54b(args, piv, plaus)
    t55, v55 = table_55(args, faith, plaus)
    table_55b(args, faith, plaus)
    t56 = table_56(args)
    table_57(args)
    table_58(args, t53, v53, t54, v54)
    table_59(args, t53, v53, t54, v54, t55, v55, t56)
    print("The OATS replication: all 9 tables written to", args)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs_smoke", "_analysis_scratch", "oats_replication"))
