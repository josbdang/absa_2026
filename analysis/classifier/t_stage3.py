import json, os, itertools
import numpy as np, pandas as pd
import common as C
from absa_xai import metrics as MM

OUT = C.OUT
T1, T2 = C.T_BIND, C.T_SENS
CE_DEFN = "matched loss: CE vs CE (sensitivity)"
groups = json.load(open(os.path.join(os.path.dirname(__file__), "arm_groups.json")))
runs = C.load_runs()
by_tag = {os.path.basename(r["_file"])[:-5]: r for r in runs}

rows = []
def add(arm, role, status, tags=None, note=""):
    a0 = C.ARMS[tags[0]] if tags else {}
    rows.append(dict(
        arm=arm, role=role, status=status,
        n_seeds=(len(tags) if tags else 0),
        seeds=(json.dumps([int(t.split("seed")[-1].split("_")[0]) for t in tags]) if tags and "seed" in tags[0] else ""),
        is_asc=a0.get("is_asc"), data_variant=a0.get("data_variant", "asc" if tags else ""),
        unit=a0.get("unit", "quadruplet" if tags else ""),
        aspect_input=a0.get("aspect_input", ""),
        trained=a0.get("trained"), explore=a0.get("explore"),
        paired_with_asc_arms=a0.get("paired_with_asc_arms",
                                    True if tags and a0.get("data_variant", "asc") == "asc" else None),
        n=a0.get("n"), n_reviews=a0.get("n_reviews"),
        test_macro_f1_mean=(float(np.mean([C.ARMS[t]["macro_f1"] for t in tags])) if tags else None),
        test_macro_f1_std=(float(np.std([C.ARMS[t]["macro_f1"] for t in tags], ddof=1))
                           if tags and len(tags) > 1 else (0.0 if tags else None)),
        config_hash=C.METRICS["provenance"]["config_hash"] if tags else "",
        code_hash=C.METRICS["provenance"]["code_hash"] if tags else "",
        note=note))

for m in C.ENCODERS:
    for l in C.LOSSES:
        add(m + "_" + l + "_text_pair", "headline encoder x loss (confirmatory)", "RUN",
            groups[m + "_" + l + "_text_pair"])
    add(m + "_ce_text_pair__threshold", "post-hoc decision rule over the CE checkpoint",
        "RUN", groups[m + "_ce_text_pair__threshold"],
        "NOT one method: a per-seed choice between prior_correction and class_offsets; "
        "see 08b_posthoc_rule_per_seed.csv")
add("roberta-base_ce_text_pair_doclevel", "document-level arm 1 - aspect-blind reference",
    "RUN", groups["roberta-base_ce_text_pair_doclevel"],
    "is_asc=false; paired instance-by-instance with the ASC arms; G6 = 0.000 exactly on all 5 seeds")
add("roberta-base_ce_text_pair_doclevel_overall", "document-level arm 2 - the literal thesis task",
    "RUN", groups["roberta-base_ce_text_pair_doclevel_overall"],
    "unit = REVIEW (2,460 rows); never paired with any ASC arm; G6 UNDEFINED (g6_n_pairs = 0)")
add("svm_tfidf", "SVM + TF-IDF over (text, aspect) - floor", "RUN", groups["svm_tfidf"],
    "the 5 'seeds' are 5 IDENTICAL runs: the fitted pipeline is deterministic, so std = 0.000 "
    "by construction and is not evidence of stability")
add("majority", "majority-class floor", "RUN", groups["majority"], "single run; no seed variation exists")
add("vader", "VADER floor", "RUN", groups["vader"],
    "ASPECT-BLIND. A FLOOR, NEVER A FAIR COMPARATOR. Single run.")
add("yangheng/deberta-v3-base-absa-v1.1 (preadapted)", "ABSA-pre-adapted encoder - EXPLORE (the classifier benchmark arm 7)",
    "NOT RUN", None,
    "the phase declares hyperparams_from hp_winners.json, which contains only the "
    "four benchmark encoders, so apply_hyperparams refuses. Any .py fix would move code_hash and "
    "fail classifier_report's one-hash-per-round check, destroying all 86 banked records. Explore-only, "
    "not budget-matched, carries no confirmatory contrast in the classifier benchmark; its declared question is the explanation audit's.")
add("LLM zero-shot / few-shot", "LLM baseline (the classifier benchmark arm 12, prediction P10)", "NOT RUN", None,
    "classifier_benchmark.yaml records llm_baseline.status = NOT_WIRED_YET. The runner exists but was never "
    "wired to write into runs/. P10 is NOT RUN, not refuted and not confirmed.")
INV = pd.DataFrame(rows)
INV.to_csv(os.path.join(OUT, "01_arm_inventory.csv"), index=False)
print("01 arm inventory rows:", len(INV), "| NOT RUN:", int((INV.status == "NOT RUN").sum()))

pairs = list(itertools.combinations(C.ENCODERS, 2))
def paired_ci_mf1(tagsA, tagsB, alpha=0.05, n_resamples=None):
    PA = [C.preds(t) for t in tagsA]; PB = [C.preds(t) for t in tagsB]
    def f(idx):
        g = C.GOLD[idx]
        return (np.mean([C.mf1_fast(g, p[idx]) for p in PA])
                - np.mean([C.mf1_fast(g, p[idx]) for p in PB]))
    return MM.cluster_bootstrap_statistic(C.REVIEW_ID, f, n_resamples=(n_resamples or C.BOOT_N),
                                          alpha=alpha, seed=C.BOOT_SEED)
rows = []
p_c1, p_c2 = {}, {s: {} for s in C.SEEDS}
tmp = {}
for a, b in pairs:
    ta = [C.arm_tag(a, "ce", s) for s in C.SEEDS]
    tb = [C.arm_tag(b, "ce", s) for s in C.SEEDS]
    va = np.array([C.ARMS[t]["macro_f1"] for t in ta])
    vb = np.array([C.ARMS[t]["macro_f1"] for t in tb])
    w = MM.wilcoxon(va, vb, "two-sided")
    ci2000 = paired_ci_mf1(ta, tb, n_resamples=C.BOOT_N)
    ci = paired_ci_mf1(ta, tb, n_resamples=C.BOOT_N_HIGH)
    mc = [MM.mcnemar_exact(C.correct(x), C.correct(y), "two-sided") for x, y in zip(ta, tb)]
    key = a + " vs " + b
    p_c1[key] = w["p_value"]
    for i, s in enumerate(C.SEEDS):
        p_c2[s][key] = mc[i].p_value
    tmp[key] = dict(pair=key, definition=CE_DEFN,
                    arm_a=a + "_ce", arm_b=b + "_ce",
                    mean_a=float(va.mean()), std_a=float(va.std(ddof=1)),
                    mean_b=float(vb.mean()), std_b=float(vb.std(ddof=1)),
                    delta=float(va.mean() - vb.mean()),
                    c1p_point=ci["point"], c1p_ci_lo=ci["lo"], c1p_ci_hi=ci["hi"],
                    c1p_excludes_0=bool(ci["lo"] > 0 or ci["hi"] < 0),
                    c1p_n_resamples=C.BOOT_N_HIGH,
                    c1p_ci_lo_B2000=ci2000["lo"], c1p_ci_hi_B2000=ci2000["hi"],
                    c1p_point_B2000=ci2000["point"],
                    c1p_excludes_0_B2000=bool(ci2000["lo"] > 0 or ci2000["hi"] < 0),
                    c1_wilcoxon_p=w["p_value"], c1_rank_biserial=w["rank_biserial"],
                    c2_b_by_seed=json.dumps([x.b for x in mc]),
                    c2_c_by_seed=json.dumps([x.c for x in mc]),
                    c2_p_by_seed=json.dumps([x.p_value for x in mc]),
                    c2_b_mean=float(np.mean([x.b for x in mc])),
                    c2_c_mean=float(np.mean([x.c for x in mc])))
h1 = MM.holm(p_c1); h2 = {s: MM.holm(p_c2[s]) for s in C.SEEDS}
for k, d in tmp.items():
    d["c1_wilcoxon_p_holm"] = h1[k]
    ph = [h2[s][k] for s in C.SEEDS]
    d["c2_p_holm_by_seed"] = json.dumps(ph)
    d["c2_p_holm_max"] = float(max(ph))
    d["c2_survives_holm_all5"] = bool(max(ph) < 0.05)
    d["tie_at_T_0.010330"] = bool(MM.is_tie(d["delta"], T1, floor=T1))
    d["tie_at_T_0.013889"] = bool(MM.is_tie(d["delta"], T2, floor=T2))
    assert d["c1p_excludes_0"] == d["c1p_excludes_0_B2000"], (
        "C1' excludes-0 decision for %r (definition=%r) MOVED between "
        "B=2,000 (%r) and B=20,000 (%r). deliberate decision, not an analysis one. STOP." %
        (d["pair"], d["definition"], d["c1p_excludes_0_B2000"], d["c1p_excludes_0"]))
    rows.append(d)
CE1 = pd.DataFrame(rows)
prev = pd.read_csv(os.path.join(OUT, "04_encoder_pairs.csv"))
n_stale = int((prev.definition == CE_DEFN).sum())
prev = prev[prev.definition != CE_DEFN]
C1ALL = pd.concat([prev, CE1], ignore_index=True)
assert len(C1ALL) == 18, "04_encoder_pairs.csv: expected 18 rows, got %d" % len(C1ALL)
assert C1ALL.definition.nunique() == 3, "expected 3 arm definitions"
assert not C1ALL.duplicated(subset=["pair", "definition"]).any(), "duplicate (pair, definition)"
assert (C1ALL.groupby("definition").size() == 6).all(), "each definition must carry 6 pairs"
C1ALL.to_csv(os.path.join(OUT, "04_encoder_pairs.csv"), index=False)
print("04: dropped %d stale CE-vs-CE row(s) before appending 6 (idempotent re-run)" % n_stale)
print("\n=== C1/C2 under matched-loss CE vs CE ===")
print(CE1[["pair", "delta", "c1p_ci_lo", "c1p_ci_hi", "c2_b_mean", "c2_c_mean",
           "c2_p_holm_max", "tie_at_T_0.010330", "tie_at_T_0.013889"]].to_string(index=False))

def breakdown(field, fname, drop_arms=("roberta-base_ce_text_pair_doclevel_overall",)):
    rows = []
    for arm, tags in groups.items():
        if arm in drop_arms:
            continue
        keys = list(C.ARMS[tags[0]].get(field, {}).keys())
        for k in keys:
            gs = [C.ARMS[t][field][k] for t in tags]
            mf = [g["macro_f1"] for g in gs]
            ac = [g["accuracy"] for g in gs]
            rows.append(dict(arm=arm, group=k, n_seeds=len(tags),
                             n=gs[0]["n"], n_reviews=gs[0]["n_reviews"],
                             instances_per_review=gs[0]["instances_per_review"],
                             admitted=gs[0]["admitted"],
                             support_pos=gs[0]["class_support"]["Pos"],
                             support_neg=gs[0]["class_support"]["Neg"],
                             support_neu=gs[0]["class_support"]["Neu"],
                             macro_f1_mean=float(np.mean(mf)),
                             macro_f1_std=float(np.std(mf, ddof=1)) if len(mf) > 1 else 0.0,
                             accuracy_mean=float(np.mean(ac)),
                             accuracy_std=float(np.std(ac, ddof=1)) if len(ac) > 1 else 0.0))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, fname), index=False)
    return D

CAT = breakdown("by_category", "13_by_aspect_category.csv")
RT = breakdown("by_review_type", "14_by_review_type.csv")
EX = breakdown("by_aspect_explicitness", "15_by_aspect_explicitness.csv")
print("\n13/14/15 rows:", len(CAT), len(RT), len(EX),
      "| categories:", CAT.group.nunique(), "| not admitted:", int((~CAT.admitted).sum()))

rows = []
for arm, tags in groups.items():
    if arm == "roberta-base_ce_text_pair_doclevel_overall":
        continue
    e = [C.ARMS[t]["by_aspect_explicitness"]["explicit"]["macro_f1"] for t in tags]
    i = [C.ARMS[t]["by_aspect_explicitness"]["implicit"]["macro_f1"] for t in tags]
    rows.append(dict(arm=arm, n_seeds=len(tags),
                     n_explicit=C.ARMS[tags[0]]["by_aspect_explicitness"]["explicit"]["n"],
                     n_reviews_explicit=C.ARMS[tags[0]]["by_aspect_explicitness"]["explicit"]["n_reviews"],
                     n_implicit=C.ARMS[tags[0]]["by_aspect_explicitness"]["implicit"]["n"],
                     n_reviews_implicit=C.ARMS[tags[0]]["by_aspect_explicitness"]["implicit"]["n_reviews"],
                     macro_f1_explicit=float(np.mean(e)), macro_f1_explicit_std=float(np.std(e, ddof=1)) if len(e) > 1 else 0.0,
                     macro_f1_implicit=float(np.mean(i)), macro_f1_implicit_std=float(np.std(i, ddof=1)) if len(i) > 1 else 0.0,
                     gap_explicit_minus_implicit=float(np.mean(e) - np.mean(i)),
                     gap_exceeds_T1=bool(abs(np.mean(e) - np.mean(i)) > T1),
                     gap_exceeds_T2=bool(abs(np.mean(e) - np.mean(i)) > T2)))
EXG = pd.DataFrame(rows).sort_values("gap_explicit_minus_implicit", ascending=False)
EXG.to_csv(os.path.join(OUT, "15b_implicit_vs_explicit_gap.csv"), index=False)
print("\n=== implicit vs explicit (descriptive) ===")
print(EXG[["arm", "macro_f1_explicit", "macro_f1_implicit", "gap_explicit_minus_implicit",
           "gap_exceeds_T1"]].to_string(index=False))
print("\nworst / best categories, best ASC arm:")
sub = CAT[CAT.arm == C.BEST_ASC_ARM].sort_values("macro_f1_mean")
print(sub[["group", "n", "n_reviews", "admitted", "macro_f1_mean", "macro_f1_std"]].to_string(index=False))
