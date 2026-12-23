"""PART A. The count and share of EduRABSA test instances whose gold opinion
string occurs more than once in the review text (case-insensitive, overlapping
occurrences counted -- absa_xai.encoding.span_occurrences's definition), by
stratum. `locate_span` marks only the FIRST such occurrence (encoding.py's own
documented limitation), so an explainer that points at a later, equally
genuine occurrence is scored as wrong.

READ-ONLY over runs/explanation_audit/{rows/plausibility.csv,
attributions/attributions.jsonl} and data/processed/test.csv. Writes
61_repeated_gold_string_by_stratum.csv and
61b_repeated_gold_string_rescoring_bound.csv.

Run: python analysis/explanation_audit/repeated_string_bound.py [out_dir]   (defaults to
analysis/tables/, matching this package's other standalone scripts, e.g.
absolute_levels.py; NOT wired into run_all.py's STEPS -- this is an
occasional bound, not part of the routine 5-step reproduction, and
table_index.py picks it up on its next run regardless, by directory glob.)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import manifest

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from absa_xai.encoding import (span_occurrences, is_word_boundary_match,
                              _char_to_word, whitespace_words, gold_word_mask_detail)
from absa_xai.explain import top_k
from absa_xai.faithfulness import token_f1

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "analysis", "tables")
os.makedirs(OUT, exist_ok=True)

ROWS = os.path.join(ROOT, "runs", "explanation_audit", "rows")
PLAUS = os.path.join(ROWS, "plausibility.csv")
ATTR = os.path.join(ROOT, "runs", "explanation_audit", "attributions", "attributions.jsonl")
TEST = os.path.join(ROOT, "data", "processed", "test.csv")
EXPLAINERS = ["shap", "lime", "ig"]


def _load_plaus_primary(usecols, explainer_filter=None):
    usecols = list(dict.fromkeys(list(usecols) + ["evaluated_set", "k_rule"]))
    chunks = []
    for chunk in pd.read_csv(PLAUS, usecols=usecols, chunksize=300000):
        sub = chunk[(chunk.evaluated_set == "all_words") & (chunk.k_rule == "gold_length")]
        if explainer_filter is not None:
            sub = sub[sub.explainer.isin(explainer_filter)]
        chunks.append(sub)
    return pd.concat(chunks, ignore_index=True)


def main():
    usecols_a = ["instance_id", "explainer", "opinion_occurrences", "stratum",
                "has_gold_annotation"]
    plaus_ig = _load_plaus_primary(usecols_a, explainer_filter=["ig"])
    assert len(plaus_ig) == 10537, ("Part A: expected 10,537 EduRABSA test instances, got %d -- "
                                    "stop before banking a count against the wrong population"
                                    % len(plaus_ig))
    assert (plaus_ig.has_gold_annotation == 1).all(), (
        "Part A: EduRABSA is declared as 100%% gold-annotated on the explicit+implicit test "
        "set; an unannotated row here means the population assumption is wrong")

    plaus_ig = plaus_ig.copy()
    plaus_ig["repeated"] = plaus_ig.opinion_occurrences > 1
    part_a = (plaus_ig.groupby("stratum")
              .agg(n_instances=("instance_id", "count"), n_repeated=("repeated", "sum"))
              .reset_index())
    part_a["share_repeated"] = part_a.n_repeated / part_a.n_instances
    total_row = pd.DataFrame([dict(
        stratum="ALL", n_instances=len(plaus_ig), n_repeated=int(plaus_ig.repeated.sum()),
        share_repeated=float(plaus_ig.repeated.mean()))])
    part_a = pd.concat([part_a, total_row], ignore_index=True)
    part_a["source_column"] = "opinion_occurrences (runs/explanation_audit/rows/plausibility.csv)"
    part_a["definition"] = ("repeated iff opinion_occurrences > 1 (case-insensitive, overlapping "
                            "occurrences counted, absa_xai.encoding.span_occurrences); "
                            "locate_span marks only the FIRST such occurrence")
    part_a.to_csv(os.path.join(OUT, "61_repeated_gold_string_by_stratum.csv"), index=False)
    manifest.record("61_repeated_gold_string_by_stratum.csv")
    print("=== Part A ===")
    print(part_a.to_string(index=False))

    repeated_ids = set(plaus_ig.loc[plaus_ig.repeated, "instance_id"])

    test_df = pd.read_csv(TEST, usecols=["instance_id", "text", "opinion", "is_implicit_aspect"])
    test_df = test_df[test_df.instance_id.isin(repeated_ids)].set_index("instance_id")
    assert len(test_df) == len(repeated_ids)

    attr_by_instance = {e: {} for e in EXPLAINERS}
    attr_random_draws = {}
    with open(ATTR, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["model_tag"] != "champion":
                continue
            if d["instance_id"] not in repeated_ids:
                continue
            if d["explainer"] in EXPLAINERS:
                attr_by_instance[d["explainer"]][d["instance_id"]] = np.asarray(d["scores"], dtype=np.float64)
            elif d["explainer"] == "random":
                attr_random_draws.setdefault(d["instance_id"], []).append(
                    np.asarray(d["scores"], dtype=np.float64))
    for e in EXPLAINERS:
        missing = repeated_ids - set(attr_by_instance[e].keys())
        assert not missing, f"{e}: missing champion attribution rows for {len(missing)} repeated instances"
    missing_random = repeated_ids - set(attr_random_draws.keys())
    assert not missing_random, (
        f"random: missing champion attribution draws for {len(missing_random)} repeated instances")

    orig = _load_plaus_primary(
        ["instance_id", "explainer", "token_f1", "n_gold"], explainer_filter=EXPLAINERS)
    orig = orig[orig.instance_id.isin(repeated_ids)].set_index(["instance_id", "explainer"])
    orig_random = _load_plaus_primary(
        ["instance_id", "explainer", "token_f1", "n_gold", "n_draws"], explainer_filter=["random"])
    orig_random = orig_random[orig_random.instance_id.isin(repeated_ids)].set_index("instance_id")

    per_row = []
    n_boundary_ge2 = 0
    mismatches = []
    for iid, r in test_df.iterrows():
        text, opinion = r.text, r.opinion
        occ_all = span_occurrences(text, opinion)
        occ = [(a, b) for a, b in occ_all if is_word_boundary_match(text, a, b)]
        if len(occ) >= 2:
            n_boundary_ge2 += 1
        words = whitespace_words(text)
        word_sets = [_char_to_word(words, a, b) for a, b in occ] if occ else []

        orig_gold, match = gold_word_mask_detail(text, opinion)
        if occ and match.mode == "word_boundary":
            assert word_sets[0] == orig_gold, (iid, word_sets[0], orig_gold)

        if not word_sets:
            continue
        for e in EXPLAINERS:
            A = attr_by_instance[e][iid]
            orig_f1 = orig.loc[(iid, e), "token_f1"]
            f1_by_occurrence = []
            for gold_ids in word_sets:
                k = len(gold_ids)
                pred_ids = top_k(A, k, list(range(len(words)))) if k else []
                f1_by_occurrence.append(token_f1(pred_ids, gold_ids))
            f1_first = f1_by_occurrence[0]
            f1_best = max(f1_by_occurrence)
            f1_first_cmp = f1_first if f1_first is not None else -1.0
            orig_f1_cmp = orig_f1 if (orig_f1 is not None and not pd.isna(orig_f1)) else -1.0
            if match.mode == "word_boundary" and abs(f1_first_cmp - orig_f1_cmp) > 1e-9:
                mismatches.append((iid, e, f1_first, orig_f1))
            per_row.append(dict(instance_id=iid, explainer=e, is_implicit=int(r.is_implicit_aspect),
                                n_boundary_occurrences=len(occ),
                                token_f1_original_banked=orig_f1, token_f1_recomputed_first=f1_first,
                                token_f1_best_of_all_occurrences=f1_best))

        draws = attr_random_draws.get(iid, [])
        if draws:
            f1_first_draws, f1_best_draws = [], []
            for A in draws:
                f1_by_occurrence = []
                for gold_ids in word_sets:
                    k = len(gold_ids)
                    pred_ids = top_k(A, k, list(range(len(words)))) if k else []
                    f1_by_occurrence.append(token_f1(pred_ids, gold_ids))
                f1_first_draws.append(f1_by_occurrence[0])
                f1_best_draws.append(max(f1_by_occurrence))
            f1_first_mean = float(np.mean(f1_first_draws))
            f1_best_mean = float(np.mean(f1_best_draws))
            orig_f1_r = orig_random.loc[iid, "token_f1"] if iid in orig_random.index else None
            f1_first_r_cmp = f1_first_mean if f1_first_mean is not None else -1.0
            orig_f1_r_cmp = orig_f1_r if (orig_f1_r is not None and not pd.isna(orig_f1_r)) else -1.0
            if match.mode == "word_boundary" and abs(f1_first_r_cmp - orig_f1_r_cmp) > 1e-9:
                mismatches.append((iid, "random", f1_first_mean, orig_f1_r))
            per_row.append(dict(instance_id=iid, explainer="random",
                                is_implicit=int(r.is_implicit_aspect),
                                n_boundary_occurrences=len(occ),
                                token_f1_original_banked=orig_f1_r,
                                token_f1_recomputed_first=f1_first_mean,
                                token_f1_best_of_all_occurrences=f1_best_mean,
                                n_random_draws=len(draws)))

    assert not mismatches, (
        "Part B SELF-CHECK FAILED: %d (instance, explainer) re-derivations of the FIRST "
        "occurrence's token-F1 disagree with the banked plausibility.csv value -- the "
        "re-derivation does not reproduce the declared instrument and Part B must not be "
        "banked until this is fixed. Sample: %r" % (len(mismatches), mismatches[:5]))
    print("\nPart B self-check: %d/%d (instance,explainer) first-occurrence re-derivations match "
          "the banked token_f1 bit-exactly (0 mismatches required to proceed)"
          % (len(per_row), len(per_row)))
    print("n repeated instances with >=2 word-boundary occurrences (re-scorable): %d of %d"
          % (n_boundary_ge2, len(repeated_ids)))

    per_row_df = pd.DataFrame(per_row)

    full = _load_plaus_primary(["instance_id", "explainer", "token_f1", "is_implicit"],
                               explainer_filter=EXPLAINERS + ["random"])

    random_full = full[full.explainer == "random"].set_index("instance_id")
    random_sub_b = per_row_df[per_row_df.explainer == "random"].set_index("instance_id")
    rand_orig_by_stratum, rand_bound_by_stratum = {}, {}
    rand_n_defined_orig_by_stratum, rand_n_defined_bound_by_stratum = {}, {}
    for stratum_name, impl_flag in [("explicit", 0), ("implicit", 1)]:
        pop_r = random_full[random_full.is_implicit == impl_flag]
        mean_orig_r = pop_r.token_f1.mean()
        replaced_r = pop_r.token_f1.copy()
        overlap_r = [i for i in replaced_r.index.intersection(random_sub_b.index)
                    if random_full.loc[i, "is_implicit"] == impl_flag]
        replaced_r.loc[overlap_r] = random_sub_b.loc[overlap_r, "token_f1_best_of_all_occurrences"].to_numpy()
        mean_bound_r = replaced_r.mean()
        rand_orig_by_stratum[stratum_name] = mean_orig_r
        rand_bound_by_stratum[stratum_name] = mean_bound_r
        rand_n_defined_orig_by_stratum[stratum_name] = int(pop_r.token_f1.notna().sum())
        rand_n_defined_bound_by_stratum[stratum_name] = int(replaced_r.notna().sum())

    agg_rows = []
    for e in EXPLAINERS:
        full_e = full[full.explainer == e].set_index("instance_id")
        rand_e = full[full.explainer == "random"].groupby("instance_id").token_f1.mean()
        sub_b = per_row_df[per_row_df.explainer == e].set_index("instance_id")
        for stratum_name, impl_flag in [("explicit", 0), ("implicit", 1)]:
            pop = full_e[full_e.is_implicit == impl_flag]
            mean_orig = pop.token_f1.mean()
            replaced = pop.token_f1.copy()
            overlap = [i for i in replaced.index.intersection(sub_b.index)
                      if full_e.loc[i, "is_implicit"] == impl_flag]
            replaced.loc[overlap] = sub_b.loc[overlap, "token_f1_best_of_all_occurrences"].to_numpy()
            mean_bound = replaced.mean()
            rand_mean = rand_e.reindex(pop.index).mean()
            rand_mean_bound = rand_bound_by_stratum[stratum_name]
            n_defined_original = int(pop.token_f1.notna().sum())
            n_defined_bound = int(replaced.notna().sum())
            agg_rows.append(dict(
                explainer=e, stratum=stratum_name, n=len(pop), n_rescored=len(overlap),
                n_defined_original=n_defined_original, n_defined_bound=n_defined_bound,
                token_f1_mean_original=mean_orig, token_f1_mean_bound=mean_bound,
                token_f1_mean_shift=mean_bound - mean_orig,
                control_subtracted_margin_original=mean_orig - rand_mean,
                control_subtracted_margin_bound=mean_bound - rand_mean,
                margin_shift=mean_bound - mean_orig,
                random_token_f1_mean_original=rand_mean,
                random_token_f1_mean_bound=rand_mean_bound,
                random_shift=rand_mean_bound - rand_mean,
                control_subtracted_margin_symmetric_rescore=mean_bound - rand_mean_bound,
                margin_shift_symmetric_rescore=(mean_bound - rand_mean_bound) - (mean_orig - rand_mean)))
    for stratum_name in ("explicit", "implicit"):
        agg_rows.append(dict(
            explainer="random", stratum=stratum_name,
            n=int((random_full.is_implicit == (0 if stratum_name == "explicit" else 1)).sum()),
            n_rescored=int((random_sub_b.index.isin(
                random_full[random_full.is_implicit == (0 if stratum_name == "explicit" else 1)].index)).sum()),
            n_defined_original=rand_n_defined_orig_by_stratum[stratum_name],
            n_defined_bound=rand_n_defined_bound_by_stratum[stratum_name],
            token_f1_mean_original=rand_orig_by_stratum[stratum_name],
            token_f1_mean_bound=rand_bound_by_stratum[stratum_name],
            token_f1_mean_shift=rand_bound_by_stratum[stratum_name] - rand_orig_by_stratum[stratum_name]))
    agg = pd.DataFrame(agg_rows)
    agg["bound_definition"] = ("Best-of-all-genuine-(word-boundary)-occurrences re-scoring of "
                               "the SAME banked champion attribution vectors (and, for random, "
                               "of every one of its draws, averaged the same way the banked "
                               "value itself is), substituted for the affected instances only. "
                               "`margin_shift` (control held FIXED at its banked, un-rescored "
                               "mean) is the CITABLE UPPER BOUND -- 'at most 0.006' -- not a "
                               "claim about which occurrence an explainer 'really' pointed at. "
                               "`margin_shift_symmetric_rescore` (renamed from `margin_shift_"
                               "tight`:, independent code review review round 2, 2026-09-24) re-scores the "
                               "control too (the generalisation runs-4) and is an ESTIMATE of the margin shift under "
                               "that symmetric rule, NOT itself a bound -- two of its eight "
                               "values are negative, and the bound runs the other way: "
                               "`margin_shift` bounds `margin_shift_symmetric_rescore` from "
                               "above, because re-scoring the control can only raise its own "
                               "score. The random control's own re-scored mean and shift are "
                               "reported as their own rows (explainer='random') and as the "
                               "random_* columns beside every explainer row that used them.")
    agg.to_csv(os.path.join(OUT, "61b_repeated_gold_string_rescoring_bound.csv"), index=False)
    manifest.record("61b_repeated_gold_string_rescoring_bound.csv")
    print("\n=== Part B ===")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
