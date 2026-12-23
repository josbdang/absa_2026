"""MACRO-F1 CEILING. Best macro-F1 of any function input -> label, i.e. one label per group.
Label-pure groups take their own label (optimal: it adds m to that class's TP and to its
predicted count P, raising 2TP/(n+P) since n+P > TP, and touches no other class). Conflicting
groups: majority rule under two tie policies; coordinate ascent from three majority starts +
30 random starts (seed 0) -> ACHIEVED value (a lower bound on the optimum); and an exact
UPPER BOUND, each class's F1 maximised independently (prefix of groups by descending share),
then averaged.
"""
from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common as C
from extract_test_spans import lower_key

from absa_xai.dataset import load_split

PARAMS = {"item": "1", "restarts": 30, "search_seed": 0, "max_length": 256,
          "tokenizer_primary": "microsoft/deberta-v3-base",
          "tokenizer_uncased": "bert-base-uncased",
          "tie_policies": {"tie_prefers_Neu_Neg_Pos": [2, 1, 0],
                           "tie_prefers_Pos_Neg_Neu": [0, 1, 2]}}
CLASSES = ("Pos", "Neg", "Neu")


def f1_macro(tp, p, n):
    return float(np.mean([2 * tp[c] / (n[c] + p[c]) if (n[c] + p[c]) else 0.0
                          for c in range(3)]))


def oracle_macro_f1(groups: dict, labels: Sequence) -> dict:
    nc = Counter(labels)
    n = [nc[c] for c in range(3)]
    tp0, p0, conf = [0, 0, 0], [0, 0, 0], []
    for g in groups.values():
        cnt = Counter(labels[i] for i in g)
        if len(cnt) == 1:
            c = next(iter(cnt))
            tp0[c] += len(g)
            p0[c] += len(g)
        else:
            conf.append(([cnt.get(c, 0) for c in range(3)], len(g)))

    def evaluate(assign):
        tp, p = tp0[:], p0[:]
        for (cnt, s), a in zip(conf, assign):
            tp[a] += cnt[a]
            p[a] += s
        return f1_macro(tp, p, n), tp, p

    def ascend(assign):
        best, tp, p = evaluate(assign)
        improved = True
        while improved:
            improved = False
            for j, (cnt, s) in enumerate(conf):
                cur = assign[j]
                for a in range(3):
                    if a == cur:
                        continue
                    tp[cur] -= cnt[cur]; p[cur] -= s; tp[a] += cnt[a]; p[a] += s
                    v = f1_macro(tp, p, n)
                    if v > best + 1e-12:
                        best, cur, improved = v, a, True
                    else:
                        tp[a] -= cnt[a]; p[a] -= s; tp[cur] += cnt[cur]; p[cur] += s
                assign[j] = cur
        return best

    def majority(order):
        return [next(c for c in order if cnt[c] == max(cnt)) for cnt, _ in conf]

    out = {"n_conflicting_groups_searched": len(conf)}
    best = -1.0
    starts = dict(PARAMS["tie_policies"])
    starts["tie_prefers_Neg_Neu_Pos"] = [1, 2, 0]
    for name, order in starts.items():
        a = majority(order)
        if name in PARAMS["tie_policies"]:
            out[f"macro_f1_majority_{name}"] = evaluate(a)[0]
        best = max(best, ascend(a[:]))
    rng = random.Random(PARAMS["search_seed"])
    for _ in range(PARAMS["restarts"]):
        best = max(best, ascend([rng.randrange(3) for _ in conf]))
    out["macro_f1_ceiling_achieved"] = best
    ub = []
    for c in range(3):
        items = sorted([(cnt[c], s) for cnt, s in conf if cnt[c] > 0], key=lambda t: -t[0] / t[1])
        A, B = tp0[c], n[c] + p0[c]
        r = A / B if B else 0.0
        for a, s in items:
            A += a
            B += s
            r = max(r, A / B)
        ub.append(2 * r)
    out["macro_f1_ceiling_upper_bound"] = float(np.mean(ub))
    for c, name in enumerate(CLASSES):
        out[f"f1_upper_bound_{name}"] = ub[c]
    if out["macro_f1_ceiling_achieved"] > out["macro_f1_ceiling_upper_bound"] + 1e-12:
        raise AssertionError("achieved macro-F1 exceeds its upper bound")
    return out


def group_stats(keys, labels, implicit, review_ids) -> dict:
    groups = C.groups_of(keys)
    n = len(keys)
    size = np.array([len(groups[k]) for k in keys])
    conflicting = {k for k, g in groups.items() if len({labels[i] for i in g}) > 1}
    in_conf = np.array([k in conflicting for k in keys])
    colliding = size > 1
    impl = np.asarray(implicit, dtype=bool)
    min_err = sum(len(g) - Counter(labels[i] for i in g).most_common(1)[0][1]
                  for g in groups.values())
    lab = np.asarray(labels)
    impl_per_review = Counter(r for r, f in zip(review_ids, impl) if f)
    cross_review = sum(1 for g in groups.values() if len({review_ids[i] for i in g}) > 1)
    row = {
        "n_instances": n,
        "n_reviews": len(set(review_ids)),
        "n_distinct_inputs": len(groups),
        "n_instances_in_colliding_groups": int(colliding.sum()),
        "share_instances_in_colliding_groups": float(colliding.mean()),
        "n_colliding_groups": sum(1 for g in groups.values() if len(g) > 1),
        "n_unique_input_instances": int((size == 1).sum()),
        "max_group_size": int(size.max()),
        "n_groups_spanning_two_reviews": cross_review,
        "n_label_conflicting_groups": len(conflicting),
        "n_instances_in_label_conflicting_groups": int(in_conf.sum()),
        "share_instances_in_label_conflicting_groups": float(in_conf.mean()),
        "n_instances_outside_label_conflicting_groups": int((~in_conf).sum()),
        "min_possible_errors": int(min_err),
        "accuracy_ceiling": 1 - min_err / n,
        "tie_handling_accuracy": "majority label per group; ties irrelevant to the count",
    }
    for c, name in enumerate(CLASSES):
        m = lab == c
        row[f"n_{name}"] = int(m.sum())
        row[f"n_{name}_in_label_conflicting_groups"] = int((m & in_conf).sum())
        row[f"share_{name}_in_label_conflicting_groups"] = float((m & in_conf).sum() / m.sum())
    row.update({
        "n_implicit": int(impl.sum()),
        "n_implicit_in_colliding_groups": int((impl & colliding).sum()),
        "n_implicit_in_label_conflicting_groups": int((impl & in_conf).sum()),
        "n_reviews_with_ge1_implicit": len(impl_per_review),
        "n_reviews_with_ge2_implicit": sum(1 for v in impl_per_review.values() if v >= 2),
        "n_explicit_in_colliding_groups": int((~impl & colliding).sum()),
        "n_explicit_in_label_conflicting_groups": int((~impl & in_conf).sum()),
    })
    row.update(oracle_macro_f1(groups, list(labels)))
    return row


def partition_signature(keys) -> frozenset:
    return frozenset(frozenset(g) for g in C.groups_of(keys).values())


def tokenizer_keys(insts, name):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    out = []
    for i in insts:
        e = tok(i.text, i.aspect_surface, truncation="only_first",
                max_length=PARAMS["max_length"])
        out.append(repr((tuple(e["input_ids"]), tuple(e.get("token_type_ids", ())))))
    return out


def main() -> None:
    rows = []
    tv = load_split(C.TRAIN_CSV) + load_split(C.VAL_CSV)
    for split, insts in (("train", load_split(C.TRAIN_CSV)), ("val", load_split(C.VAL_CSV)),
                         ("train_val", tv)):
        labels = [i.label for i in insts]
        impl = [i.is_implicit_aspect for i in insts]
        rids = [i.review_id for i in insts]
        k_cased = [C.input_key(i.text, i.aspect) for i in insts]
        k_lower = [C.input_key(lower_key(i.text), lower_key(i.aspect_surface)) for i in insts]
        pipe = [str(i.collision_group_id) for i in insts]
        if partition_signature(pipe) != partition_signature(k_cased):
            raise AssertionError(f"{split}: pipeline collision_group_id partition != input key")
        tk_cased = tokenizer_keys(insts, PARAMS["tokenizer_primary"])
        tk_uncased = tokenizer_keys(insts, PARAMS["tokenizer_uncased"])
        cased_equal = partition_signature(tk_cased) == partition_signature(k_cased)
        if not cased_equal:
            raise AssertionError(f"{split}: DeBERTa-v3 token partition != cased string partition")
        for variant, keys, tkeys in (("cased_exact", k_cased, tk_cased),
                                     ("lower_accentstrip", k_lower, tk_uncased)):
            r = {"split": split, "key_variant": variant,
                 "primary": int(variant == "cased_exact"),
                 "label_source": "data/processed/train.csv + val.csv sentiment"
                 if split == "train_val" else f"data/processed/{split}.csv sentiment"}
            r.update(group_stats(keys, labels, impl, rids))
            r["tokenizer_checked"] = (PARAMS["tokenizer_primary"] if variant == "cased_exact"
                                      else PARAMS["tokenizer_uncased"])
            r["n_distinct_inputs_token_level"] = len(set(tkeys))
            r["token_partition_equals_string_partition"] = int(
                partition_signature(tkeys) == partition_signature(keys))
            if variant == "lower_accentstrip":
                ts = group_stats(tkeys, labels, impl, rids)
                r["n_label_conflicting_groups_token_level"] = ts["n_label_conflicting_groups"]
                r["accuracy_ceiling_token_level"] = ts["accuracy_ceiling"]
            rows.append(r)

    spans = C.load_spans()
    ids = [s["instance_id"] for s in spans]
    pos = {iid: j for j, iid in enumerate(ids)}
    champ = [C.load_preds(C.test_pred_file(C.CHAMPION_ARM, s)) for s in C.SEEDS]
    order = [pos[iid] for iid in champ[0]["instance_id"]]
    if sorted(order) != list(range(len(ids))):
        raise AssertionError("prediction file and span artefact cover different instances")
    for p in champ[1:]:
        if list(p["instance_id"]) != list(champ[0]["instance_id"]) or \
                not np.array_equal(p["gold"], champ[0]["gold"]):
            raise AssertionError("gold labels differ across champion seeds")
    other = C.load_preds(C.test_pred_file("roberta-base_ce_text_pair", 42))
    if not np.array_equal(other["gold"], champ[0]["gold"]):
        raise AssertionError("gold labels differ across arms")
    gold_by_id = dict(zip(champ[0]["instance_id"], champ[0]["gold"].tolist()))
    rid_by_id = dict(zip(champ[0]["instance_id"], champ[0]["review_id"]))
    labels = [gold_by_id[i] for i in ids]
    rids = [s["review_id"] for s in spans]
    if any(rid_by_id[i] != r for i, r in zip(ids, rids)):
        raise AssertionError("review_id in the artefact disagrees with the stored predictions")
    impl = [bool(s["is_implicit"]) for s in spans]
    k_cased = [s["input_key_sha256"] for s in spans]
    k_lower = [s["input_key_lower_sha256"] for s in spans]
    pipe = [str(s["pipeline_collision_group_id"]) for s in spans]
    pipe_equal = partition_signature(pipe) == partition_signature(k_cased)
    if not pipe_equal:
        raise AssertionError("test: pipeline collision_group_id partition != input key")
    fp = {}
    for p in champ:
        for iid, pr in zip(p["instance_id"], p["probs"]):
            fp.setdefault(iid, []).append(tuple(np.round(pr, 6)))
    groups = C.groups_of(k_cased)
    n_groups_nonconstant_fp = sum(
        1 for g in groups.values() if len({tuple(fp[ids[i]]) for i in g}) > 1)
    for variant, keys in (("cased_exact", k_cased), ("lower_accentstrip", k_lower)):
        r = {"split": "test", "key_variant": variant, "primary": int(variant == "cased_exact"),
             "label_source": "The classifier benchmark evaluation/preds champion `gold` column (5 seeds identical)"}
        r.update(group_stats(keys, labels, impl, rids))
        r["tokenizer_checked"] = "none (test not tokenised; sealed)"
        if variant == "cased_exact":
            r["n_groups_with_nonconstant_champion_probs_6dp"] = n_groups_nonconstant_fp
        rows.append(r)

    h = {(r["split"], r["input_includes_category"], r["text_normalised"]): r
         for r in C.read_csv_rows(C.ROOT / "analysis" / "tables" / "00h_accuracy_ceiling.csv")}
    for r in rows:
        sp = {"train_val": "train_val", "test": "dev_test"}.get(r["split"])
        if sp is None:
            continue
        ref = h[(sp, "False", "True" if r["key_variant"] == "lower_accentstrip" else "False")]
        r["ref_00h_distinct_inputs"] = int(ref["distinct_model_inputs"])
        r["ref_00h_conflicting_inputs"] = int(ref["inputs_with_conflicting_labels"])
        r["ref_00h_instances_in_conflicting"] = int(ref["quadruplets_in_conflicting_inputs"])
        r["ref_00h_min_errors"] = int(ref["min_possible_errors"])
        same = (r["n_distinct_inputs"] == r["ref_00h_distinct_inputs"]
                and r["n_label_conflicting_groups"] == r["ref_00h_conflicting_inputs"]
                and r["n_instances_in_label_conflicting_groups"]
                == r["ref_00h_instances_in_conflicting"]
                and r["min_possible_errors"] == r["ref_00h_min_errors"])
        r["reproduces_00h"] = int(same)
        r["ref_00h_n_quadruplets"] = int(ref["quadruplets"])
        if r["split"] == "test" and r["key_variant"] == "cased_exact" and not same:
            raise AssertionError(f"{r['split']}: does not reproduce table 00h")
    prov = C.provenance(__file__, PARAMS, PARAMS["search_seed"],
                        [C.TRAIN_CSV, C.VAL_CSV, C.SPANS_JSONL,
                         *[C.test_pred_file(C.CHAMPION_ARM, s) for s in C.SEEDS]])
    p = C.write_table("t01_prediction_unit", rows, prov)
    for r in rows:
        print(r["split"], r["key_variant"], r["n_distinct_inputs"],
              r["n_instances_in_colliding_groups"], r["n_label_conflicting_groups"],
              r["n_instances_in_label_conflicting_groups"], round(r["accuracy_ceiling"], 5),
              round(r["macro_f1_ceiling_achieved"], 4), round(r["macro_f1_ceiling_upper_bound"], 4))
    print("wrote", p)


if __name__ == "__main__":
    C.run_main(main)
