"""Outputs analysis/tables/00*.csv plus a JSON report. Numbers here become G0
assertions: once recorded, a mismatch on any later run is a hard stop.

Run:  .venv\\Scripts\\python.exe -m absa_xai.profile_data
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from absa_xai import provenance
from absa_xai import seal as SEAL
from absa_xai.edurabsa import Quadruplet, group_by_review, load_corpus, normalise_text

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
TABLES = ROOT / "analysis" / "tables"

_WORD_RE = __import__("re").compile(r"[a-z0-9']+")


def words(text: str) -> list[str]:
    return _WORD_RE.findall(normalise_text(text))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  wrote {path.relative_to(ROOT)}  ({len(rows)} rows)")


def profile_overall(quads: dict[str, list[Quadruplet]], reports) -> list[dict]:
    rows = []
    for split, qs in quads.items():
        rep = reports[split]
        sent = Counter(q.sentiment for q in qs)
        total = max(len(qs), 1)
        rows.append({
            "split": split,
            "source_file": rep.source,
            "reviews_total": rep.reviews_total,
            "reviews_zero_quadruplets": rep.reviews_with_zero_quadruplets,
            "reviews_empty_overall_sentiment": rep.reviews_empty_overall_sentiment,
            "quadruplets_seen": rep.quadruplets_seen,
            "quadruplets_kept": rep.quadruplets_kept,
            "dropped_no_sentiment": rep.dropped_no_sentiment,
            "dropped_empty_text": rep.dropped_empty_text,
            "pos": sent.get("Pos", 0), "neg": sent.get("Neg", 0), "neu": sent.get("Neu", 0),
            "pos_pct": round(100 * sent.get("Pos", 0) / total, 2),
            "neg_pct": round(100 * sent.get("Neg", 0) / total, 2),
            "neu_pct": round(100 * sent.get("Neu", 0) / total, 2),
            "imbalance_ratio_pos_over_neu": round(sent.get("Pos", 0) / max(sent.get("Neu", 1), 1), 2),
            "implicit_aspect": rep.implicit_aspect,
            "implicit_aspect_pct": round(100 * rep.implicit_aspect / total, 2),
            "implicit_opinion": rep.implicit_opinion,
            "implicit_opinion_pct": round(100 * rep.implicit_opinion / total, 2),
            "implicit_both": rep.implicit_both,
            "aspect_not_substring": rep.aspect_not_substring,
            "opinion_not_substring": rep.opinion_not_substring,
            "distinct_categories": len(rep.category_counts),
        })
    return rows


def profile_rationales(quads: dict[str, list[Quadruplet]]) -> tuple[list[dict], list[dict]]:
    summary, per_split_pairs = [], []
    for split, qs in quads.items():
        n = max(len(qs), 1)
        with_op = [q for q in qs if q.has_rationale]
        in_text = [q for q in with_op if q.opinion_in_text]
        lens = [len(words(q.opinion or "")) for q in with_op]
        implicit_with_op = [q for q in qs if q.is_implicit_aspect and q.has_rationale]

        jac, disjoint = [], 0
        for _, group in group_by_review(qs).items():
            g = [q for q in group if q.has_rationale]
            for a, b in combinations(g, 2):
                sa, sb = set(words(a.opinion or "")), set(words(b.opinion or ""))
                if not sa or not sb:
                    continue
                j = len(sa & sb) / len(sa | sb)
                jac.append(j)
                if j == 0.0:
                    disjoint += 1
        jac.sort()
        lens.sort()
        summary.append({
            "split": split,
            "quadruplets": len(qs),
            "with_opinion_span": len(with_op),
            "with_opinion_span_pct": round(100 * len(with_op) / n, 2),
            "opinion_span_in_text": len(in_text),
            "opinion_span_in_text_pct": round(100 * len(in_text) / max(len(with_op), 1), 2),
            "opinion_len_words_mean": round(sum(lens) / max(len(lens), 1), 2),
            "opinion_len_words_median": lens[len(lens) // 2] if lens else 0,
            "implicit_aspect_WITH_opinion": len(implicit_with_op),
            "implicit_aspect_WITH_opinion_pct_of_implicit": round(
                100 * len(implicit_with_op) / max(sum(1 for q in qs if q.is_implicit_aspect), 1), 2),
            "M2_pairs_compared": len(jac),
            "M2_median_jaccard": round(jac[len(jac) // 2], 4) if jac else None,
            "M2_mean_jaccard": round(sum(jac) / len(jac), 4) if jac else None,
            "M2_fully_disjoint_pairs": disjoint,
            "M2_fully_disjoint_pct": round(100 * disjoint / max(len(jac), 1), 2),
        })
        per_split_pairs.append({"split": split, "n_pairs": len(jac)})
    return summary, per_split_pairs


def profile_subdomains(quads: dict[str, list[Quadruplet]]) -> list[dict]:
    rows = []
    for split, qs in quads.items():
        by_type: dict[str, list[Quadruplet]] = defaultdict(list)
        for q in qs:
            by_type[q.review_type or "UNKNOWN"].append(q)
        for rtype, group in sorted(by_type.items()):
            sent = Counter(q.sentiment for q in group)
            n = max(len(group), 1)
            reviews = {q.review_id for q in group}
            multi_pol = 0
            for _, g in group_by_review(group).items():
                if len({q.sentiment for q in g}) >= 2:
                    multi_pol += 1
            rows.append({
                "split": split, "review_type": rtype,
                "reviews": len(reviews), "quadruplets": len(group),
                "quads_per_review": round(len(group) / max(len(reviews), 1), 2),
                "pos_pct": round(100 * sent.get("Pos", 0) / n, 2),
                "neg_pct": round(100 * sent.get("Neg", 0) / n, 2),
                "neu_pct": round(100 * sent.get("Neu", 0) / n, 2),
                "implicit_aspect_pct": round(
                    100 * sum(1 for q in group if q.is_implicit_aspect) / n, 2),
                "implicit_opinion_pct": round(
                    100 * sum(1 for q in group if not q.has_rationale) / n, 2),
                "distinct_categories": len({q.category for q in group if q.category}),
                "M_G_multipolarity_reviews": multi_pol,
                "M_G_multipolarity_pct": round(100 * multi_pol / max(len(reviews), 1), 2),
            })
    return rows


def profile_multiaspect(quads: dict[str, list[Quadruplet]]) -> list[dict]:
    rows = []
    for split, qs in quads.items():
        groups = group_by_review(qs)
        n_rev = max(len(groups), 1)
        ge2_aspects = ge2_distinct_aspects = ge2_polarities = 0
        eligible_pairs = eligible_pairs_explicit = 0
        for _, g in groups.items():
            if len(g) >= 2:
                ge2_aspects += 1
            explicit = [q for q in g if not q.is_implicit_aspect]
            if len({normalise_text(q.aspect or "") for q in explicit}) >= 2:
                ge2_distinct_aspects += 1
            if len({q.sentiment for q in g}) >= 2:
                ge2_polarities += 1
                for a, b in combinations(g, 2):
                    if a.sentiment != b.sentiment:
                        eligible_pairs += 1
                        if not a.is_implicit_aspect and not b.is_implicit_aspect:
                            eligible_pairs_explicit += 1
        rows.append({
            "split": split, "reviews": len(groups),
            "reviews_ge2_quadruplets": ge2_aspects,
            "reviews_ge2_quadruplets_pct": round(100 * ge2_aspects / n_rev, 2),
            "reviews_ge2_DISTINCT_aspect_terms": ge2_distinct_aspects,
            "reviews_ge2_DISTINCT_aspect_terms_pct": round(100 * ge2_distinct_aspects / n_rev, 2),
            "M1_reviews_ge2_POLARITIES": ge2_polarities,
            "M1_reviews_ge2_POLARITIES_pct": round(100 * ge2_polarities / n_rev, 2),
            "M1_eligible_contrast_pairs": eligible_pairs,
            "M1_eligible_pairs_both_explicit": eligible_pairs_explicit,
            "M1_KILL_GATE_pct_ge_20": bool(100 * ge2_polarities / n_rev >= 20.0),
        })
    return rows


def _jsd(p: Counter, q: Counter) -> float:
    """Jensen-Shannon divergence (base 2) between two unigram distributions."""
    vocab = set(p) | set(q)
    tp, tq = max(sum(p.values()), 1), max(sum(q.values()), 1)
    out = 0.0
    for w in vocab:
        pi, qi = p[w] / tp, q[w] / tq
        mi = 0.5 * (pi + qi)
        if pi > 0:
            out += 0.5 * pi * math.log2(pi / mi)
        if qi > 0:
            out += 0.5 * qi * math.log2(qi / mi)
    return out


def profile_lexical_shift(quads: dict[str, list[Quadruplet]], seed: int = 42,
                          n_perm: int = 200, split: str = "train_val") -> list[dict]:
    """
    M-E. Is cross-sub-domain lexical divergence real, or an artefact of sample size?

    1. **It pooled the test set.** The old version iterated every split, so
       the M-E kill test read `dev_test` -- three lines above a printed seal note.
       It now takes ONE split and defaults to `train_val` (G2).

    The corrected analysis strengthens the conclusion: ratios ~3.2-3.8 (was
    2.07-2.78), p = 0.005 at 200 permutations.
    """
    all_q = quads[split]
    texts_by_type: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for q in all_q:
        key = f"{q.split_file}:{q.review_id}"
        if key in seen:
            continue
        seen.add(key)
        texts_by_type[q.review_type or "UNKNOWN"].append(q.text)

    rng = random.Random(seed)
    rows: list[dict] = []
    counters = {rt: Counter(w for t in ts for w in words(t)) for rt, ts in texts_by_type.items()}

    for a, b in combinations(sorted(texts_by_type), 2):
        ta, tb = texts_by_type[a], texts_by_type[b]
        n_a, n_b = len(ta), len(tb)
        if min(n_a, n_b) < 30:
            continue
        obs = _jsd(counters[a], counters[b])

        pool = ta + tb
        null_vals: list[float] = []
        for _ in range(n_perm):
            shuf = pool[:]
            rng.shuffle(shuf)
            ca = Counter(w for t in shuf[:n_a] for w in words(t))
            cb = Counter(w for t in shuf[n_a:n_a + n_b] for w in words(t))
            null_vals.append(_jsd(ca, cb))
        null_mean = sum(null_vals) / len(null_vals)
        null_max = max(null_vals)
        n_ge = sum(1 for v in null_vals if v >= obs)
        p_perm = (n_ge + 1) / (len(null_vals) + 1)

        rows.append({
            "comparison": f"{a} vs {b}", "kind": "cross-subdomain, size-matched null",
            "n_a": n_a, "n_b": n_b, "jsd_observed": round(obs, 5),
            "null_mean": round(null_mean, 5), "null_max": round(null_max, 5),
            "ratio_to_null_mean": round(obs / null_mean, 2) if null_mean else None,
            "p_permutation": round(p_perm, 4),
            "n_permutations": len(null_vals),
            "exceeds_null": obs > null_max,
            "split": split,
        })
    return rows


def profile_categories(quads: dict[str, list[Quadruplet]]) -> list[dict]:
    per_split = {s: Counter(q.category for q in qs if q.category) for s, qs in quads.items()}
    all_cats = sorted({c for c in set().union(*[set(c) for c in per_split.values()])})
    rows = []
    for cat in all_cats:
        row: dict[str, Any] = {"category": cat}
        for split in quads:
            row[f"n_{split}"] = per_split[split].get(cat, 0)
        present = [s for s in quads if per_split[s].get(cat, 0) > 0]
        row["present_in"] = "+".join(present)
        row["train_only"] = present == ["train_val"]
        row["devtest_only"] = present == ["dev_test"]
        rows.append(row)
    return rows


def profile_ceiling(quads: dict[str, list[Quadruplet]]) -> list[dict]:
    """    This is the honest denominator for every macro-F1 in the paper.
    """
    rows = []
    for split, qs in quads.items():
        for norm in (False, True):
            def key(q: Quadruplet, with_cat: bool) -> tuple:
                text = normalise_text(q.text) if norm else q.text
                asp = q.aspect if q.aspect is not None else "<IMPLICIT>"
                asp = normalise_text(asp) if norm else asp
                return (text, asp, q.category) if with_cat else (text, asp)

            for with_cat in (False, True):
                groups: dict[tuple, Counter] = defaultdict(Counter)
                for q in qs:
                    groups[key(q, with_cat)][q.sentiment] += 1
                total = sum(sum(c.values()) for c in groups.values())
                conflicting = sum(1 for c in groups.values() if len(c) > 1)
                min_errors = sum(sum(c.values()) - max(c.values()) for c in groups.values())
                rows.append({
                    "split": split,
                    "input_includes_category": with_cat,
                    "text_normalised": norm,
                    "quadruplets": total,
                    "distinct_model_inputs": len(groups),
                    "inputs_with_conflicting_labels": conflicting,
                    "quadruplets_in_conflicting_inputs": sum(
                        sum(c.values()) for c in groups.values() if len(c) > 1),
                    "min_possible_errors": min_errors,
                    "irreducible_error_pct": round(100 * min_errors / max(total, 1), 3),
                    "exact_accuracy_ceiling_pct": round(100 * (1 - min_errors / max(total, 1)), 3),
                })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 0.3/0.3b measure-first profiling")
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--out-dir", default=str(TABLES))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out_dir)
    print(f"Loading EduRABSA from {args.raw_dir} ...")
    with SEAL.read_raw_source(
            "absa_xai.profile_data: COMPOSITION profiling of the sealed dev/test "
            "stratum for analysis/tables/00d_subdomain_profile.csv, an allowed "
            "manuscript table. No outcome, no model, no decision gate.") as _rg:
        quads, reports = load_corpus(args.raw_dir)
    raw_source_record = _rg.record()
    for split, qs in quads.items():
        print(f"  {split}: {len(qs):,} quadruplets from {reports[split].reviews_total:,} reviews")

    print("\nProfiling ...")
    overall = profile_overall(quads, reports)
    _write_csv(out / "00_dataset_profile.csv", overall)

    rat, _ = profile_rationales(quads)
    _write_csv(out / "00c_rationale_profile.csv", rat)

    _write_csv(out / "00d_subdomain_profile.csv", profile_subdomains(quads))
    ma = profile_multiaspect(quads)
    _write_csv(out / "00e_multiaspect_support.csv", ma)
    lex = profile_lexical_shift(quads, seed=args.seed)
    _write_csv(out / "00f_lexical_shift.csv", lex)
    _write_csv(out / "00g_category_contingency.csv", profile_categories(quads))
    ceil = profile_ceiling(quads)
    _write_csv(out / "00h_accuracy_ceiling.csv", ceil)

    report = {
        "provenance": provenance.stamp({"stage": "0.3", "seed": args.seed}, seed=args.seed),
        "load_reports": {k: v.as_dict() for k, v in reports.items()},
        "raw_source_read": raw_source_record,
    }
    (out / "00_profile_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  wrote {(out / '00_profile_report.json').relative_to(ROOT)}")

    print("\n" + "=" * 72)
    print("MEASURE-FIRST GATES  ")
    print("=" * 72)

    tv = next((r for r in ma if r["split"] == "train_val"), None)
    if tv:
        pct = tv["M1_reviews_ge2_POLARITIES_pct"]
        verdict = "PASS" if pct >= 20 else "FAIL -> aspect-contrastive line has no denominator"
        print(f"M1  multi-polarity reviews in train_val: {pct:.1f}%  [{verdict}]  "
              f"<- THE GATE")
        print(f"    eligible contrast pairs            : {tv['M1_eligible_contrast_pairs']:,} "
              f"({tv['M1_eligible_pairs_both_explicit']:,} both-explicit)")
    dt = next((r for r in ma if r["split"] == "dev_test"), None)
    if dt:
        print(f"M1  multi-polarity reviews in dev_test : "
              f"{dt['M1_reviews_ge2_POLARITIES_pct']:.1f}%  "
              f"[test split -- composition only, not a gate]")

    for r in rat:
        med = r["M2_median_jaccard"]
        if med is not None:
            v = "PASS" if med < 0.3 else "CONCERN -> rationales overlap across aspects"
            print(f"M2  {r['split']:<9} median opinion-span Jaccard: {med:.3f}  "
                  f"({r['M2_fully_disjoint_pct']:.0f}% fully disjoint)  [{v}]")

    for r in lex:
        v = "PASS" if r.get("exceeds_null") else "FAIL -> no measurable shift"
        print(f"M-E {r['comparison']:<34} JSD={r['jsd_observed']:.4f}  "
              f"x{r['ratio_to_null_mean']} vs size-matched null  "
              f"p={r['p_permutation']:.4f}  [{v}]")

    for r in overall:
        print(f"{r['split']:<9} implicit aspects: {r['implicit_aspect']:,} "
              f"({r['implicit_aspect_pct']:.1f}%)   implicit opinions: "
              f"{r['implicit_opinion']:,} ({r['implicit_opinion_pct']:.1f}%)")
    for r in rat:
        print(f"{r['split']:<9} gold rationales: {r['with_opinion_span']:,} "
              f"({r['with_opinion_span_pct']:.1f}%), in-text "
              f"{r['opinion_span_in_text_pct']:.1f}%; implicit-aspect quads that STILL "
              f"have a rationale: {r['implicit_aspect_WITH_opinion']:,}")
    print("-" * 72)
    print("ACCURACY CEILING under the (text, aspect) encoding  [train_val decides]")
    for r in ceil:
        if r["split"] != "train_val" or r["text_normalised"]:
            continue
        tag = "with category" if r["input_includes_category"] else "WITHOUT category"
        print(f"  {tag:<24} ceiling {r['exact_accuracy_ceiling_pct']:.2f}%  "
              f"(irreducible {r['irreducible_error_pct']:.2f}%, "
              f"{r['inputs_with_conflicting_labels']:,} colliding inputs)")
    base = next(r for r in ceil if r["split"] == "train_val"
                and not r["input_includes_category"] and not r["text_normalised"])
    withc = next(r for r in ceil if r["split"] == "train_val"
                 and r["input_includes_category"] and not r["text_normalised"])
    print(f"  => excluding the aspect category costs "
          f"{withc['exact_accuracy_ceiling_pct'] - base['exact_accuracy_ceiling_pct']:.2f} "
          f"accuracy points")
    print("=" * 72)
    print("\nSEAL NOTE (G2): only the train_val rows may inform a design decision.")
    print("dev_test rows are printed for completeness and are NOT decision inputs.")
    print("\nDone. G0 in absa_xai/qc.py asserts the corpus counts")
    print("shown above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
