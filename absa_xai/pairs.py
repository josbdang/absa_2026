"""
the aspect-PAIR population for candidates A and C. Zero GPU.

  It also measures the two quantities that decide whether candidate C is more
  than mean-centring:

    m-distribution   For a review with m distinct explicit aspects, the
                     FOIL-AVERAGED contrastive attribution is exactly
                     (m/(m-1)) * (phi_i - mean_j phi_j)  -- a positive rescaling
                     of mean-centring, hence the same top-k and the same ranking.
                     The SINGLE-FOIL form escapes that identity only when m >= 3
                     (at m = 2, phi_i - phi_j = 2*(phi_i - mean)). So the size of
                     the m >= 3 population is the size of the only region in which
                     C is not, algebraically, a normalisation step.

SEAL (G2). Decisions are made on train_val only. dev_test rows are computed for
completeness ONLY when --include-dev-test is passed, and are never a decision
input.

Run:  .venv\\Scripts\\python.exe -m absa_xai.pairs
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from itertools import combinations, permutations
from pathlib import Path
from typing import Any, Iterable

from absa_xai import provenance
from absa_xai import seal as SEAL
from absa_xai.edurabsa import Quadruplet, group_by_review, load_corpus, normalise_text

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "analysis" / "scratch"

_SENT_END = re.compile(r"(?<=[.!?])[\s]+|[\r\n]+")
_ABBREV = re.compile(r"\b(?:dr|mr|mrs|ms|prof|vs|etc|e\.g|i\.e|approx|no)\.\s*$", re.I)


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return [(start, end)] character offsets of sentences. Never drops characters."""
    spans: list[tuple[int, int]] = []
    start = 0
    for m in _SENT_END.finditer(text):
        end = m.start()
        if end <= start:
            continue
        if _ABBREV.search(text[start:end + 1]):
            continue
        spans.append((start, end))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans or [(0, len(text))]


def sentence_index(spans: list[tuple[int, int]], pos: int) -> int:
    for k, (s, e) in enumerate(spans):
        if s <= pos < e:
            return k
    return len(spans) - 1


def find_span(text: str, needle: str) -> tuple[int, int, int]:
    """
    Locate `needle` in `text`, case-insensitively on a whitespace-normalised view.

    Returns (start, end, n_occurrences). n_occurrences > 1 means the gold span is
    AMBIGUOUS -- the annotation gives a string, not an offset, so we cannot know
    which occurrence the annotator meant. That count is reported, not hidden: it
    bounds the precision of every plausibility metric built on these spans.
    """
    if not needle:
        return (-1, -1, 0)
    low_t, low_n = text.lower(), needle.lower()
    occ = []
    i = low_t.find(low_n)
    while i != -1:
        occ.append(i)
        i = low_t.find(low_n, i + 1)
    if not occ:
        return (-1, -1, 0)
    return (occ[0], occ[0] + len(needle), len(occ))


@dataclass
class AspectPair:
    """One ORDERED pair (target i, foil j) drawn from one review."""
    review_id: str
    split: str
    review_type: str | None
    target_qid: str
    foil_qid: str
    target_aspect: str
    foil_aspect: str
    target_sentiment: str
    foil_sentiment: str
    opposite_polarity: bool
    same_sentence: bool
    sent_distance: int
    char_distance: int
    m_distinct_aspects: int
    escapes_centring_identity: bool
    target_span_ambiguous: bool
    foil_span_ambiguous: bool
    spans_overlap: bool


@dataclass
class Waterfall:
    split: str = ""
    quadruplets: int = 0
    reviews: int = 0
    reviews_ge2_quadruplets: int = 0
    quads_implicit_aspect: int = 0
    quads_explicit: int = 0
    ordered_pairs_all: int = 0
    pairs_identical_model_input: int = 0
    pairs_aspect_not_in_text: int = 0
    pairs_opinion_not_locatable: int = 0
    pairs_admissible: int = 0
    pairs_admissible_opposite_polarity: int = 0
    pairs_same_sentence: int = 0
    pairs_same_sentence_opposite: int = 0
    pairs_diff_sentence: int = 0
    pairs_diff_sentence_opposite: int = 0
    pairs_m_ge3: int = 0
    pairs_m_ge3_same_sentence: int = 0
    pairs_m_ge3_same_sentence_opposite: int = 0
    reviews_contributing_pairs: int = 0
    reviews_contributing_same_sentence: int = 0
    max_pairs_from_one_review: int = 0
    design_effect: float = 0.0
    effective_n_pairs: float = 0.0
    effective_n_same_sentence: float = 0.0
    pairs_target_span_ambiguous: int = 0
    pairs_spans_overlap: int = 0


def _cluster_stats(pairs: Iterable[AspectPair]) -> tuple[int, int, float, float]:
    """        n_eff = n / DEFF ,   DEFF = 1 + (mean cluster size - 1) * rho
    """
    by_review: Counter[str] = Counter(p.review_id for p in pairs)
    n = sum(by_review.values())
    k = len(by_review)
    if k == 0:
        return 0, 0, 0.0, 0.0
    mbar = n / k
    deff_worst = mbar
    return k, max(by_review.values()), deff_worst, n / deff_worst


def build_pairs(quads: list[Quadruplet], split: str) -> tuple[list[AspectPair], Waterfall]:
    wf = Waterfall(split=split, quadruplets=len(quads))
    groups = group_by_review(quads)
    wf.reviews = len(groups)
    out: list[AspectPair] = []

    for _, group in groups.items():
        if len(group) >= 2:
            wf.reviews_ge2_quadruplets += 1
        explicit = []
        for q in group:
            if q.is_implicit_aspect:
                wf.quads_implicit_aspect += 1
            else:
                wf.quads_explicit += 1
                explicit.append(q)
        if len(explicit) < 2:
            continue

        text = explicit[0].text
        sents = split_sentences(text)
        m = len({normalise_text(q.aspect or "") for q in explicit})

        info: dict[str, dict[str, Any]] = {}
        for q in explicit:
            a_s, a_e, a_n = find_span(text, q.aspect or "")
            o_s, o_e, o_n = find_span(text, q.opinion or "")
            info[q.instance_id] = {
                "a": (a_s, a_e, a_n), "o": (o_s, o_e, o_n),
                "sent": sentence_index(sents, o_s) if o_s >= 0 else -1,
            }

        for qi, qj in permutations(explicit, 2):
            wf.ordered_pairs_all += 1
            ai = normalise_text(qi.aspect or "")
            aj = normalise_text(qj.aspect or "")
            if ai == aj:
                wf.pairs_identical_model_input += 1
                continue
            ii, jj = info[qi.instance_id], info[qj.instance_id]
            if ii["a"][2] == 0 or jj["a"][2] == 0:
                wf.pairs_aspect_not_in_text += 1
                continue
            if ii["o"][2] == 0 or jj["o"][2] == 0:
                wf.pairs_opinion_not_locatable += 1
                continue

            same_sent = ii["sent"] == jj["sent"]
            opposite = qi.sentiment != qj.sentiment
            overlap = not (ii["o"][1] <= jj["o"][0] or jj["o"][1] <= ii["o"][0])
            char_d = 0 if overlap else min(
                abs(ii["o"][0] - jj["o"][1]), abs(jj["o"][0] - ii["o"][1])
            )

            out.append(AspectPair(
                review_id=qi.review_id, split=split, review_type=qi.review_type,
                target_qid=qi.instance_id, foil_qid=qj.instance_id,
                target_aspect=qi.aspect or "", foil_aspect=qj.aspect or "",
                target_sentiment=qi.sentiment, foil_sentiment=qj.sentiment,
                opposite_polarity=opposite,
                same_sentence=same_sent,
                sent_distance=abs(ii["sent"] - jj["sent"]),
                char_distance=char_d,
                m_distinct_aspects=m,
                escapes_centring_identity=(m >= 3),
                target_span_ambiguous=ii["o"][2] > 1,
                foil_span_ambiguous=jj["o"][2] > 1,
                spans_overlap=overlap,
            ))

    wf.pairs_admissible = len(out)
    wf.pairs_admissible_opposite_polarity = sum(1 for p in out if p.opposite_polarity)
    ss = [p for p in out if p.same_sentence]
    wf.pairs_same_sentence = len(ss)
    wf.pairs_same_sentence_opposite = sum(1 for p in ss if p.opposite_polarity)
    wf.pairs_diff_sentence = wf.pairs_admissible - wf.pairs_same_sentence
    wf.pairs_diff_sentence_opposite = (
        wf.pairs_admissible_opposite_polarity - wf.pairs_same_sentence_opposite)
    wf.pairs_m_ge3 = sum(1 for p in out if p.escapes_centring_identity)
    wf.pairs_m_ge3_same_sentence = sum(
        1 for p in ss if p.escapes_centring_identity)
    wf.pairs_m_ge3_same_sentence_opposite = sum(
        1 for p in ss if p.escapes_centring_identity and p.opposite_polarity)
    wf.pairs_target_span_ambiguous = sum(1 for p in out if p.target_span_ambiguous)
    wf.pairs_spans_overlap = sum(1 for p in out if p.spans_overlap)

    k, mx, deff, neff = _cluster_stats(out)
    wf.reviews_contributing_pairs, wf.max_pairs_from_one_review = k, mx
    wf.design_effect, wf.effective_n_pairs = round(deff, 3), round(neff, 1)
    k2, _, _, neff2 = _cluster_stats(ss)
    wf.reviews_contributing_same_sentence = k2
    wf.effective_n_same_sentence = round(neff2, 1)
    return out, wf


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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
        w.writerows(rows)
    try:
        shown = path.resolve().relative_to(ROOT)
    except ValueError:
        shown = path
    print(f"  wrote {shown}  ({len(rows)} rows)")


def m_distribution(quads: list[Quadruplet]) -> list[dict[str, Any]]:
    """
    How many reviews / pairs sit at each m? The m >= 3 mass is the ONLY region in
    which the single-foil contrastive form is not a positive rescaling of
    mean-centring, so this table decides whether candidate C has a non-degenerate
    definition at all.
    """
    counts: Counter[int] = Counter()
    quad_counts: Counter[int] = Counter()
    for _, g in group_by_review(quads).items():
        explicit = [q for q in g if not q.is_implicit_aspect]
        m = len({normalise_text(q.aspect or "") for q in explicit})
        counts[m] += 1
        quad_counts[m] += len(explicit)
    total_rev = sum(counts.values())
    rows = []
    for m in sorted(counts):
        rows.append({
            "m_distinct_explicit_aspects": m,
            "reviews": counts[m],
            "reviews_pct": round(100 * counts[m] / max(total_rev, 1), 2),
            "explicit_quadruplets": quad_counts[m],
            "ordered_pairs_if_all_admissible": counts[m] * m * (m - 1),
            "single_foil_differs_from_centring": m >= 3,
        })
    return rows


def stratum_table(pairs: list[AspectPair]) -> list[dict[str, Any]]:
    rows = []
    for same in (True, False):
        for opp in (True, False):
            sub = [p for p in pairs if p.same_sentence == same and p.opposite_polarity == opp]
            if not sub:
                continue
            k, mx, deff, neff = _cluster_stats(sub)
            dists = sorted(p.char_distance for p in sub)
            rows.append({
                "stratum": ("same_sentence" if same else "different_sentence")
                           + ("_opposite_polarity" if opp else "_same_polarity"),
                "ordered_pairs": len(sub),
                "pct_of_admissible": round(100 * len(sub) / max(len(pairs), 1), 2),
                "reviews": k,
                "max_pairs_one_review": mx,
                "design_effect_worst_case": round(deff, 3),
                "effective_n_worst_case": round(neff, 1),
                "m_ge3_pairs": sum(1 for p in sub if p.escapes_centring_identity),
                "m_ge3_pct": round(100 * sum(1 for p in sub if p.escapes_centring_identity)
                                   / max(len(sub), 1), 2),
                "median_char_gap_between_opinion_spans": dists[len(dists) // 2],
                "spans_overlap": sum(1 for p in sub if p.spans_overlap),
                "target_span_ambiguous": sum(1 for p in sub if p.target_span_ambiguous),
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Aspect-pair population (A-7 waterfall)")
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--include-dev-test", action="store_true",
                    help="compute dev_test rows too. NEVER a decision input (G2).")
    ap.add_argument("--dump-pairs", action="store_true",
                    help="write the full train_val pair list (large)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    splits = ["train_val"] + (["dev_test"] if args.include_dev_test else [])
    if args.include_dev_test:
        with SEAL.read_raw_source(
                "absa_xai.pairs --include-dev-test: COMPOSITION counts over the "
                "sealed sub-domain; never a decision input (G2)"):
            quads, _ = load_corpus(args.raw_dir, splits=tuple(splits))
    else:
        quads, _ = load_corpus(args.raw_dir, splits=tuple(splits))

    waterfalls, strata, mdist = [], [], []
    all_pairs: dict[str, list[AspectPair]] = {}
    for split in splits:
        pairs, wf = build_pairs(quads[split], split)
        all_pairs[split] = pairs
        waterfalls.append(asdict(wf))
        for r in stratum_table(pairs):
            r["split"] = split
            strata.append(r)
        for r in m_distribution(quads[split]):
            r["split"] = split
            mdist.append(r)

    _write_csv(out / "01a_pair_waterfall.csv", waterfalls)
    _write_csv(out / "01b_pair_strata.csv", strata)
    _write_csv(out / "01c_m_distribution.csv", mdist)
    if args.dump_pairs:
        _write_csv(out / "01d_pairs_train_val.csv",
                   [asdict(p) for p in all_pairs["train_val"]])

    (out / "01_pairs_provenance.json").write_text(
        json.dumps({"provenance": provenance.stamp({"module": "pairs", "splits": splits}),
                    "splits": splits}, indent=2), encoding="utf-8")

    wf = waterfalls[0]
    print("\n" + "=" * 74)
    print("A-7 PAIR-ELIGIBILITY WATERFALL  (train_val -- the only decision input)")
    print("=" * 74)
    for k in ("quadruplets", "reviews", "reviews_ge2_quadruplets", "quads_implicit_aspect",
              "quads_explicit", "ordered_pairs_all", "pairs_identical_model_input",
              "pairs_aspect_not_in_text", "pairs_opinion_not_locatable", "pairs_admissible",
              "pairs_admissible_opposite_polarity", "pairs_same_sentence",
              "pairs_same_sentence_opposite", "pairs_diff_sentence", "pairs_m_ge3",
              "pairs_m_ge3_same_sentence", "pairs_m_ge3_same_sentence_opposite",
              "reviews_contributing_pairs", "reviews_contributing_same_sentence",
              "max_pairs_from_one_review", "effective_n_pairs",
              "effective_n_same_sentence", "pairs_spans_overlap",
              "pairs_target_span_ambiguous"):
        print(f"  {k:<42} {wf[k]:>10,}" if isinstance(wf[k], int)
              else f"  {k:<42} {wf[k]:>10}")
    print("=" * 74)
    print("SEAL NOTE (G2): dev_test rows, if present, are NOT decision inputs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
