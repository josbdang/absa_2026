"""WHAT THIS MODULE IS FOR
    Chebolu, Dernoncourt, Lipka & Solorio, "OATS: A Challenge Dataset for Opinion
    Aspect Target Sentiment Joint Detection for Aspect-Based Sentiment Analysis",
    LREC-COLING 2024, pp. 12336-12347. The DATA licence is UNRESOLVED -- see
    `data/checksums/DOWNLOAD_LOG.md`; do not repeat "CC BY-NC 4.0", which is the
    proceedings footer, i.e. the licence of the PAPER. We use ONE file:

        data/external/oats/coursera/quads/Coursera.xml

    The output is `data/processed/oats_{train,val,test}.csv` in EXACTLY the schema
    `data_pipeline.py` writes for EduRABSA, so that `dataset.load_split`,
    `AspectSentimentDataset`, `train.py`, `explain.py`, `faithfulness.py`, `qc.py`
    and every statistic in this project run on OATS UNCHANGED. That is the point:
    a replication that used a different instrument would not be one.

    ONE CONSEQUENCE THAT MUST NOT BE OVERLOOKED. `absa_xai.foils` groups G6 foil
    candidates by `review_id`. On EduRABSA that is right, because every aspect of
    a review occurs in that review's text. On OATS it would pair a sentence with
    an aspect from ANOTHER sentence of the same review, which is a weaker test.
    `instance_id` is therefore built as

        OATS_Coursera:{rid}:{sentence_index}:{opinion_index}

    so that the SENTENCE is a prefix of the id and a sentence-level G6 grouping is
    `instance_id.rsplit(":", 1)[0]` with no change to the `Instance` schema.

        quantity                       (a) literal = Table 8   (b) kept set
        opinions                                       7,875         7,869
        explicit / implicit target               5,163 / 2,712  5,156 / 2,713
        implicit-target rate                          34.44%        34.48%
        opinion phrase present / implicit        6,185 / 1,690  6,181 / 1,688
        both implicit                                    749           749
        implicit target WITH an opinion span           1,963         1,964
        polarity kept (Pos/Neg/Neu)                        --  6,134 / 1,446 / 289
        aspect categories                                  --            30

    A THIRD DENOMINATOR EXISTS DOWNSTREAM AND IS NOT INTERCHANGEABLE WITH EITHER:
    the splits actually written carry **7,732** instances (5,368 / 767 / 1,597),
    because `drop_cross_split_duplicate_text` removes 137 rows. Any statistic
    computed on the files on disk has n = 7,732, not 7,869 and not 7,875.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa_xai import provenance
from absa_xai.data_pipeline import irreducible_error, tag_collisions, write_split
from absa_xai.edurabsa import Quadruplet, normalise_text

XML_PATH = ROOT / "data" / "external" / "oats" / "coursera" / "quads" / "Coursera.xml"
TXT_DIR = ROOT / "data" / "external" / "oats" / "coursera" / "quads"
CHECKSUMS = ROOT / "data" / "checksums" / "oats_external.sha256"
OUT_DIR = ROOT / "data" / "processed"
PREFIX = "oats_"
SPLIT_FILE = "OATS_Coursera"
REVIEW_TYPE = "coursera course review"

POLARITY = {"Positive": "Pos", "Negative": "Neg", "Neutral": "Neu"}
DROPPED_POLARITIES = ("Conflict",)

OATS_K_FRACTIONS: tuple[float, ...] = (0.15, 0.30, 0.45, 0.60)

EDURABSA_K_FRACTIONS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.50)

CORPUS_K_FRACTIONS: dict[str, tuple[float, ...]] = {
    "": EDURABSA_K_FRACTIONS,
    "oats_": OATS_K_FRACTIONS,
}

NULL_SENTINELS = frozenset({"NULL", "O_NULL", "T_NULL", "N"})

EXPECTED_SENTINELS: dict[str, int] = {
    "target=O_NULL": 1,
    "opinion_phrase=T_NULL": 2,
    "target=N": 1,
}
EXPECTED_BAD_OFFSET_RIDS: tuple[str, ...] = ("657",)

EXPECTED_WS_NORMALISED_SENTENCES: int = 10


def normalise_sentence_text(text: str) -> tuple[str, list[int]]:
    """
    `" ".join(text.split())`, plus the raw-index -> normalised-index map.

    `remap[i]` is the position of raw character `i` in the returned string, or
    `-1` if that character was whitespace and was dropped or collapsed away.
    Returning the map is the point: a caller that normalises the text and keeps
    the old character offsets has introduced an off-by-one that no assertion in
    this project would catch.

    The construction is character-exact against `" ".join(text.split())` and
    that equality is asserted below, so the two can never drift apart.
    """
    remap = [-1] * len(text)
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        if out:
            out.append(" ")
        while i < n and not text[i].isspace():
            remap[i] = len(out)
            out.append(text[i])
            i += 1
    norm = "".join(out)
    if norm != " ".join(text.split()):
        raise AssertionError(
            "normalise_sentence_text disagrees with ' '.join(text.split()); the "
            "index map would then describe a string nobody else computes")
    return norm, remap


def remap_index(remap: list[int], i: int) -> int:
    """
    Raw character index -> normalised character index.
    """
    return remap[i] if 0 <= i < len(remap) else -1


def _norm_null(v: str | None) -> str | None:
    """`None` for any null sentinel (including the four mistyped ones); else the text."""
    s = (v or "").strip()
    return None if (s == "" or s in NULL_SENTINELS) else s


def parse_xml(path: Path = XML_PATH) -> tuple[list[Quadruplet], dict[str, Any]]:
    """
    The XML -> `Quadruplet` list, plus a report of every choice the parse made.

    The report is not decoration: it carries the sentinel-normalisation count, the
    dropped-polarity count, the dropped-offset ids and the offset-convention
    evidence, so a reader can audit the construction without re-parsing the file.
    """
    root = ET.parse(path).getroot()
    quads: list[Quadruplet] = []
    rep: dict[str, Any] = {
        "source": str(path.relative_to(ROOT)).replace("\\", "/"),
        "source_sha256": provenance.sha256_file(path),
        "n_reviews": 0, "n_sentences": 0, "n_opinions_seen": 0,
        "n_opinions_kept": 0,
        "dropped_polarity": Counter(),
        "sentinel_normalised": Counter(),
        "dropped_bad_offsets": [],
        "offset_convention": {"inclusive_matches": 0, "exclusive_matches": 0,
                              "checked": 0, "mismatch_both": 0,
                              "denominator": ("spans of KEPT opinions only, "
                                              "after Conflict is dropped and "
                                              "the mistyped sentinels are "
                                              "normalised; the whole-file "
                                              "figure is 11343/11348 inclusive, "
                                              "0 exclusive")},
        "n_implicit_target": 0, "n_implicit_opinion": 0, "n_both_implicit": 0,
        "n_implicit_target_with_span": 0,
        "polarity": Counter(), "categories": Counter(),
        "n_sentences_without_opinions": 0,
        "whitespace_normalised": {
            "rule": "text = ' '.join(text.split())",
            "why": ("explain.WordSpace requires it; without it a rendered "
                    "perturbation is not the original text with words replaced "
                    "(explain.py, `roundtrip_ok`). Found when the OATS replication "
                    "explain stage refused on OATS_Coursera:1956:5:0."),
            "applied_at": "absa_xai.oats.parse_xml, at the single point the "
                          "sentence text is read from the XML",
            "n_sentences_seen": 0,
            "n_sentences_changed": 0,
            "n_opinions_kept_in_changed_sentences": 0,
            "kinds": {"leading_whitespace": 0, "trailing_whitespace": 0,
                      "internal_run": 0, "non_space_whitespace": 0},
            "n_spans_checked": 0,
            "n_span_offsets_shifted": 0,
            "n_span_boundaries_on_removed_whitespace": 0,
            "word_lists_identical": True,
            "sentences": [],
        },
    }
    ws = rep["whitespace_normalised"]

    for rev in root.findall("Review"):
        rid = str(rev.get("rid"))
        rep["n_reviews"] += 1
        sentences = rev.find("sentences")
        if sentences is None:
            continue
        for s_idx, sent in enumerate(sentences.findall("sentence")):
            rep["n_sentences"] += 1
            text_el = sent.find("text")
            raw_text = (text_el.text if text_el is not None else "") or ""
            text, remap = normalise_sentence_text(raw_text)
            ws["n_sentences_seen"] += 1
            if text != raw_text:
                ws["n_sentences_changed"] += 1
                stripped = raw_text.strip()
                kind = []
                if raw_text[:1].isspace():
                    ws["kinds"]["leading_whitespace"] += 1
                    kind.append("leading")
                if raw_text[-1:].isspace():
                    ws["kinds"]["trailing_whitespace"] += 1
                    kind.append("trailing")
                if " ".join(stripped.split()) != stripped:
                    ws["kinds"]["internal_run"] += 1
                    kind.append("internal_run")
                if any(c.isspace() and c != " " for c in raw_text):
                    ws["kinds"]["non_space_whitespace"] += 1
                    kind.append("non_space_whitespace")
                if raw_text.split() != text.split():
                    ws["word_lists_identical"] = False
                ws["sentences"].append(
                    {"rid": rid, "sentence": s_idx, "kinds": "+".join(kind),
                     "len_raw": len(raw_text), "len_normalised": len(text),
                     "n_words": len(text.split())})
            ops_el = sent.find("Opinions")
            ops = [] if ops_el is None else ops_el.findall("Opinion")
            if not ops:
                rep["n_sentences_without_opinions"] += 1
                continue
            for o_idx, o in enumerate(ops):
                rep["n_opinions_seen"] += 1
                pol_raw = o.get("polarity") or ""
                if pol_raw not in POLARITY:
                    rep["dropped_polarity"][pol_raw] += 1
                    continue

                bad = False
                for field in ("target", "opinion_phrase"):
                    raw = o.get(field)
                    if raw in NULL_SENTINELS and raw != "NULL":
                        rep["sentinel_normalised"][f"{field}={raw}"] += 1
                        continue
                    if _norm_null(raw) is None:
                        continue
                    try:
                        f = int(str(o.get(field + "_from")))
                        t = int(str(o.get(field + "_to")))
                    except (TypeError, ValueError):
                        bad = True
                        break
                    rep["offset_convention"]["checked"] += 1
                    ws["n_spans_checked"] += 1
                    f_raw, t_raw = f, t
                    f, t = remap_index(remap, f_raw), remap_index(remap, t_raw)
                    if (f, t) != (f_raw, t_raw):
                        ws["n_span_offsets_shifted"] += 1
                    if ((f == -1 and 0 <= f_raw < len(remap))
                            or (t == -1 and 0 <= t_raw < len(remap))):
                        ws["n_span_boundaries_on_removed_whitespace"] += 1
                    inc = 0 <= f <= t < len(text) and text[f:t + 1] == raw
                    exc = 0 <= f < t <= len(text) and text[f:t] == raw
                    rep["offset_convention"]["inclusive_matches"] += int(inc)
                    rep["offset_convention"]["exclusive_matches"] += int(exc)
                    if not inc and not exc:
                        rep["offset_convention"]["mismatch_both"] += 1
                        bad = True
                if bad:
                    rep["dropped_bad_offsets"].append(
                        {"rid": rid, "sentence": s_idx,
                         "target": o.get("target"),
                         "target_from": o.get("target_from"),
                         "opinion_phrase": o.get("opinion_phrase")})
                    continue

                target = _norm_null(o.get("target"))
                opinion = _norm_null(o.get("opinion_phrase"))
                rep["n_implicit_target"] += int(target is None)
                rep["n_implicit_opinion"] += int(opinion is None)
                rep["n_both_implicit"] += int(target is None and opinion is None)
                rep["n_implicit_target_with_span"] += int(target is None and opinion is not None)
                rep["polarity"][POLARITY[pol_raw]] += 1
                rep["categories"][o.get("category") or ""] += 1
                rep["n_opinions_kept"] += 1
                if text != raw_text:
                    ws["n_opinions_kept_in_changed_sentences"] += 1

                quads.append(Quadruplet(
                    review_id=rid,
                    quad_index=f"{s_idx}:{o_idx}",
                    text=text,
                    aspect=target,
                    opinion=opinion,
                    category=o.get("category") or None,
                    sentiment=POLARITY[pol_raw],
                    review_type=REVIEW_TYPE,
                    overall_sentiment=None,
                    split_file=SPLIT_FILE,
                    aspect_in_text=bool(
                        target and normalise_text(target) in normalise_text(text)),
                    opinion_in_text=bool(
                        opinion and normalise_text(opinion) in normalise_text(text)),
                ))

    rep["dropped_polarity"] = dict(rep["dropped_polarity"])
    rep["sentinel_normalised"] = dict(rep["sentinel_normalised"])
    rep["polarity"] = dict(rep["polarity"])
    rep["n_categories"] = len(rep["categories"])
    rep["categories"] = dict(sorted(rep["categories"].items(),
                                    key=lambda kv: -kv[1]))
    return quads, rep


def review_level_three_way(quads: list[Quadruplet], fracs: tuple[float, float, float],
                           seed: int) -> tuple[list[Quadruplet], ...]:
    """
    Review-level stratified train / val / test, at the declared fractions.

    Stratum = the REVIEW's dominant polarity. `data_pipeline.review_level_split`
    also strata-fies on `review_type`, which is constant here, so the two rules
    coincide on this corpus and the policy sentence in the paper covers both.
    """
    import random

    if abs(sum(fracs) - 1.0) > 1e-9:
        raise ValueError(f"split fractions must sum to 1.0, got {fracs}")
    by_review: dict[str, list[Quadruplet]] = defaultdict(list)
    for q in quads:
        by_review[q.review_id].append(q)
    strata: dict[str, list[str]] = defaultdict(list)
    for rid, group in by_review.items():
        dominant = Counter(q.sentiment for q in group).most_common(1)[0][0]
        strata[dominant].append(rid)

    rng = random.Random(seed)
    assign: dict[str, int] = {}
    for _, rids in sorted(strata.items()):
        rids = sorted(rids)
        rng.shuffle(rids)
        n = len(rids)
        n_tr = int(round(fracs[0] * n))
        n_va = int(round(fracs[1] * n))
        for i, rid in enumerate(rids):
            assign[rid] = 0 if i < n_tr else (1 if i < n_tr + n_va else 2)
    out: tuple[list[Quadruplet], ...] = ([], [], [])
    for rid, group in sorted(by_review.items()):
        out[assign[rid]].extend(group)
    return out


def drop_cross_split_duplicate_text(
    train: list[Quadruplet], val: list[Quadruplet], test: list[Quadruplet],
) -> tuple[list[Quadruplet], list[Quadruplet], dict[str, int]]:
    """
    G1: no duplicate normalised text may cross a split boundary.

    OATS needs this MORE than EduRABSA did: 8,985 sentences carry only 8,577
    distinct texts, and 168 texts appear in more than one review, so review-level
    disjointness alone does NOT give text-level disjointness. Drops from the
    TRAIN and VAL sides only; the test split is never trimmed to fit training
    data, which would be tuning the evaluation set.
    """
    test_texts = {normalise_text(q.text) for q in test}
    kept_tr = [q for q in train if normalise_text(q.text) not in test_texts]
    kept_va = [q for q in val if normalise_text(q.text) not in test_texts]
    val_texts = {normalise_text(q.text) for q in kept_va}
    kept_tr = [q for q in kept_tr if normalise_text(q.text) not in val_texts]
    report = {
        "train_dropped_for_text_overlap_with_test": len(train) - len([
            q for q in train if normalise_text(q.text) not in test_texts]),
        "val_dropped_for_text_overlap_with_test": len(val) - len(kept_va),
        "train_dropped_for_text_overlap_with_val": (
            len([q for q in train if normalise_text(q.text) not in test_texts])
            - len(kept_tr)),
    }
    return kept_tr, kept_va, report


def validate_locator_against_offsets(quads: Iterable[Quadruplet],
                                     xml_path: Path = XML_PATH) -> dict[str, Any]:
    """    No corpus in this project has previously been able to answer that: EduRABSA
    ships no opinion offsets. OATS does, and it is pre-tokenised with spaces around
    punctuation, so the character span maps onto whitespace words exactly.
    """
    from absa_xai.encoding import _char_to_word, gold_word_mask_detail, whitespace_words

    root = ET.parse(xml_path).getroot()
    offsets: dict[str, tuple[int, int]] = {}
    for rev in root.findall("Review"):
        rid = str(rev.get("rid"))
        sentences = rev.find("sentences")
        if sentences is None:
            continue
        for s_idx, sent in enumerate(sentences.findall("sentence")):
            text_el = sent.find("text")
            _raw_text = (text_el.text if text_el is not None else "") or ""
            _, remap = normalise_sentence_text(_raw_text)
            ops_el = sent.find("Opinions")
            for o_idx, o in enumerate([] if ops_el is None else ops_el.findall("Opinion")):
                raw = o.get("opinion_phrase")
                if _norm_null(raw) is None:
                    continue
                try:
                    f = int(str(o.get("opinion_phrase_from")))
                    t = int(str(o.get("opinion_phrase_to")))
                except (TypeError, ValueError):
                    continue
                f, t = remap_index(remap, f), remap_index(remap, t)
                if f < 0 or t < 0:
                    continue
                offsets[f"{SPLIT_FILE}:{rid}:{s_idx}:{o_idx}"] = (f, t)

    n = agree = 0
    n_repeat = agree_repeat = 0
    absent = 0
    examples: list[dict[str, Any]] = []
    for q in quads:
        if q.opinion is None:
            continue
        off = offsets.get(q.instance_id)
        if off is None:
            continue
        words = whitespace_words(q.text)
        true_words = set(_char_to_word(words, off[0], off[1] + 1))
        got, match = gold_word_mask_detail(q.text, q.opinion)
        if not match.found:
            absent += 1
            continue
        n += 1
        repeated = match.n_occurrences > 1
        n_repeat += int(repeated)
        ok = set(got) == true_words
        agree += int(ok)
        agree_repeat += int(ok and repeated)
        if not ok and len(examples) < 10:
            examples.append({"instance_id": q.instance_id, "opinion": q.opinion,
                             "locator_words": sorted(got),
                             "offset_words": sorted(true_words),
                             "n_occurrences": match.n_occurrences,
                             "mode": match.mode})
    def wilson(k: int, m: int) -> tuple[float, float] | None:
        if m == 0:
            return None
        z = 1.959963984540054
        p = k / m
        d = 1 + z * z / m
        c = (p + z * z / (2 * m)) / d
        h = z * ((p * (1 - p) / m + z * z / (4 * m * m)) ** 0.5) / d
        return (c - h, c + h)

    return {"n_checked": n, "n_agree": agree,
            "agreement": (agree / n) if n else None,
            "wilson95": wilson(agree, n),
            "n_locator_absent": absent,
            "n_repeated_occurrence": n_repeat,
            "agreement_when_repeated": (agree_repeat / n_repeat) if n_repeat else None,
            "decision_rule": ("CONFIRMED iff the Wilson lower bound >= 0.95; "
                              "REFUTED iff the upper bound < 0.95; INCONCLUSIVE "
                              "otherwise."),
            "examples_of_disagreement": examples}


def verify_shipped_split_leakage(txt_dir: Path = TXT_DIR,
                                 xml_path: Path = XML_PATH) -> dict[str, Any]:
    """    Reported, in the paper, as a fact about the resource -- not as a criticism of
    the authors' task, for which sentence-level splits may well be defensible. It
    matters to US because our G1 forbids a duplicate normalised text across a
    boundary and our bootstrap clusters on reviews.
    """
    root = ET.parse(xml_path).getroot()
    text2rid: dict[str, set[str]] = defaultdict(set)
    for rev in root.findall("Review"):
        sentences = rev.find("sentences")
        if sentences is None:
            continue
        for sent in sentences.findall("sentence"):
            el = sent.find("text")
            text2rid[(el.text if el is not None else "") or ""].add(str(rev.get("rid")))

    got: dict[str, dict[str, Any]] = {}
    for name in ("train", "dev", "test"):
        p = txt_dir / f"{name}.txt"
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        texts = [ln.split("####")[0] for ln in lines]
        rids: set[str] = set()
        unmatched = 0
        for t in texts:
            r = text2rid.get(t)
            if r is None:
                unmatched += 1
            else:
                rids |= r
        got[name] = {"n_lines": len(lines), "n_unmatched_to_xml": unmatched,
                     "n_reviews_touched": len(rids), "rids": rids, "texts": set(texts)}

    out: dict[str, Any] = {"per_split": {k: {kk: vv for kk, vv in v.items()
                                             if kk not in ("rids", "texts")}
                                         for k, v in got.items()},
                           "review_overlap": {}, "sentence_text_overlap": {}}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        out["review_overlap"][f"{a}_{b}"] = len(got[a]["rids"] & got[b]["rids"])
        out["sentence_text_overlap"][f"{a}_{b}"] = len(got[a]["texts"] & got[b]["texts"])
    out["n_distinct_sentence_texts"] = len(text2rid)
    out["n_texts_in_more_than_one_review"] = sum(1 for v in text2rid.values() if len(v) > 1)
    out["verdict"] = ("The shipped splits are SENTENCE-level and leak at review "
                      "level; we build our own review-level splits and report this.")
    return out


def build(fracs: tuple[float, float, float], seed: int,
          out_dir: Path = OUT_DIR) -> dict[str, Any]:
    """Parse, split, write, and return the manifest. No model, no GPU, no network."""
    quads, rep = parse_xml()

    got_sentinels = dict(rep["sentinel_normalised"])
    if got_sentinels != EXPECTED_SENTINELS:
        raise SystemExit(
            f"REFUSING: the mistyped null sentinels in this XML are "
            f"{got_sentinels}, not the expected {EXPECTED_SENTINELS}. "
            f"`NULL_SENTINELS` contains 'N', which is a corpus-wide rule keyed "
            f"on ONE known-broken instance (rid 584); a different set means a "
            f"legitimate one-letter target may now be silently made implicit. "
            f"Look at the instances and decide -- do not widen the expectation.")
    got_bad = tuple(str(d["rid"]) for d in rep["dropped_bad_offsets"])
    if got_bad != EXPECTED_BAD_OFFSET_RIDS:
        raise SystemExit(
            f"REFUSING: the opinions dropped for irreconcilable offsets are "
            f"rid(s) {list(got_bad)}, not the expected "
            f"{list(EXPECTED_BAD_OFFSET_RIDS)}. Every drop-by-id in this corpus "
            f"is declared in; an undeclared one is a "
            f"construction change, not a parse detail.")
    ws = rep["whitespace_normalised"]
    if int(ws["n_sentences_changed"]) != EXPECTED_WS_NORMALISED_SENTENCES:
        raise SystemExit(
            f"REFUSING: {ws['n_sentences_changed']} sentence(s) needed "
            f"whitespace normalisation, not the expected "
            f"{EXPECTED_WS_NORMALISED_SENTENCES}. Every one of the ten known "
            f"cases is a SINGLE LEADING SPACE, which this project has measured "
            f"to be invisible to the champion tokenizer and to leave the word "
            f"list identical. A different count may not be: a trailing space, an "
            f"internal run or a tab changes what `text.split()` would have "
            f"produced on some other reading, and the token ids were only ever "
            f"verified for the leading-space case. Look at the new sentences and "
            f"decide -- do not widen the expectation.")
    if not ws["word_lists_identical"]:
        raise SystemExit(
            "REFUSING: whitespace normalisation changed a WORD LIST. Every "
            "attribution index, every gold-rationale mask and every top-k set in "
            "this project is indexed by word position, so this is not a "
            "cosmetic rewrite and the round may not proceed on it.")
    if int(ws["n_span_boundaries_on_removed_whitespace"]) != 0:
        raise SystemExit(
            f"REFUSING: {ws['n_span_boundaries_on_removed_whitespace']} "
            f"annotator span boundary/ies fall on a whitespace character that "
            f"normalisation removes, so those spans are now silently dropped as "
            f"irreconcilable rather than remapped. Measured as 0 on this corpus; "
            f"a non-zero count is a construction change and needs a rule.")

    train, val, test = review_level_three_way(quads, fracs, seed)
    train, val, drop_report = drop_cross_split_duplicate_text(train, val, test)

    for a, b, name in ((train, val, "train_val"), (train, test, "train_test"),
                       (val, test, "val_test")):
        overlap = {q.review_id for q in a} & {q.review_id for q in b}
        if overlap:
            raise SystemExit(f"REFUSING: {len(overlap)} review(s) straddle the "
                             f"{name} boundary, e.g. {sorted(overlap)[:3]}")
    for a, b, name in ((train, val, "train_val"), (train, test, "train_test"),
                       (val, test, "val_test")):
        dup = {normalise_text(q.text) for q in a} & {normalise_text(q.text) for q in b}
        if dup:
            raise SystemExit(f"REFUSING: {len(dup)} duplicate normalised text(s) "
                             f"cross the {name} boundary after de-duplication.")

    offenders = [q.instance_id for q in (train + val + test)
                 if " ".join(q.text.split()) != q.text]
    if offenders:
        raise SystemExit(
            f"REFUSING to write the splits: {len(offenders)} row(s) carry text "
            f"that is not ' '.join(text.split()), e.g. {offenders[:3]}. "
            f"`explain.explain_instance` refuses to attribute such a row, and it "
            f"is right to: a rendered perturbation would not be the original "
            f"text with words replaced. Normalise in `parse_xml`.")

    tags = tag_collisions(train + val + test)
    sha = {}
    for name, rows in (("train", train), ("val", val), ("test", test)):
        sha[name] = write_split(out_dir / f"{PREFIX}{name}.csv", rows, name, tags)

    def summarise(rows: list[Quadruplet]) -> dict[str, Any]:
        return {
            "instances": len(rows),
            "reviews": len({q.review_id for q in rows}),
            "sentences": len({(q.review_id, q.text) for q in rows}),
            "sentiment": dict(Counter(q.sentiment for q in rows)),
            "implicit_aspects": sum(1 for q in rows if q.is_implicit_aspect),
            "implicit_opinions": sum(1 for q in rows if q.opinion is None),
            "with_gold_rationale": sum(1 for q in rows if q.opinion is not None),
            "words_mean": round(sum(len(q.text.split()) for q in rows) / max(len(rows), 1), 3),
            "ceiling": irreducible_error(rows),
        }

    manifest = {
        "provenance": provenance.stamp(
            {"corpus": "OATS-Coursera", "fracs": list(fracs), "seed": seed,
             "policy": "review-level stratified by dominant polarity",
             "null_sentinels": sorted(NULL_SENTINELS),
             "k_fractions": list(OATS_K_FRACTIONS),
             "k_fractions_corpus_key": PREFIX,
             "dropped_polarities": list(DROPPED_POLARITIES)}, seed=seed),
        "source": {"xml": rep["source"], "xml_sha256": rep["source_sha256"],
                   "checksum_file": str(CHECKSUMS.relative_to(ROOT)).replace("\\", "/"),
                   "licence": "UNRESOLVED -- see data/checksums/DOWNLOAD_LOG.md; "
                              "no LICENSE in the distributed archive, none in the "
                              "README, GitHub reports none. NOT CC BY-NC 4.0: that "
                              "is the LREC proceedings footer (the paper's licence).",
                   "licence_is_a_jos_decision": True,
                   "citation": "chebolu2024oats, LREC-COLING 2024, pp. 12336-12347"},
        "parse_report": rep,
        "split_policy": {"unit": "sentence", "cluster": "review (rid)",
                         "fracs": list(fracs), "seed": seed,
                         "shipped_splits_used": False,
                         "why": "the shipped splits leak at review level -- see "
                                "shipped_split_leakage"},
        "duplicate_text_drops": drop_report,
        "splits": {"train": summarise(train), "val": summarise(val),
                   "test": summarise(test)},
        "sha256": sha,
        "shipped_split_leakage": verify_shipped_split_leakage(),
        "locator_validation_P_O5": validate_locator_against_offsets(train + val),
        "notes": [
            "The locator validation is computed on TRAIN+VAL only, so it does not read the test split.",
            "`[implicit]` is the same placeholder EduRABSA uses, as ordinary subwords; "
            "whether that matters for OATS is not settled here.",
            "Conflict polarity dropped (n reported in parse_report.dropped_polarity).",
            "THE BOOTSTRAP CLUSTER UNIT IS review_id AND THE CLUSTER COUNT IS "
            "1702 (reviews carrying at least one kept opinion, of 1850 Review "
            "elements). An OATS CI that resamples INSTANCES is wrong by "
            "construction: 4.6 sentences share a review on average.",
            "THREE DENOMINATORS EXIST AND ARE NOT INTERCHANGEABLE: 7875 opinions "
            "literal (= the paper's Table 8), 7869 parsed/kept, 7732 written to "
            "disk after cross-split text de-duplication. Quote the column.",
            "THE SENTENCE TEXT IS WHITESPACE-NORMALISED (' '.join(text.split())) "
            "at the parse, and the count is in parse_report.whitespace_normalised "
            "with every affected sentence listed by id. 10 of 8,985 sentences are "
            "affected and all ten are a SINGLE LEADING SPACE. The word list is "
            "identical before and after, and the champion tokenizer produces "
            "bit-identical input ids on the 8 affected TRAIN rows in the "
            "text_pair form the arm uses -- so the trained checkpoints are NOT "
            "invalidated. Character offsets are REMAPPED, never reused.",
            "The top-k schedule for this corpus is OATS_K_FRACTIONS "
            "[0.15, 0.30, 0.45, 0.60], recorded in provenance.k_fractions and "
            "enforced against a faithfulness config by "
            "qc.g7d_declared_schedule_matches_corpus.",
        ],
    }
    (out_dir / f"{PREFIX}manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8", newline="\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="build the OATS Coursera train/validation/test splits")
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true",
                    help="parse and report; write nothing")
    args = ap.parse_args()

    if args.dry_run:
        quads, rep = parse_xml()
        print(json.dumps({k: v for k, v in rep.items() if k != "categories"},
                         indent=2, default=str))
        print(f"\nparsed {len(quads)} instances")
        print(json.dumps(verify_shipped_split_leakage(), indent=2, default=str))
        return 0

    m = build((args.train_frac, args.val_frac, args.test_frac), args.seed)
    ws = m["parse_report"]["whitespace_normalised"]
    print(json.dumps({"splits": m["splits"], "sha256": m["sha256"],
                      "whitespace_normalised": {
                          k: v for k, v in ws.items() if k != "why"},
                      "duplicate_text_drops": m["duplicate_text_drops"],
                      "locator_validation_P_O5": {
                          k: v for k, v in m["locator_validation_P_O5"].items()
                          if k != "examples_of_disagreement"}},
                     indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
