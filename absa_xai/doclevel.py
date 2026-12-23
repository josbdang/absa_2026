"""    Arm 2  THIS ONE. One row per REVIEW (2,460 test rows), label = the review's
           own `overall_sentiment` field. It is a DIFFERENT TASK on a DIFFERENT
           UNIT with a DIFFERENT LABEL, so it is **not paired with anything** and
           no McNemar test may be run between it and an ASC arm. It is a
           descriptive reference row, and every table it appears in says so.

Run:  .venv\\Scripts\\python.exe -m absa_xai.doclevel
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from absa_xai import provenance
from absa_xai.data_pipeline import FIELDS, review_level_split
from absa_xai.edurabsa import (
    LABEL2ID,
    Quadruplet,
    group_by_review,
    load_corpus,
    normalise_text,
)
from absa_xai import seal as SEAL
from absa_xai.seal import SealGuard

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"

PREFIX = "doclevel_"
SPLIT_FILES = {s: f"{PREFIX}{s}.csv" for s in ("train", "val", "test")}
MANIFEST = f"{PREFIX}manifest.json"

ASC_TEST_CSV = (PROC_DIR / "test.csv").resolve()


def review_rows(quads: list[Quadruplet]) -> tuple[list[dict[str, Any]], Counter]:
    """
    One row per REVIEW, labelled by `overall_sentiment`.
    """
    rows: list[dict[str, Any]] = []
    excl: Counter[str] = Counter()
    for key, group in sorted(group_by_review(quads).items()):
        q0 = group[0]
        overall = q0.overall_sentiment
        distinct = {q.overall_sentiment for q in group}
        if len(distinct) > 1:
            raise ValueError(
                f"review {key}: quadruplets disagree on overall_sentiment "
                f"{sorted(str(d) for d in distinct)}. The review-level label is a "
                f"property of the review; refusing to choose one.")
        if overall is None:
            excl["no_usable_overall_sentiment"] += 1
            continue
        if not q0.text.strip():
            excl["empty_text"] += 1
            continue
        rows.append({
            "review_key": key,
            "split_file": q0.split_file,
            "review_id": q0.review_id,
            "text": q0.text,
            "sentiment": overall,
            "review_type": q0.review_type,
            "n_quadruplets": len(group),
        })
    return rows, excl


def tag_text_collisions(rows: list[dict[str, Any]]) -> None:
    """
    Group rows by review TEXT and flag conflicting review-level labels, in place.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[normalise_text(r["text"])].append(r)
    for gid, (_, members) in enumerate(sorted(groups.items(), key=lambda kv: kv[0])):
        conflicting = len({m["sentiment"] for m in members}) > 1
        for m in members:
            m["collision_group_id"] = gid
            m["is_collision"] = conflicting
            m["collision_size"] = len(members)


def write_doclevel_split(path: Path, rows: list[dict[str, Any]], split: str) -> str:
    """
    Write one document-level split, in the SAME COLUMNS as the ASC splits.
    """
    if not path.name.startswith(PREFIX):
        raise ValueError(
            f"REFUSING to write {path.name}: this module may only write files "
            f"whose name begins {PREFIX!r} (it regenerates no existing "
            f"split). Anything else would put the ASC splits at risk.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({
                "instance_id": f"{r['split_file']}:{r['review_id']}:doc",
                "review_id": r["review_id"],
                "quad_index": -1,
                "split": split,
                "text": r["text"],
                "aspect": "", "opinion": "", "category": "",
                "sentiment": r["sentiment"],
                "label_id": LABEL2ID[r["sentiment"]],
                "review_type": r["review_type"] or "",
                "is_implicit_aspect": 0,
                "aspect_in_text": 0,
                "opinion_in_text": 0,
                "collision_group_id": r["collision_group_id"],
                "is_collision": int(r["is_collision"]),
                "collision_size": r["collision_size"],
            })
    return provenance.sha256_file(path)


def ceiling(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        groups[normalise_text(r["text"])][r["sentiment"]] += 1
    total = sum(sum(c.values()) for c in groups.values())
    min_err = sum(sum(c.values()) - max(c.values()) for c in groups.values())
    return {"n": total, "distinct_texts": len(groups),
            "conflicting_texts": sum(1 for c in groups.values() if len(c) > 1),
            "min_possible_errors": min_err,
            "accuracy_ceiling_pct": round(100 * (1 - min_err / max(total, 1)), 3)}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "reviews": len(rows),
        "sentiment": dict(Counter(r["sentiment"] for r in rows)),
        "review_type": dict(Counter(r["review_type"] or "UNKNOWN" for r in rows)),
        "quadruplets_represented": sum(r["n_quadruplets"] for r in rows),
        "ceiling": ceiling(rows),
    }


def build(raw_dir: Path, out_dir: Path, val_frac: float, seed: int) -> dict[str, Any]:
    """Build all three document-level splits. Reads RAW JSON only."""
    with SEAL.read_raw_source(
            "absa_xai.doclevel: SPLIT CONSTRUCTION -- doclevel_test.csv "
            "is carved out of this file") as _raw_guard:
        quads, reports = load_corpus(raw_dir)
    raw_source_record = _raw_guard.record()

    test_texts = {normalise_text(q.text) for q in quads["dev_test"]}
    kept_tv = [q for q in quads["train_val"]
               if normalise_text(q.text) not in test_texts]
    train_q, val_q = review_level_split(kept_tv, val_frac, seed)

    train_rows, ex_tr = review_rows(train_q)
    val_rows, ex_va = review_rows(val_q)
    test_rows, ex_te = review_rows(quads["dev_test"])

    keys = {"train": {r["review_key"] for r in train_rows},
            "val": {r["review_key"] for r in val_rows},
            "test": {r["review_key"] for r in test_rows}}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = keys[a] & keys[b]
        if overlap:
            raise AssertionError(f"G1 FAIL: {len(overlap)} review(s) in both "
                                 f"{a} and {b} of the document-level splits")
    norm = {k: {normalise_text(r["text"]) for r in rows}
            for k, rows in (("train", train_rows), ("val", val_rows),
                            ("test", test_rows))}
    dup_val = len(norm["train"] & norm["val"])
    dup_test = len(norm["train"] & norm["test"])

    tag_text_collisions(train_rows + val_rows + test_rows)

    hashes = {
        "train": write_doclevel_split(out_dir / SPLIT_FILES["train"], train_rows, "train"),
        "val": write_doclevel_split(out_dir / SPLIT_FILES["val"], val_rows, "val"),
        "test": write_doclevel_split(out_dir / SPLIT_FILES["test"], test_rows, "test"),
    }

    manifest = {
        "provenance": provenance.stamp(
            {"val_frac": val_frac, "seed": seed, "variant": "doclevel_overall"},
            seed=seed),
        "what_this_is": (
            "The document-level task: "
            "one row per REVIEW, label = the review's own `overall_sentiment`, "
            "input = the review text. Reproducing the task makes a measured "
            "result instead of an audit note."),
        "unit": "review",
        "label_field": "overall_sentiment (review level)",
        "label_space": sorted(LABEL2ID),
        "relationship_to_the_quadruplet_labels": (
            "SAME VOCABULARY, DIFFERENT TARGET. EduRABSA writes quadruplet "
            "polarity as Positive/Negative/Neutral and the review level as "
            "Pos/Neg/Neu; both normalise to Pos/Neg/Neu. A review's overall "
            "sentiment is an annotator's summary of the whole review; a "
            "quadruplet's sentiment is the polarity toward one aspect. There is "
            "no function from one to the other -- a review with four Positive "
            "aspects and one Negative has five quadruplet labels and one overall "
            "label. The two targets are NEVER pooled, averaged or compared as if "
            "they were the same quantity."),
        "not_paired_with_asc_arms": (
            "This arm has a different UNIT (2,460 test reviews vs 10,537 test "
            "quadruplets) and a different LABEL, so no paired test -- McNemar "
            "included -- may be run between it and any ASC arm. It is a "
            "DESCRIPTIVE reference row. The PAIRED aspect-blind comparison is the "
            "OTHER document-level arm (`aspect_input: none` over the "
            "quadruplet label), which shares instances and labels with the ASC "
            "arms exactly."),
        "split_assignment": (
            "reproduced from data_pipeline.review_level_split with the same "
            "val_frac, seed and text-overlap drop, so every review is on the same "
            "side of the boundary as its quadruplets"),
        "config": {"val_frac": val_frac, "seed": seed},
        "source_files": {k: v.source for k, v in reports.items()},
        "splits": {"train": summarise(train_rows), "val": summarise(val_rows),
                   "test": summarise(test_rows)},
        "exclusions": {"train": dict(ex_tr), "val": dict(ex_va), "test": dict(ex_te),
                       "policy": "counted and excluded, NEVER defaulted"},
        "leakage_checks": {
            "review_overlap_train_val": 0, "review_overlap_train_test": 0,
            "review_overlap_val_test": 0,
            "duplicate_normalised_text_train_val": dup_val,
            "duplicate_normalised_text_train_test": dup_test,
        },
        "sha256": hashes,
        "raw_source_read": raw_source_record,
        "undefined_columns": {
            "aspect / opinion / category": "empty -- there is no aspect slot",
            "is_implicit_aspect": "0 for every row and MEANINGLESS here: implicit "
                                  "is a property of a quadruplet whose aspect has "
                                  "no span. The explicit/implicit breakdown "
                                  "carries no information for this arm.",
            "quad_index": "-1 -- not a quadruplet",
        },
        "notes": [
            "Reproduces the thesis TASK, not the thesis DEFECTS: no "
            "de-duplication on text (keep and tag), no oversampling, "
            "no defaulted labels.",
            "doclevel_test.csv is guarded alongside data/processed/test.csv "
            "(absa_xai/seal.SEALED_PATHS) and is read only by the evaluation stage.",
        ],
    }
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build the DOCUMENT-LEVEL (review-level overall_sentiment) "
                    "splits -- the literal thesis task")
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--out-dir", default=str(PROC_DIR))
    ap.add_argument("--val-frac", type=float, default=0.15,
                    help="MUST match data_pipeline's value or the two split "
                         "families disagree about which reviews are validation")
    ap.add_argument("--seed", type=int, default=42, help="MUST match data_pipeline's")
    args = ap.parse_args()

    print("=" * 74)
    print("DOCUMENT-LEVEL SPLITS -- the literal thesis task")
    print("  unit: REVIEW.  label: overall_sentiment.  input: review text only.")
    print("  This is NOT ASC and it is NOT paired with the ASC arms.")
    print("=" * 74)

    with SealGuard(sealed=(ASC_TEST_CSV,)):
        m = build(Path(args.raw_dir), Path(args.out_dir), args.val_frac, args.seed)

    for name in ("train", "val", "test"):
        s = m["splits"][name]
        print(f"{name:<6} {s['reviews']:>5,} reviews   "
              f"Pos/Neg/Neu {s['sentiment'].get('Pos', 0):>5,}/"
              f"{s['sentiment'].get('Neg', 0):>5,}/{s['sentiment'].get('Neu', 0):>5,}   "
              f"ceiling {s['ceiling']['accuracy_ceiling_pct']:.2f}%")
    print(f"\nexclusions (counted, never defaulted): "
          f"{ {k: v for k, v in m['exclusions'].items() if k != 'policy'} }")
    print(f"G1: review overlap 0/0/0; duplicate normalised text "
          f"train-val {m['leakage_checks']['duplicate_normalised_text_train_val']}, "
          f"train-test {m['leakage_checks']['duplicate_normalised_text_train_test']}")
    print(f"\nWrote data/processed/{PREFIX}{{train,val,test}}.csv + {MANIFEST}")
    print("doclevel_test.csv written. Re-run G1 and G2 now.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
