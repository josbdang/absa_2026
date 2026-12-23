"""
raw ASQE JSON -> review-level splits -> manifest.

  2. RESPECT THE PUBLISHER'S BOUNDARY. EduRABSA ships 4,000 train_validation
     reviews and 2,500 DEV_TEST reviews, pre-assigned in batches of 100. We carve
     validation out of the 4,000 and take the test set from the 2,500. We
     never move a review across that boundary.

  5. The test split is guarded (G2). It is written to disk and then not read by
     any stage before evaluation.

Run:  .venv\\Scripts\\python.exe -m absa_xai.data_pipeline
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from absa_xai import provenance
from absa_xai import seal as SEAL
from absa_xai.edurabsa import (
    LABEL2ID,
    Quadruplet,
    group_by_review,
    load_corpus,
    normalise_text,
)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"

FIELDS = [
    "instance_id", "review_id", "quad_index", "split",
    "text", "aspect", "opinion", "category", "sentiment", "label_id",
    "review_type", "is_implicit_aspect", "aspect_in_text", "opinion_in_text",
    "collision_group_id", "is_collision", "collision_size",
]


def collision_key(q: Quadruplet) -> tuple[str, str]:
    return (q.text, q.aspect if q.aspect is not None else "<IMPLICIT>")


def tag_collisions(quads: list[Quadruplet]) -> dict[str, dict[str, Any]]:
    groups: dict[tuple[str, str], list[Quadruplet]] = defaultdict(list)
    for q in quads:
        groups[collision_key(q)].append(q)

    out: dict[str, dict[str, Any]] = {}
    for gid, (_, members) in enumerate(sorted(groups.items(), key=lambda kv: kv[0])):
        conflicting = len({m.sentiment for m in members}) > 1
        for m in members:
            out[m.instance_id] = {
                "collision_group_id": gid,
                "is_collision": conflicting,
                "collision_size": len(members),
            }
    return out


def irreducible_error(quads: list[Quadruplet]) -> dict[str, Any]:
    groups: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for q in quads:
        groups[collision_key(q)][q.sentiment] += 1
    total = sum(sum(c.values()) for c in groups.values())
    min_err = sum(sum(c.values()) - max(c.values()) for c in groups.values())
    return {
        "n": total,
        "distinct_inputs": len(groups),
        "conflicting_inputs": sum(1 for c in groups.values() if len(c) > 1),
        "quadruplets_in_conflicting_inputs": sum(
            sum(c.values()) for c in groups.values() if len(c) > 1),
        "min_possible_errors": min_err,
        "irreducible_error_pct": round(100 * min_err / max(total, 1), 3),
        "accuracy_ceiling_pct": round(100 * (1 - min_err / max(total, 1)), 3),
    }


def review_level_split(
    quads: list[Quadruplet], val_frac: float, seed: int
) -> tuple[list[Quadruplet], list[Quadruplet]]:
    """
    Stratified split over REVIEWS, not instances (G1).
    """
    by_review = group_by_review(quads)
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key, group in by_review.items():
        dominant = Counter(q.sentiment for q in group).most_common(1)[0][0]
        rtype = group[0].review_type or "UNKNOWN"
        strata[(dominant, rtype)].append(key)

    rng = random.Random(seed)
    val_keys: set[str] = set()
    for _, keys in sorted(strata.items()):
        keys = sorted(keys)
        rng.shuffle(keys)
        n_val = int(round(val_frac * len(keys)))
        val_keys.update(keys[:n_val])

    train = [q for k, g in by_review.items() if k not in val_keys for q in g]
    val = [q for k, g in by_review.items() if k in val_keys for q in g]
    return train, val


def write_split(path: Path, quads: list[Quadruplet], split: str,
                tags: dict[str, dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for q in quads:
            t = tags[q.instance_id]
            w.writerow({
                "instance_id": q.instance_id, "review_id": q.review_id,
                "quad_index": q.quad_index, "split": split,
                "text": q.text, "aspect": q.aspect or "", "opinion": q.opinion or "",
                "category": q.category or "", "sentiment": q.sentiment,
                "label_id": LABEL2ID[q.sentiment],
                "review_type": q.review_type or "",
                "is_implicit_aspect": int(q.is_implicit_aspect),
                "aspect_in_text": int(q.aspect_in_text),
                "opinion_in_text": int(q.opinion_in_text),
                "collision_group_id": t["collision_group_id"],
                "is_collision": int(t["is_collision"]),
                "collision_size": t["collision_size"],
            })
    return provenance.sha256_file(path)


def summarise(quads: list[Quadruplet]) -> dict[str, Any]:
    sent = Counter(q.sentiment for q in quads)
    rtype = Counter(q.review_type or "UNKNOWN" for q in quads)
    return {
        "quadruplets": len(quads),
        "reviews": len({f"{q.split_file}:{q.review_id}" for q in quads}),
        "sentiment": dict(sent),
        "review_type": dict(rtype),
        "implicit_aspects": sum(1 for q in quads if q.is_implicit_aspect),
        "with_gold_rationale": sum(1 for q in quads if q.has_rationale),
        "ceiling": irreducible_error(quads),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build review-level ASC splits (G1, G2)")
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--out-dir", default=str(PROC_DIR))
    ap.add_argument("--val-frac", type=float, default=0.15,
                    help="fraction of the 4,000 train_validation REVIEWS held out for validation")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path(args.out_dir)
    cfg = {"val_frac": args.val_frac, "seed": args.seed, "policy": "review-level stratified",
           "collision_policy": "keep-both (D-31)", "oversampling": "none (D-03)"}

    print("Loading raw ASQE JSON ...")
    with SEAL.read_raw_source(
            "absa_xai.data_pipeline: SPLIT CONSTRUCTION -- the test split "
            "is carved out of this file") as _raw_guard:
        quads, reports = load_corpus(args.raw_dir)
    raw_source_record = _raw_guard.record()

    test_texts = {normalise_text(q.text) for q in quads["dev_test"]}
    tv_all = quads["train_val"]
    kept_tv = [q for q in tv_all if normalise_text(q.text) not in test_texts]
    dropped = [q for q in tv_all if normalise_text(q.text) in test_texts]
    dropped_reviews = len({f"{q.split_file}:{q.review_id}" for q in dropped})
    if dropped:
        print(f"  G1: dropped {dropped_reviews} train_val review(s) "
              f"({len(dropped)} quadruplets) whose text also occurs in dev_test")

    train, val = review_level_split(kept_tv, args.val_frac, args.seed)
    test = quads["dev_test"]

    r_train = {f"{q.split_file}:{q.review_id}" for q in train}
    r_val = {f"{q.split_file}:{q.review_id}" for q in val}
    r_test = {f"{q.split_file}:{q.review_id}" for q in test}
    assert not (r_train & r_val), "G1 FAIL: review overlap train/val"
    assert not (r_train & r_test), "G1 FAIL: review overlap train/test"
    assert not (r_val & r_test), "G1 FAIL: review overlap val/test"

    norm_train = {normalise_text(q.text) for q in train}
    norm_val = {normalise_text(q.text) for q in val}
    norm_test = {normalise_text(q.text) for q in test}
    dup_val = len(norm_train & norm_val)
    dup_test = len(norm_train & norm_test)

    tags = tag_collisions(train + val + test)

    print("Writing splits ...")
    hashes = {
        "train": write_split(out / "train.csv", train, "train", tags),
        "val": write_split(out / "val.csv", val, "val", tags),
        "test": write_split(out / "test.csv", test, "test", tags),
    }

    manifest = {
        "provenance": provenance.stamp(cfg, seed=args.seed),
        "config": cfg,
        "source_files": {k: v.source for k, v in reports.items()},
        "splits": {
            "train": summarise(train), "val": summarise(val), "test": summarise(test),
        },
        "leakage_checks": {
            "review_overlap_train_val": 0,
            "review_overlap_train_test": 0,
            "review_overlap_val_test": 0,
            "duplicate_normalised_text_train_val": dup_val,
            "duplicate_normalised_text_train_test": dup_test,
            "train_val_reviews_dropped_for_text_overlap_with_test": dropped_reviews,
            "train_val_quadruplets_dropped_for_text_overlap_with_test": len(dropped),
        },
        "sha256": hashes,
        "raw_source_read": raw_source_record,
        "notes": [
            "Test split is guarded (G2): written here, not read again until evaluation.",
            "Colliding inputs are KEPT and tagged, never collapsed.",
            "No oversampling anywhere.",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    for name in ("train", "val", "test"):
        s = manifest["splits"][name]
        c = s["ceiling"]
        print(f"{name:<6} {s['reviews']:>5,} reviews  {s['quadruplets']:>6,} quads   "
              f"Pos/Neg/Neu {s['sentiment'].get('Pos',0):>5,}/"
              f"{s['sentiment'].get('Neg',0):>5,}/{s['sentiment'].get('Neu',0):>5,}   "
              f"ceiling {c['accuracy_ceiling_pct']:.2f}%")
    print(f"\nG1 leakage: review overlap 0/0/0; duplicate normalised text "
          f"train-val {dup_val}, train-test {dup_test}")
    print(f"G2: test split written; only evaluation stages read it.")
    print("=" * 72)
    print(f"\nWrote {out.relative_to(ROOT)}/{{train,val,test}}.csv + manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
