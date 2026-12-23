"""
A2: the two size-matched training conditions.

      MATCHED     a review-level, sub-domain-STRATIFIED subsample of the FULL
                  training split, of the same instance count as NO_TEACHER, whose
                  sub-domain proportions are those of the full training split.
      NO_TEACHER  every training instance whose review is NOT a teacher review.
                  Deterministic: it is the whole non-teacher pool, not a draw.

THE SIZE MATCH IS ASSERTED, NOT INTENDED
    A review-level draw cannot hit an instance target exactly (a review carries
    1..n instances), so the builder greedily fills each sub-domain's instance
    target and then REFUSES if the realised totals differ by more than
    `--max-size-mismatch` (default 1%). A "size-matched" ablation whose sizes
    differ by 8% is measuring size.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa_xai import provenance
from absa_xai import qc as QC
from absa_xai.seal import SealGuard

TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
OUT_DIR = ROOT / "runs" / "generalisation" / "training_composition" / "data"

TARGET_SUBDOMAIN = "teacher review"

CONDITIONS = ("matched", "noteacher")


def read_train() -> list[dict[str, str]]:
    with open(TRAIN_CSV, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_rows(path: Path, header: list[str], rows: list[dict[str, str]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return provenance.sha256_file(path)


def by_review(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    g: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        g[r["review_id"]].append(r)
    return dict(g)


def stratified_review_draw(rows: list[dict[str, str]], targets: dict[str, int],
                           seed: int) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Greedy review-level fill to a per-sub-domain INSTANCE target.
    """
    detail: dict[str, Any] = {}
    picked: list[dict[str, str]] = []
    for sub, target in sorted(targets.items()):
        pool = by_review([r for r in rows if r["review_type"] == sub])
        ids = sorted(pool)
        rng = random.Random(f"{seed}:{sub}")
        rng.shuffle(ids)
        got = 0
        taken: list[str] = []
        skipped = 0
        for rid in ids:
            n = len(pool[rid])
            if got + n > target:
                skipped += 1
                continue
            taken.append(rid)
            got += n
            if got == target:
                break
        for rid in taken:
            picked.extend(pool[rid])
        detail[sub] = {"target_instances": target, "realised_instances": got,
                       "reviews_taken": len(taken), "reviews_available": len(ids),
                       "reviews_skipped_as_overshoot": skipped}
    return picked, detail


def main() -> int:
    ap = argparse.ArgumentParser(description="Size-matched training subsets for the training-composition study")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--sample-seed", type=int, default=42,
                    help="the draw seed for the composition-preserving subset. "
                         "ONE draw, fixed; see the module docstring for why it is "
                         "not redrawn per training seed.")
    ap.add_argument("--max-size-mismatch", type=float, default=0.01,
                    help="refuse if the two conditions' instance counts differ by "
                         "more than this fraction. A 'size-matched' ablation "
                         "whose sizes differ is measuring size.")
    args = ap.parse_args()

    out = Path(args.out_dir)
    if not out.is_absolute():
        out = ROOT / out
    from absa_xai import round as R
    R.refuse_write_into_closed_round(out, "the training-composition subsets")
    try:
        out.resolve().relative_to(ROOT.resolve())
    except ValueError:
        print(f"REFUSING: --out-dir {out} is outside the repository. The two "
              f"subsets are named to `train.py --train-csv` by a ROOT-RELATIVE "
              f"path, so a subset outside the tree cannot be trained on.",
              file=sys.stderr)
        return 2

    g2 = QC.g2_test_seal("build_a2_subsets")
    print(f"  [{g2.status}] G2: {g2.message}")
    if g2.status != QC.GREEN:
        print("REFUSING: G2 is not green.", file=sys.stderr)
        return 2
    g12 = QC.g12_raw_source_readers()
    print(f"  [{g12.status}] G12: {g12.message}")
    if g12.status != QC.GREEN:
        print("REFUSING: G12 is not green.", file=sys.stderr)
        return 2

    with SealGuard() as guard:
        rows = read_train()
        if not rows:
            print(f"REFUSING: {TRAIN_CSV} is empty.", file=sys.stderr)
            return 2
        header = list(rows[0].keys())
        subs = sorted({r["review_type"] for r in rows})
        if TARGET_SUBDOMAIN not in subs:
            print(f"REFUSING: the target sub-domain {TARGET_SUBDOMAIN!r} does not "
                  f"occur in {TRAIN_CSV.name}; it holds {subs}. The arm would "
                  f"remove nothing and the two conditions would be the same "
                  f"experiment.", file=sys.stderr)
            return 2

        total = len(rows)
        counts = {s: sum(1 for r in rows if r["review_type"] == s) for s in subs}

        noteacher = [r for r in rows if r["review_type"] != TARGET_SUBDOMAIN]
        n_target = len(noteacher)

        raw_t = {s: n_target * counts[s] / total for s in subs}
        targets = {s: int(raw_t[s]) for s in subs}
        slack = n_target - sum(targets.values())
        for s in sorted(subs, key=lambda k: raw_t[k] - int(raw_t[k]), reverse=True):
            if slack <= 0:
                break
            targets[s] += 1
            slack -= 1
        matched, draw_detail = stratified_review_draw(rows, targets, args.sample_seed)

        n_matched = len(matched)
        mismatch = abs(n_matched - n_target) / max(n_target, 1)
        print(f"\n  full train      : {total:,} instances, "
              + ", ".join(f"{s}={counts[s]:,} ({100*counts[s]/total:.2f}%)"
                          for s in subs))
        print(f"  NO_TEACHER      : {n_target:,} instances, "
              f"{len({r['review_id'] for r in noteacher}):,} reviews "
              f"(the whole non-'{TARGET_SUBDOMAIN}' pool)")
        print(f"  MATCHED         : {n_matched:,} instances, "
              f"{len({r['review_id'] for r in matched}):,} reviews "
              f"(stratified draw, seed {args.sample_seed})")
        print(f"  size mismatch   : {mismatch*100:.3f}%  "
              f"(refuse above {args.max_size_mismatch*100:.3f}%)")
        for s in subs:
            got = sum(1 for r in matched if r["review_type"] == s)
            print(f"      {s:<20} target {targets[s]:>6,}  realised {got:>6,}  "
                  f"({100*got/max(n_matched,1):.2f}% vs {100*counts[s]/total:.2f}% "
                  f"in full train)")
        if mismatch > args.max_size_mismatch:
            print(f"\nREFUSING: the two conditions differ in size by "
                  f"{mismatch*100:.3f}%. A size-matched composition ablation "
                  f"whose sizes differ is measuring size, and re-running with a "
                  f"looser threshold would be choosing the threshold to fit the "
                  f"draw.", file=sys.stderr)
            return 3
        if any(r["review_type"] == TARGET_SUBDOMAIN for r in noteacher):
            print("REFUSING: the NO_TEACHER condition contains a target-sub-domain "
                  "row. The filter did not do what it says.", file=sys.stderr)
            return 3

        sha = {}
        rel = {}
        for name, data in (("matched", matched), ("noteacher", noteacher)):
            p = out / f"train_{name}.csv"
            sha[p.name] = write_rows(p, header, data)
            rel[name] = p.relative_to(ROOT).as_posix()
            print(f"  wrote {rel[name]}  ({len(data):,} rows, sha256 "
                  f"{sha[p.name][:12]})")

        manifest = {
            "provenance": provenance.stamp(
                {"stage": "composition_subsets",
                 "sample_seed": args.sample_seed,
                 "target_subdomain": TARGET_SUBDOMAIN,
                 "max_size_mismatch": args.max_size_mismatch},
                seed=args.sample_seed),
            "source": {"train_csv": TRAIN_CSV.relative_to(ROOT).as_posix(),
                       "sha256": provenance.sha256_file(TRAIN_CSV),
                       "instances": total, "subdomain_counts": counts},
            "conditions": {
                "matched": {
                    "path": rel["matched"], "sha256": sha["train_matched.csv"],
                    "instances": n_matched,
                    "reviews": len({r["review_id"] for r in matched}),
                    "subdomain_counts": {s: sum(1 for r in matched
                                                if r["review_type"] == s)
                                         for s in subs},
                    "construction": "review-level, sub-domain-stratified draw "
                                    "from the FULL training split at "
                                    f"sample_seed {args.sample_seed}",
                    "draw_detail": draw_detail},
                "noteacher": {
                    "path": rel["noteacher"], "sha256": sha["train_noteacher.csv"],
                    "instances": n_target,
                    "reviews": len({r["review_id"] for r in noteacher}),
                    "subdomain_counts": {s: sum(1 for r in noteacher
                                                if r["review_type"] == s)
                                         for s in subs},
                    "construction": f"every training instance whose review_type "
                                    f"is not {TARGET_SUBDOMAIN!r}; deterministic, "
                                    f"not a draw"}},
            "size_match": {"mismatch_fraction": mismatch,
                           "threshold": args.max_size_mismatch,
                           "passed": mismatch <= args.max_size_mismatch},
            "treatment_removes_fraction_of_training_data":
                counts[TARGET_SUBDOMAIN] / total,
            "naming_constraint": (
                "BINDING ON THE MANUSCRIPT: this arm MAY NOT be called "
                "'the arm'. The treatment removes "
                f"{100*counts[TARGET_SUBDOMAIN]/total:.1f}% of the training data; "
                " asked a cross-sub-domain generalisation question and this "
                "asks the composition question was reaching for, in the one "
                "direction where it can be answered."),
            "read_out": {
                "stratum": TARGET_SUBDOMAIN,
                "equivalence_bound": 0.0194,
                "bound_source": "the null-calibrated bound on the TEACHER "
                                "test stratum -- the smallest delta at which all "
                                "ten known-null seed-vs-seed contrasts return "
                                "EQUIVALENT. NOT the +/-0.0077 full-test floor.",
                "secondary": "the full test set, free on the same runs"},
            "alternative_considered": (
                "Redraw MATCHED once per training seed, so its interval includes "
                "the variance of drawing a different composition-preserving set. "
                "Rejected: NO_TEACHER has no sampling freedom (it is the whole "
                "pool), so redrawing one side and not the other makes the two "
                "conditions' seed spreads different quantities. The cost of the "
                "choice made -- the contrast is conditional on THIS draw -- is "
                "stated here and belongs in the paper's limitations."),
            "seal_guard": guard.record(),
        }
        (out / "subsets.json").write_text(json.dumps(manifest, indent=2),
                                          encoding="utf-8")
        print(f"  wrote {(out / 'subsets.json').relative_to(ROOT).as_posix()}")

    print("\n  A2 subsets built. Nothing sealed was read; the guard's record is "
          "in subsets.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
